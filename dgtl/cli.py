"""Inspect data, run held-out experiments and build benchmark reports."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from ._backend import backend_name
from .artifacts import json_text, provenance, split_details, write_run
from .data import ALL_GNNS, load_custom, load_dataset
from .pipeline import CV_AGGREGATIONS, PREPROCESSING
from .regressors import REGRESSORS, get_regressor
from .splits import SPLITS, make_split

SVR_GRIDS = ("paper", "medium", "fast")


def _dataset_options(parser):
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", default="lic", choices=("lic", "aoi", "custom"))
    parser.add_argument("--target", help="LIC: eform (default) or efermi; AoI: eform; custom: CSV column")
    parser.add_argument("--features", default="gnn", choices=("gnn", "matminer"))
    parser.add_argument("--gnns", help="comma-separated names from " + ", ".join(ALL_GNNS))
    parser.add_argument("--split", default="random", choices=SPLITS)
    parser.add_argument("--lower", type=float, help="strict lower target bound")
    parser.add_argument("--upper", type=float, help="strict upper target bound")
    parser.add_argument("--seed", type=int, default=3776)
    parser.add_argument("--n-folds", type=int, default=4, help="number of validation folds")
    parser.add_argument("--test-frac-folds", type=int, default=5,
                        help="random/group split uses the last of this many folds for the test")
    parser.add_argument("--max-train-elements", type=int, default=2, help="training cutoff for nelements")
    parser.add_argument("--csv", help="custom CSV path")
    parser.add_argument("--embeddings", nargs="+", help="custom .npy blocks in CSV row order")
    parser.add_argument("--group", help="custom CSV group column; use group if present by default")
    parser.add_argument("--unit", help="unit label for a custom target")


def _load_args(args):
    gnns = ALL_GNNS if args.gnns is None else tuple(g.strip() for g in args.gnns.split(","))
    if len(set(gnns)) != len(gnns) or any(g not in ALL_GNNS for g in gnns):
        raise ValueError(f"--gnns must contain distinct names from {', '.join(ALL_GNNS)}")
    if args.features == "matminer" and (args.dataset != "aoi" or args.gnns is not None):
        raise ValueError("--features matminer is available for AoI without --gnns")

    if args.dataset == "custom":
        if not (args.csv and args.embeddings and args.target):
            raise ValueError("--dataset custom requires --csv, --embeddings and --target")
        if args.gnns is not None:
            raise ValueError("select custom feature blocks with --embeddings")
        return load_custom(args.csv, args.embeddings, args.target, args.group, unit=args.unit or "")
    if any(v is not None for v in (args.csv, args.embeddings, args.group, args.unit)):
        raise ValueError("--csv, --embeddings, --group and --unit are custom dataset options")
    if args.dataset == "lic":
        return load_dataset("lic", args.data_dir, gnns=gnns, target=args.target or "eform")
    if args.target not in (None, "eform"):
        raise ValueError("AoI target must be eform")
    return load_dataset("aoi", args.data_dir, gnns=gnns, features=args.features)


def _split_args(args):
    if args.split not in ("target", "target_group") and (args.lower is not None or args.upper is not None):
        raise ValueError("--lower and --upper apply only to target and target_group")
    return dict(seed=args.seed, lower=args.lower, upper=args.upper, n_folds=args.n_folds,
                test_frac_folds=args.test_frac_folds, max_train_elements=args.max_train_elements)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dgtl", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train and evaluate one experiment")
    _dataset_options(r)
    r.add_argument("--regressor", default="svr", choices=REGRESSORS)
    r.add_argument("--svr-grid", default="paper", choices=SVR_GRIDS)
    r.add_argument("--plot", help="write a parity plot to this PNG")
    r.add_argument("--output", help="write JSON and NPZ using this filename prefix")
    r.add_argument("--cv-agg", default="pooled", choices=CV_AGGREGATIONS)
    r.add_argument("--preprocessing", default="fold", choices=PREPROCESSING,
                   help="fit feature and target transforms on each fold or on the historical non-test pool")
    r.add_argument("--local-ridge-refit-pool", action="store_true",
                   help="refit LocalRidge on the full non-test pool for test prediction")
    r.add_argument("-v", "--verbose", action="store_true")

    inspect = sub.add_parser("inspect", help="describe loaded features and split membership without fitting")
    _dataset_options(inspect)

    s = sub.add_parser("suite", help="run a named benchmark suite")
    s.add_argument("name", choices=("main", "full"))
    s.add_argument("--data-dir", default="data")
    s.add_argument("--out-dir", default="work/runs")
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--svr-grid", default="paper", choices=SVR_GRIDS)
    s.add_argument("--preprocessing", default="fold", choices=PREPROCESSING)
    s.add_argument("--only", help="substring filter on experiment keys")
    s.add_argument("--list", action="store_true", help="list matching experiment configurations and exit")
    s.add_argument("--force", action="store_true", help="replace existing outputs for matching keys")

    p = sub.add_parser("report", help="build RESULTS.md, summary.json and parity figures")
    p.add_argument("--runs", default="results/runs")
    p.add_argument("--out", default="work/report")

    sub.add_parser("info", help="show version, active backend and options")

    args = ap.parse_args(argv)
    try:
        if args.cmd in ("run", "inspect"):
            if args.cmd == "run" and args.local_ridge_refit_pool and args.regressor != "local_ridge":
                raise ValueError("--local-ridge-refit-pool requires --regressor local_ridge")
            if args.cmd == "run" and args.output and args.plot:
                if Path(args.plot).resolve() in {Path(args.output + ext).resolve() for ext in (".json", ".npz")}:
                    raise ValueError("--plot must be separate from experiment output files")
            ds = _load_args(args)
            split_kw = _split_args(args)
            sp = make_split(ds, args.split, **split_kw)
            details = split_details(ds, sp)
            if args.cmd == "inspect":
                print(json_text(details), end="")
                return
            from .pipeline import run
            reg = get_regressor(args.regressor, args.svr_grid, local_ridge_refit_pool=args.local_ridge_refit_pool)
            res = run(ds, sp, reg, cv_agg=args.cv_agg, preprocessing=args.preprocessing, verbose=args.verbose)
            summary = {**details, **res.summary()}
            if args.output:
                config = {"dataset": args.dataset, "target": ds.target, "unit": ds.unit, "features": res.features,
                          "split": sp.kind, "split_kw": split_kw, "regressor": args.regressor,
                          "cv_agg": args.cv_agg, "preprocessing": args.preprocessing, "test_fit": res.test_fit,
                          "svr_grid": args.svr_grid if args.regressor.startswith("svr") else None}
                summary["provenance"] = provenance(ds, sp, config)
                write_run(args.output, summary, res, ds, sp)
            if args.plot:
                from .report import parity
                parity(res.y_oof, res.pred_oof, res.y_test, res.pred_test, res.train_range, args.plot,
                       title=f"{ds.name} · {sp.description} · {res.regressor}", unit=ds.unit)
            print(json_text(summary), end="")
        elif args.cmd == "suite":
            from .experiments import run_suite, select_configs
            if args.list:
                print(json_text(select_configs(args.name, args.only)), end="")
            else:
                run_suite(args.name, args.data_dir, args.out_dir, args.jobs, args.svr_grid, args.force, args.only,
                          preprocessing=args.preprocessing)
        elif args.cmd == "report":
            from .report import build
            build(args.runs, args.out)
        else:
            print(json_text({"version": __version__, "backend": backend_name(), "regressors": REGRESSORS,
                             "splits": SPLITS, "preprocessing": PREPROCESSING, "cv_agg": CV_AGGREGATIONS}), end="")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
