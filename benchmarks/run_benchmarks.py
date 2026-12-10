#!/usr/bin/env python3
"""Interleaved Rust (`dgtl_core`) vs pure-NumPy benchmarks for decoupled-gtl.

Writes machine-readable results to `work/benchmarks.json` by default. Timings use
interleaved warmup + repeated median trials on realistic LIC / AoI dimensions.
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from dgtl import _backend
from dgtl.artifacts import json_text
from dgtl.data import Dataset
from dgtl.pipeline import run as run_pipeline
from dgtl.regressors import KernelSVR, LocalRidge, Ridge
from dgtl.splits import make_split

def _bench_pair(name: str, fn_py, fn_rs, verify_fn, trials: int = 5, parity_atol=1e-8):
    # Warmup both paths and check parity first
    out_py = fn_py()
    out_rs = fn_rs()
    max_diff = float(verify_fn(out_py, out_rs))
    if not np.isfinite(max_diff) or max_diff > parity_atol:
        raise RuntimeError(f"{name}: parity failed ({max_diff:.3g} > {parity_atol:g})")

    t_py, t_rs = [], []
    for r in range(trials):
        if r % 2 == 0:
            t0 = time.perf_counter()
            fn_py()
            t_py.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            fn_rs()
            t_rs.append(time.perf_counter() - t0)
        else:
            t0 = time.perf_counter()
            fn_rs()
            t_rs.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            fn_py()
            t_py.append(time.perf_counter() - t0)

    med_py = statistics.median(t_py)
    med_rs = statistics.median(t_rs)
    speedup = med_py / med_rs if med_rs > 0 else float("inf")
    print(
        f"  {name:34s} Python={med_py*1000:8.2f} ms | Rust={med_rs*1000:7.2f} ms | "
        f"speedup={speedup:6.2f}x | max_diff={max_diff:.2e}"
    )
    return {
        "name": name,
        "python_ms": med_py * 1000.0,
        "rust_ms": med_rs * 1000.0,
        "speedup": speedup,
        "max_diff": max_diff,
        "parity_atol": parity_atol,
        "trials": trials,
    }


def _with_backend(rust_on: bool, fn):
    prev = os.environ.get("DGTL_DISABLE_RUST")
    os.environ["DGTL_DISABLE_RUST"] = "0" if rust_on else "1"
    try:
        return fn()
    finally:
        if prev is None:
            os.environ.pop("DGTL_DISABLE_RUST", None)
        else:
            os.environ["DGTL_DISABLE_RUST"] = prev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/benchmarks.json"))
    args = parser.parse_args()
    if not _backend._RUST:
        raise RuntimeError("dgtl_core Rust extension must be compiled before running benchmarks")

    rust_backend = _with_backend(True, _backend.backend_name)
    print(f"Benchmarking dgtl ({rust_backend}) on {platform.processor()} ({os.cpu_count()} logical CPUs)")
    rng = np.random.default_rng(42)

    # 1. LocalRidge per-query doubly-centered dual Gram solve (LIC-scale: n_tr=1800, n_q=1800, n=120)
    n_tr, n_q, d = 1800, 1800, 2304
    Xtr = rng.uniform(size=(n_tr, d))
    Xq = rng.uniform(size=(n_q, d))
    ytr = rng.normal(size=n_tr)
    gtt = np.ascontiguousarray(Xtr @ Xtr.T)
    gq = np.ascontiguousarray(Xq @ Xtr.T)
    sq_t = np.einsum("ij,ij->i", Xtr, Xtr)
    sq_q = np.einsum("ij,ij->i", Xq, Xq)
    order = _with_backend(True, lambda: _backend.topk_neighbors_from_gram(gq, sq_q, sq_t, 200))

    b_lr = _bench_pair(
        "local_ridge_predict (1800q, n=120)",
        lambda: _with_backend(False, lambda: _backend.local_ridge_predict(gtt, gq, ytr, order, 120, 0.15)),
        lambda: _with_backend(True, lambda: _backend.local_ridge_predict(gtt, gq, ytr, order, 120, 0.15)),
        lambda a, b: np.max(np.abs(a - b)),
        trials=3,
    )
    b_lr["dims"] = "n_tr=1800, n_q=1800, n_neighbors=120"

    # 2. Top-k neighbor search from Gram matrix (LIC full-pool scale: n_tr=5400, n_q=1800, k=200)
    Xtr_lg = rng.uniform(size=(5400, 512))
    Xq_lg = rng.uniform(size=(1800, 512))
    gq_lg = np.ascontiguousarray(Xq_lg @ Xtr_lg.T)
    sq_t_lg = np.einsum("ij,ij->i", Xtr_lg, Xtr_lg)
    sq_q_lg = np.einsum("ij,ij->i", Xq_lg, Xq_lg)

    b_topk = _bench_pair(
        "topk_neighbors_from_gram (5400x1800)",
        lambda: _with_backend(False, lambda: _backend.topk_neighbors_from_gram(gq_lg, sq_q_lg, sq_t_lg, 200)),
        lambda: _with_backend(True, lambda: _backend.topk_neighbors_from_gram(gq_lg, sq_q_lg, sq_t_lg, 200)),
        lambda a, b: float(np.sum(a != b)),
        trials=5,
    )
    b_topk["dims"] = "n_q=1800, n_tr=5400, k=200"

    # 3. Fused RBF kernel + row-wise max_sim diagnostic (n_a=1800, n_b=5400)
    gamma = 1.0 / (512 * Xtr_lg.var())
    b_rbf = _bench_pair(
        "fused_rbf_from_gram (1800x5400)",
        lambda: _with_backend(False, lambda: _backend.fused_rbf_from_gram(gq_lg, sq_q_lg, sq_t_lg, gamma)),
        lambda: _with_backend(True, lambda: _backend.fused_rbf_from_gram(gq_lg, sq_q_lg, sq_t_lg, gamma)),
        lambda a, b: max(np.max(np.abs(a[0] - b[0])), np.max(np.abs(a[1] - b[1]))),
        trials=5,
    )
    b_rbf["dims"] = "n_a=1800, n_b=5400"

    # 4. Exact Ridge 201-alpha CV path (4 folds, n_pool=2400, d=2304 -> dual/primal r=1800)
    X_cv = rng.normal(size=(2400, 2304))
    z_cv = rng.normal(size=2400)
    folds = np.arange(2400) % 4
    r_reg = Ridge(alpha_max=10.0, alpha_step=0.05)
    sessions = [r_reg.session(X_cv[folds != k], z_cv[folds != k], {"val": X_cv[folds == k]}) for k in range(4)]
    val_masks = [folds == k for k in range(4)]
    alphas = np.array([p["alpha"] for p in r_reg.grid], dtype=np.float64)

    b_rpath = _bench_pair(
        "ridge_path_cv_rmse (201 alphas)",
        lambda: _with_backend(False, lambda: _backend.ridge_path_cv_rmse(sessions, val_masks, z_cv, alphas)),
        lambda: _with_backend(True, lambda: _backend.ridge_path_cv_rmse(sessions, val_masks, z_cv, alphas)),
        lambda a, b: np.max(np.abs(a - b)),
        trials=5,
    )
    b_rpath["dims"] = "4 folds, n_pool=2400, d=2304, 201 alphas"

    # 5. Ridge reliability diagnostic max_j |x_j w_j| (AoI test scale: n_q=5539, d=2304)
    X_diag = rng.uniform(size=(5539, 2304))
    coef_diag = rng.normal(size=2304)
    b_rdiag = _bench_pair(
        "ridge_max_contrib (5539x2304)",
        lambda: _with_backend(False, lambda: _backend.ridge_max_contrib(X_diag, coef_diag)),
        lambda: _with_backend(True, lambda: _backend.ridge_max_contrib(X_diag, coef_diag)),
        lambda a, b: np.max(np.abs(a - b)),
        trials=7,
    )
    b_rdiag["dims"] = "n_q=5539, d=2304"

    # 6. Periodic crystal triplets (supercell scale: 64 atoms, 2400 edges)
    n_atoms, n_edges = 64, 2400
    src = rng.integers(0, n_atoms, size=n_edges, dtype=np.int64)
    dst = rng.integers(0, n_atoms, size=n_edges, dtype=np.int64)
    image = rng.integers(-1, 2, size=(n_edges, 3), dtype=np.int64)
    vec = rng.normal(size=(n_edges, 3))
    b_trip = _bench_pair(
        "build_triplets (64 atoms, 2400e)",
        lambda: _with_backend(False, lambda: _backend.build_triplets(src, dst, image, vec, n_atoms)),
        lambda: _with_backend(True, lambda: _backend.build_triplets(src, dst, image, vec, n_atoms)),
        lambda a, b: float(max(np.sum(a[0] != b[0]), np.sum(a[1] != b[1]), np.max(np.abs(a[2] - b[2])))),
        trials=5,
    )
    b_trip["dims"] = "n_atoms=64, n_edges=2400"

    # 7. End-to-end pipeline timings (LocalRidge 2-stage CV & Ridge 201-alpha CV + SVR note)
    import pandas as pd
    n_e2e, d_e2e = 1200, 512
    X_e2e = rng.normal(size=(n_e2e, d_e2e))
    y_e2e = X_e2e @ rng.normal(size=d_e2e) + 0.1 * rng.normal(size=n_e2e)
    meta = pd.DataFrame({"group": (np.arange(n_e2e) % 40).astype(str)})
    ds_e2e = Dataset("bench", X_e2e, y_e2e, meta, "y", "", {"all": (0, d_e2e)})
    sp_e2e = make_split(ds_e2e, "random", seed=3776)

    lr_reg = LocalRidge(neighbors=range(20, 201, 20), alphas=np.arange(0.0, 1.01, 0.1), val_subsample=300)
    b_e2e_lr = _bench_pair(
        "e2e LocalRidge CV (n=1200,d=512)",
        lambda: _with_backend(False, lambda: run_pipeline(ds_e2e, sp_e2e, lr_reg)),
        lambda: _with_backend(True, lambda: run_pipeline(ds_e2e, sp_e2e, lr_reg)),
        lambda a, b: float(abs(a.test["rmse"] - b.test["rmse"])),
        trials=3,
    )
    b_e2e_lr["dims"] = "n=1200, d=512, 10 neighbors x 11 alphas"

    r_e2e = Ridge(alpha_max=10.0, alpha_step=0.05)
    b_e2e_ridge = _bench_pair(
        "e2e Ridge 201-a CV (n=1200,d=512)",
        lambda: _with_backend(False, lambda: run_pipeline(ds_e2e, sp_e2e, r_e2e)),
        lambda: _with_backend(True, lambda: run_pipeline(ds_e2e, sp_e2e, r_e2e)),
        lambda a, b: float(abs(a.test["rmse"] - b.test["rmse"])),
        trials=5,
    )
    b_e2e_ridge["dims"] = "n=1200, d=512, 201 alphas"

    # Measure end-to-end KernelSVR(rbf, medium) once in both modes to honestly document libsvm bound
    svr_reg = KernelSVR("rbf", grid="medium")
    b_e2e_svr = _bench_pair(
        "e2e SVR-RBF medium (libsvm-bound)",
        lambda: _with_backend(False, lambda: run_pipeline(ds_e2e, sp_e2e, svr_reg)),
        lambda: _with_backend(True, lambda: run_pipeline(ds_e2e, sp_e2e, svr_reg)),
        lambda a, b: float(abs(a.test["rmse"] - b.test["rmse"])),
        trials=3,
        parity_atol=1e-5,  # independently rounded kernels go through the iterative libsvm solver
    )
    b_e2e_svr["dims"] = "n=1200, d=512, 6 grid pts (libsvm QP dominates)"

    payload = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "backend": rust_backend,
            "pipeline_preprocessing": "fold",
            "thread_env": {name: os.environ.get(name) for name in
                           ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")},
        },
        "kernels": [b_lr, b_topk, b_rbf, b_rpath, b_rdiag, b_trip],
        "end_to_end": [b_e2e_lr, b_e2e_ridge, b_e2e_svr],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json_text(payload), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
