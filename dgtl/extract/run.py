"""Extract embeddings for a table of structures.

    python -m dgtl.extract.run --dataset lic --data-dir data --checkpoint-dir checkpoints --out work/emb_lic
    python -m dgtl.extract.run --csv my.csv --structure-col cif --checkpoint-dir checkpoints --out work/emb

Writes one `<gnn>.npy` per model (rows in CSV order), usable with `dgtl run --dataset custom`.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .graph import structure_to_graph
from .models import CHECKPOINTS, DIMS, Extractor


def parse_structure(text):
    """CIF text, or a pymatgen Structure dict (as a Python or JSON literal)."""
    from pymatgen.core import Structure
    if not isinstance(text, str) or not text.strip():
        raise ValueError("structure is empty")
    s = text.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            obj = ast.literal_eval(s)
        return Structure.from_dict(obj)
    return Structure.from_str(s, fmt="cif")


def extract(structures, gnns, checkpoint_dir=None, cutoff=6.0, max_neighbors=50, progress=True) -> dict:
    """Extract one float32 feature matrix per model in input order.

    Omitting the checkpoint directory initializes random weights for smoke tests.
    """
    gnns = (gnns,) if isinstance(gnns, str) else tuple(gnns)
    if not gnns or len(set(gnns)) != len(gnns) or any(name not in DIMS for name in gnns):
        raise ValueError(f"expected a nonempty list of distinct model names from {', '.join(DIMS)}")
    models = {}
    for name in gnns:
        path = Path(checkpoint_dir) / CHECKPOINTS[name] if checkpoint_dir is not None else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"checkpoint for {name}: {path}")
        model = Extractor(name)
        if path is not None:
            model.load_checkpoint(path)
        models[name] = model
    out = {name: [] for name in gnns}
    if progress:
        from tqdm import tqdm
        structures = tqdm(structures, unit="structure")
    for row, structure in enumerate(structures, start=1):
        try:
            graph = structure_to_graph(structure, cutoff, max_neighbors)
        except ValueError as exc:
            raise ValueError(f"structure {row}: {exc}") from exc
        for name, model in models.items():
            try:
                vector = model(graph).cpu().numpy().astype(np.float32, copy=False)
            except ValueError as exc:
                raise ValueError(f"structure {row}: {exc}") from exc
            if vector.shape != (DIMS[name],) or not np.isfinite(vector).all():
                raise ValueError(f"structure {row}: {name} produced an invalid embedding")
            out[name].append(vector)
    if not out[gnns[0]]:
        raise ValueError("no structures to extract")
    return {name: np.stack(values) for name, values in out.items()}


def _parse_column(column):
    for row, text in enumerate(column, start=1):
        try:
            yield parse_structure(text)
        except (KeyError, TypeError, ValueError, SyntaxError) as exc:
            raise ValueError(f"CSV record {row}: invalid {column.name!r} structure: {exc}") from exc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", choices=["lic", "aoi"])
    source.add_argument("--csv", type=Path)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--structure-col", help="CIF or structure-dict column for --csv")
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gnns", default=",".join(DIMS), help="comma-separated model names")
    ap.add_argument("--max-rows", type=int, help="process only this many CSV records")
    ap.add_argument("--quiet", action="store_true", help="disable the progress bar")
    a = ap.parse_args(argv)
    if (a.csv and not a.structure_col) or (a.dataset and a.structure_col):
        ap.error("--structure-col is required with --csv and applies only to custom CSVs")
    if a.max_rows is not None and a.max_rows < 1:
        ap.error("--max-rows must be a positive integer")
    if a.dataset == "lic":
        csv, col = a.data_dir / "lic" / "LC_database_rev_with_cif.csv", "cif"
    elif a.dataset == "aoi":
        csv, col = a.data_dir / "aoi" / "AoI_with_timestamp.csv", "structure_as_dict"
    else:
        csv, col = a.csv, a.structure_col
    try:
        column = pd.read_csv(csv, usecols=[col], nrows=a.max_rows)[col]
        gnns = [name.strip() for name in a.gnns.split(",")]
        emb = extract(_parse_column(column), gnns, a.checkpoint_dir, progress=not a.quiet)
        a.out.mkdir(parents=True, exist_ok=True)
        for name, values in emb.items():
            path = a.out / f"{name}.npy"
            np.save(path, values)
            print(path, values.shape)
    except (OSError, ValueError, RuntimeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
