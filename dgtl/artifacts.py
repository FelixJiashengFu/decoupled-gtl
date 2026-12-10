"""Portable experiment summaries and row-aligned prediction artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import __version__, _backend

ARTIFACT_SCHEMA = 1


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_text(value, *, indent=2):
    return json.dumps(_json_value(value), indent=indent, allow_nan=False, ensure_ascii=False) + "\n"


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(ds, split, config):
    digest = hashlib.sha256()
    for source, dtype in ((ds.X, "<f8"), (ds.y, "<f8"), (split.fold, "<i8")):
        arr = np.ascontiguousarray(source, dtype=dtype)
        digest.update(np.asarray(arr.shape, dtype="<i8").tobytes())
        digest.update(memoryview(arr).cast("B"))
    identity = {key: ds.meta[key].astype(str).tolist()
                for key in ("group", "sort", "material_id") if key in ds.meta}
    digest.update(json_text(identity).encode("utf-8"))
    return {
        "schema": ARTIFACT_SCHEMA,
        "input_sha256": digest.hexdigest(),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
        "python": platform.python_version(),
        "dgtl": __version__,
        "backend": _backend.backend_name(),
        "config": config,
    }


def split_details(ds, split):
    pool, test = split.pool, split.test
    groups = ds.meta["group"].to_numpy() if "group" in ds.meta else None
    lo, hi = float(ds.y[pool].min()), float(ds.y[pool].max())
    folds = []
    for k in range(split.n_folds):
        val = split.fold == k
        train = pool & ~val
        entry = {"fold": k, "n_train": int(train.sum()), "n_validation": int(val.sum())}
        if groups is not None:
            entry["group_overlap"] = len(set(groups[train]) & set(groups[val]))
        folds.append(entry)

    details = {"dataset": ds.name, "target": ds.target, "unit": ds.unit, "split": split.kind,
               "split_description": split.description, "n_pool": int(pool.sum()), "n_test": int(test.sum()),
               "n_features": ds.X.shape[1], "feature_blocks": ds.feature_blocks, "train_range": (lo, hi),
               "n_test_outside": int(((ds.y[test] < lo) | (ds.y[test] > hi)).sum()), "folds": folds}
    if groups is not None:
        pool_groups, test_groups = set(groups[pool]), set(groups[test])
        details.update(n_pool_groups=len(pool_groups), n_test_groups=len(test_groups),
                       group_overlap=len(pool_groups & test_groups))
    return details


def _paths(prefix):
    return Path(f"{prefix}.json"), Path(f"{prefix}.npz")


def _verify_predictions(summary, npz_path):
    if not npz_path.is_file():
        raise ValueError(f"missing predictions {npz_path}")
    expected = summary.get("predictions_sha256")
    if expected is not None and _file_sha256(npz_path) != expected:
        raise ValueError(f"predictions digest mismatch for {npz_path}")


def cached(prefix, expected):
    metadata, predictions = _paths(prefix)
    if not metadata.exists() and not predictions.exists():
        return None
    try:
        summary = json.loads(metadata.read_text(encoding="utf-8"))
        if summary.get("provenance") != expected:
            raise ValueError("provenance differs or is missing")
        if not summary.get("predictions_sha256"):
            raise ValueError("predictions digest is missing")
        _verify_predictions(summary, predictions)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot resume {prefix}: {exc}. Use a fresh output directory or --force") from exc
    return summary


def write_run(prefix, summary, result, ds, split):
    metadata, predictions = _paths(prefix)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if result.diagnostic:
        extra["diag_score"] = result.diagnostic["score"]
    if "group" in ds.meta:
        extra["group_test"] = ds.meta["group"].to_numpy()[split.test].astype(str)
    if ds.name in ("lic", "aoi") and "sort" in ds.meta:
        extra["benchmark_sort"] = ds.meta["sort"].to_numpy(dtype=np.int64)
    if ds.name == "aoi" and "material_id" in ds.meta:
        extra["material_id"] = ds.meta["material_id"].to_numpy().astype(str)

    # Publish the JSON last so incomplete writes cannot pass provenance checks.
    with tempfile.TemporaryDirectory(dir=metadata.parent, prefix=".dgtl-") as tmp:
        staged_npz = Path(tmp) / "predictions.npz"
        staged_json = Path(tmp) / "summary.json"
        np.savez_compressed(staged_npz, y_test=result.y_test, pred_test=result.pred_test,
                            y_oof=result.y_oof, pred_oof=result.pred_oof,
                            test_index=np.flatnonzero(split.test), oof_index=np.flatnonzero(split.pool),
                            fold=split.fold, **extra)
        summary["predictions_sha256"] = _file_sha256(staged_npz)
        staged_json.write_text(json_text(summary), encoding="utf-8")
        staged_npz.replace(predictions)
        staged_json.replace(metadata)
