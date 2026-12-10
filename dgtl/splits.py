"""Train / validation / test partitions that separate interpolation from extrapolation.

Every split first sets the test set aside according to the deployment scenario, then
cuts the remaining pool into validation folds. When the test set is defined by groups,
validation folds are grouped too, so model selection never sees a shared host.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .data import Dataset

SPLITS = ("random", "group", "target", "target_group", "temporal", "nelements")


@dataclass
class Split:
    kind: str
    test: np.ndarray        # bool mask
    fold: np.ndarray        # validation fold id for pool rows, -1 for test rows
    n_folds: int
    description: str

    @property
    def pool(self) -> np.ndarray:
        return ~self.test


def _metadata(ds: Dataset, column: str, kind: str) -> pd.Series:
    if column not in ds.meta:
        raise ValueError(f"split {kind!r} requires a {column!r} metadata column")
    values = ds.meta[column]
    if values.isna().any():
        raise ValueError(f"split {kind!r} requires a value in {column!r} for every row")
    return values


def _partitions(rows: np.ndarray, groups: np.ndarray | None, n_folds: int, seed: int, stage: str):
    if not isinstance(n_folds, Integral) or n_folds < 2:
        raise ValueError(f"{stage} requires an integer fold count of at least 2")
    available = len(rows) if groups is None else len(np.unique(groups))
    if available < n_folds:
        unit = "rows" if groups is None else "distinct groups"
        raise ValueError(f"{stage} needs at least {n_folds} {unit}, got {available}")
    if groups is None:
        return KFold(n_folds, shuffle=True, random_state=seed).split(rows)
    return GroupKFold(n_folds).split(rows, groups=groups)


def make_split(ds: Dataset, kind: str, *, seed: int = 3776, n_folds: int = 4, test_frac_folds: int = 5,
               lower: float | None = None, upper: float | None = None, max_train_elements: int = 2) -> Split:
    """Build a split.

    random        interpolation baseline: random test set
    group         structural extrapolation: whole groups (hosts) held out
    target        property extrapolation: y < lower or y > upper is the test set
    target_group  coupled: any group containing an out-of-range y is held out whole
    temporal      rows whose `dataset` column is MP21 are the test set
    nelements     compositional complexity: train on <= max_train_elements element types
    """
    y = ds.y
    groups = _metadata(ds, "group", kind).to_numpy() if kind in ("group", "target_group") else None
    if kind in ("random", "group"):
        test = np.zeros(len(ds), dtype=bool)
        partitions = _partitions(y, groups, test_frac_folds, seed, f"split {kind!r} test partition")
        for k, (_, held_out) in enumerate(partitions):
            if k == test_frac_folds - 1:
                test[held_out] = True
        desc = (f"random 1/{test_frac_folds} test" if groups is None else
                f"last of {test_frac_folds} grouped folds held out")
    elif kind in ("target", "target_group"):
        if lower is None and upper is None:
            raise ValueError(f"split {kind!r} needs lower and/or upper")
        lo = -np.inf if lower is None else lower
        hi = np.inf if upper is None else upper
        if np.isnan(lo) or np.isnan(hi) or lo > hi:
            raise ValueError(f"split {kind!r} requires non-NaN bounds with lower <= upper")
        if not np.isfinite(y).all():
            raise ValueError(f"split {kind!r} requires finite targets")
        out = (y < lo) | (y > hi)                         # strict, as in the paper
        if kind == "target":
            test = out
            desc = f"y < {lo:g} or y > {hi:g} is test"
        else:
            test = np.isin(groups, np.unique(groups[out]))
            desc = f"groups with any y < {lo:g} or y > {hi:g} held out"
    elif kind == "temporal":
        release = _metadata(ds, "dataset", kind)
        if not release.isin(["MP18", "MP21"]).all():
            raise ValueError("split 'temporal' expects only MP18 and MP21 in 'dataset'")
        test = (release == "MP21").to_numpy()
        desc = "MP18 -> MP21"
    elif kind == "nelements":
        if (not isinstance(max_train_elements, Integral) or isinstance(max_train_elements, bool)
                or max_train_elements < 1):
            raise ValueError("max_train_elements must be a positive integer")
        elements = pd.to_numeric(_metadata(ds, "nelements", kind)).to_numpy(dtype=float)
        if not np.isfinite(elements).all() or (elements < 1).any() or (elements != np.floor(elements)).any():
            raise ValueError("split 'nelements' expects positive integer values in 'nelements'")
        test = elements > max_train_elements
        desc = f"train on <= {max_train_elements} element types"
    else:
        raise ValueError(f"unknown split {kind!r}; choose from {SPLITS}")
    if test.all() or not test.any():
        raise ValueError(f"split {kind!r} produced an empty {'pool' if test.all() else 'test set'}")
    fold = np.full(len(ds), -1)
    pool = np.flatnonzero(~test)
    pool_groups = None if groups is None else groups[pool]
    for k, (_, validation) in enumerate(_partitions(pool, pool_groups, n_folds, seed, "validation pool")):
        fold[pool[validation]] = k
    return Split(kind, test, fold, n_folds, desc)
