"""Model selection and held-out evaluation on frozen features."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import MinMaxScaler

from . import _backend
from .data import Dataset
from .regressors import KernelSVR, LocalRidge, Ridge
from .splits import Split

PREPROCESSING = ("fold", "pool")
CV_AGGREGATIONS = ("pooled", "fold_weighted")


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim != 1 or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("metrics needs two aligned, finite one-dimensional arrays")
    if len(y) == 0:
        return {"n": 0}
    ss = float(np.square(y - y.mean()).sum()) if np.ptp(y) > 0 else 0.0
    err = y - p
    mse = float(np.square(err).mean())
    return {"n": len(y), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(mse)),
            "r2": 1 - mse * len(y) / ss if ss > 0 else None}


@dataclass
class Result:
    dataset: str
    split: str
    regressor: str
    features: list
    best_params: dict
    oof: dict
    test: dict
    test_inside: dict
    test_outside: dict
    train_range: tuple
    frac_true_outside: float
    frac_pred_outside: float
    slope_outside: float | None
    seconds: float
    y_test: np.ndarray = field(repr=False, default=None)
    pred_test: np.ndarray = field(repr=False, default=None)
    y_oof: np.ndarray = field(repr=False, default=None)
    pred_oof: np.ndarray = field(repr=False, default=None)
    diagnostic: dict = field(repr=False, default=None)
    preprocessing: str = "fold"
    cv_agg: str = "pooled"
    test_fit: str = "fold_ensemble"

    def summary(self) -> dict:
        keep = ("dataset", "split", "regressor", "features", "best_params", "oof", "test", "test_inside",
                "test_outside", "train_range", "frac_true_outside", "frac_pred_outside", "slope_outside",
                "seconds", "preprocessing", "cv_agg", "test_fit")
        d = {k: getattr(self, k) for k in keep}
        if self.diagnostic:
            d["diagnostic"] = {k: v for k, v in self.diagnostic.items() if k != "score"}
        return d


def _feature_matrix(ds, gnns):
    if gnns is None:
        return ds.X, list(ds.feature_blocks)
    names = list(gnns)
    if not names or len(set(names)) != len(names) or any(g not in ds.feature_blocks for g in names):
        raise ValueError(f"feature blocks must be distinct names from {list(ds.feature_blocks)}")
    return np.concatenate([ds.X[:, slice(*ds.feature_blocks[g])] for g in names], axis=1), names


def _fit_transforms(X, y, mask):
    train_y = y[mask]
    sd = float(train_y.std()) if np.ptp(train_y) > 0 else 1.0
    return MinMaxScaler().fit(X[mask]), float(train_y.mean()), sd or 1.0


def _residual_score(residuals, cv_agg):
    counts, squared = [], []
    for err in residuals:
        counts.append(len(err))
        squared.append(float(err @ err))
    if cv_agg == "fold_weighted":
        return sum(np.sqrt(n * se) for n, se in zip(counts, squared)) / sum(counts)
    return float(np.sqrt(sum(squared) / sum(counts)))


def _diagnostic(reg, sessions, test_features, best, outside, error):
    if reg.name == "svr":
        score = np.mean([s.diagnostic(best) for s in sessions], axis=0)
        name = "1 - max RBF similarity to training set"
    elif reg.name == "ridge":
        score = np.mean([s.diagnostic(best, Xq) for s, Xq in zip(sessions, test_features)], axis=0)
        name = "max |x_j w_j|"
    else:
        return None

    pearson = spearman = None
    if len(score) >= 2 and np.ptp(score) > 0 and np.ptp(error) > 0:
        pearson = float(pearsonr(score, error)[0])
        spearman = float(spearmanr(score, error)[0])
    return {"name": name, "score": score, "pearson": pearson, "spearman": spearman,
            "mean_score_inside": float(score[~outside].mean()) if (~outside).any() else None,
            "mean_score_outside": float(score[outside].mean()) if outside.any() else None}


def run(ds: Dataset, split: Split, reg, *, gnns=None, cv_agg="pooled", preprocessing="fold",
        verbose=False) -> Result:
    """Fit on each training fold, choose parameters by CV and score the held-out test.

    Fold preprocessing is the default. The historical pool mode fits the feature and
    target transforms once before CV for compatibility with the archived experiments.
    Both modes exclude test rows from all fits.
    """
    if cv_agg not in CV_AGGREGATIONS:
        raise ValueError(f"cv_agg must be one of {CV_AGGREGATIONS}, got {cv_agg!r}")
    if preprocessing not in PREPROCESSING:
        raise ValueError(f"preprocessing must be one of {PREPROCESSING}, got {preprocessing!r}")
    t0 = time.perf_counter()
    X, feats = _feature_matrix(ds, gnns)
    y = ds.y
    test = split.test
    if (test.dtype != np.dtype(bool) or test.shape != (len(ds),)
            or split.fold.shape != test.shape or split.fold.dtype.kind not in "iu"
            or np.any(split.fold[test] != -1) or split.n_folds < 2 or not test.any()
            or not np.array_equal(np.unique(split.fold[~test]), np.arange(split.n_folds))):
        raise ValueError("split needs a nonempty test set and valid, nonempty pool folds")
    pool = split.pool

    use_refit_pool = isinstance(reg, LocalRidge) and reg.refit_pool
    pool_transforms = _fit_transforms(X, y, pool) if preprocessing == "pool" or use_refit_pool else None
    sessions, masks, tune, transforms, test_features = [], [], [], [], []
    for k in range(split.n_folds):
        va = split.fold == k
        tr = pool & ~va
        scaler, mu, sd = pool_transforms if preprocessing == "pool" else _fit_transforms(X, y, tr)
        queries = {"val": scaler.transform(X[va])}
        if not use_refit_pool:
            queries["test"] = scaler.transform(X[test])
            if isinstance(reg, Ridge):
                test_features.append(queries["test"])
        selected, key = np.flatnonzero(va), "val"
        if isinstance(reg, LocalRidge) and reg.val_subsample and len(selected) > reg.val_subsample:
            rng = np.random.default_rng(reg.seed + k)
            selected = np.sort(rng.choice(selected, reg.val_subsample, replace=False))
            queries["tune"] = scaler.transform(X[selected])
            key = "tune"
        sessions.append(reg.session(scaler.transform(X[tr]), (y[tr] - mu) / sd, queries))
        masks.append(va)
        tune.append((selected, key))
        transforms.append((mu, sd))

    def score(params):
        residuals = []
        for session, (idx, key), (mu, sd) in zip(sessions, tune, transforms):
            if isinstance(reg, (KernelSVR, LocalRidge)):
                pred = session.predict(params, keys=[key])[key]
            else:
                pred = session.predict(params)["val"]
            residuals.append((pred - (y[idx] - mu) / sd) * sd)
        return _residual_score(residuals, cv_agg)

    if isinstance(reg, LocalRidge):
        train_limit = int(pool.sum()) - max(int(mask.sum()) for mask in masks)
        candidates = [n for n in reg.neighbors if n <= train_limit] or [train_limit]
        best_n = min(candidates, key=lambda n: score({"n_neighbors": n, "alpha": reg.alpha0}))
        best = min(({"n_neighbors": best_n, "alpha": a} for a in reg.alphas), key=score)
    elif isinstance(reg, Ridge):
        alphas = np.array([p["alpha"] for p in reg.grid], dtype=np.float64)
        scores = _backend.ridge_path_cv_rmse(
            sessions, masks, y, alphas, fold_weighted=(cv_agg == "fold_weighted"),
            target_transforms=transforms)
        if verbose:
            for p, value in zip(reg.grid, scores):
                print(f"  {p} -> CV RMSE {value:.4g}", file=sys.stderr)
        best = reg.grid[int(np.argmin(scores))]
    else:
        def log_score(p):
            value = score(p)
            if verbose:
                print(f"  {p} -> CV RMSE {value:.4g}", file=sys.stderr)
            return value
        best = reg.grid[0] if len(reg.grid) == 1 and not verbose else min(reg.grid, key=log_score)

    oof = np.full(len(y), np.nan)
    test_preds = []
    for session, va, (mu, sd) in zip(sessions, masks, transforms):
        keys = ["val"] if use_refit_pool else ["val", "test"]
        pred = session.predict(best, keys=keys) if isinstance(reg, LocalRidge) else session.predict(best)
        oof[va] = pred["val"] * sd + mu
        if not use_refit_pool:
            test_preds.append(pred["test"] * sd + mu)
    if use_refit_pool:
        scaler, mu, sd = pool_transforms
        pool_session = reg.session(scaler.transform(X[pool]), (y[pool] - mu) / sd,
                                   {"test": scaler.transform(X[test])})
        pt = pool_session.predict(best, keys=["test"])["test"] * sd + mu
    else:
        pt = np.mean(test_preds, axis=0)

    po, yt, yo = oof[pool], y[test], y[pool]
    lo, hi = float(yo.min()), float(yo.max())
    outside = (yt < lo) | (yt > hi)
    slope = None
    if outside.sum() >= 3 and np.ptp(yt[outside]) > 0:
        slope = float(np.polyfit(yt[outside], pt[outside], 1)[0])
    diag = _diagnostic(reg, sessions, test_features, best, outside, np.abs(pt - yt))
    return Result(ds.name, split.kind, reg.name, feats, best, metrics(yo, po), metrics(yt, pt),
                  metrics(yt[~outside], pt[~outside]), metrics(yt[outside], pt[outside]), (lo, hi),
                  float(outside.mean()), float(((pt < lo) | (pt > hi)).mean()), slope, time.perf_counter() - t0,
                  yt, pt, yo, po, diag, preprocessing, cv_agg, "pool_refit" if use_refit_pool else "fold_ensemble")
