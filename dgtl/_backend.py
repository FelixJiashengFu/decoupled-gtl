"""Optional Rust (`dgtl_core`) dispatch with transparent pure-NumPy fallback."""
from __future__ import annotations

import os
from operator import index

import numpy as np

try:
    import dgtl_core as _RUST
except ImportError:
    _RUST = None


def has_rust() -> bool:
    """Return True when the compiled `dgtl_core` extension is active."""
    return _RUST is not None and os.environ.get("DGTL_DISABLE_RUST", "0") != "1"


def backend_name() -> str:
    return f"rust (dgtl_core {_RUST.__version__})" if has_rust() else "python (numpy)"


def _f64_c(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64_c(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int64)


def validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    return alpha


def topk_neighbors_from_gram(gq: np.ndarray, sq_q: np.ndarray, sq_t: np.ndarray, k: int) -> np.ndarray:
    """Return the `k` nearest indices per query, breaking ties by training index."""
    gq, sq_q, sq_t = _f64_c(gq), _f64_c(sq_q), _f64_c(sq_t)
    k = index(k)
    if gq.ndim != 2 or sq_q.shape != (gq.shape[0],) or sq_t.shape != (gq.shape[1],):
        raise ValueError("squared norm arrays must match the Gram matrix dimensions")
    if not 1 <= k <= gq.shape[1]:
        raise ValueError("k must be between 1 and the number of training rows")
    if has_rust():
        return _RUST.topk_neighbors_from_gram(gq, sq_q, sq_t, k)
    d = np.maximum(0.0, sq_q[:, None] + sq_t[None, :] - 2.0 * gq)
    return np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int64, copy=True)


def local_ridge_predict(
    gtt: np.ndarray,
    gq: np.ndarray,
    ytr: np.ndarray,
    order: np.ndarray,
    n_neighbors: int,
    alpha: float,
) -> np.ndarray:
    """Doubly-centered dual Local Ridge prediction across queries."""
    gtt, gq, ytr, order = _f64_c(gtt), _f64_c(gq), _f64_c(ytr), _i64_c(order)
    n = index(n_neighbors)
    alpha = validate_alpha(alpha)
    if ytr.ndim != 1 or gtt.shape != (len(ytr), len(ytr)) or gq.ndim != 2 or gq.shape[1] != len(ytr):
        raise ValueError("Gram matrix dimensions must match the training targets")
    if order.ndim != 2 or len(order) != len(gq) or not 1 <= n <= min(order.shape[1], len(ytr)):
        raise ValueError("neighbor count and order must match the cached queries and training rows")
    if has_rust():
        return _RUST.local_ridge_predict(gtt, gq, ytr, order, n, alpha)
    if (order[:, :n] < 0).any() or (order[:, :n] >= len(ytr)).any():
        raise ValueError("neighbor index out of bounds")
    reg = max(alpha, 1e-10)
    eye = np.eye(n, dtype=np.float64)
    pred = np.empty(len(gq), dtype=np.float64)
    for i in range(len(gq)):
        nb = order[i, :n]
        K = gtt[np.ix_(nb, nb)]
        kq = gq[i, nb]
        yb = ytr[nb]
        rm = K.mean(0)
        km = K.mean()
        Kc = K - rm[None, :] - rm[:, None] + km
        kc = kq - rm - kq.mean() + km
        a = np.linalg.solve(Kc + reg * eye, yb - yb.mean())
        pred[i] = float(kc @ a + yb.mean())
    return pred


def fused_rbf_from_gram(
    gram: np.ndarray,
    sq_a: np.ndarray,
    sq_b: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute RBF kernel `exp(-gamma * d^2)` and row-wise max similarity in one pass."""
    gram, sq_a, sq_b = _f64_c(gram), _f64_c(sq_a), _f64_c(sq_b)
    if gram.ndim != 2 or sq_a.shape != (gram.shape[0],) or sq_b.shape != (gram.shape[1],):
        raise ValueError("squared norm arrays must match the Gram matrix dimensions")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and non-negative")
    if has_rust():
        return _RUST.fused_rbf_from_gram(gram, sq_a, sq_b, gamma)
    d2 = np.maximum(0.0, sq_a[:, None] + sq_b[None, :] - 2.0 * gram)
    K = np.exp(-gamma * d2)
    row_max = K.max(1) if K.shape[1] > 0 else np.zeros(K.shape[0], dtype=np.float64)
    return K, row_max


def ridge_path_cv_rmse(
    sessions: list,
    val_masks: list[np.ndarray],
    z: np.ndarray,
    alphas: np.ndarray,
    *,
    fold_weighted: bool = False,
    target_transforms=None,
) -> np.ndarray:
    """Evaluate Ridge alpha candidates, optionally converting back to the target units."""
    transforms = target_transforms if target_transforms is not None else [(0.0, 1.0)] * len(sessions)
    if has_rust() and sessions:
        q_folds = [_f64_c(s.Q["val"]) for s in sessions]
        s_folds = [_f64_c(s.s) for s in sessions]
        c_folds = [_f64_c(s.c * sd) for s, (_, sd) in zip(sessions, transforms)]
        z_folds = [_f64_c(z[va]) for va in val_masks]
        ybars = [float(s.ybar * sd + mu) for s, (mu, sd) in zip(sessions, transforms)]
        tols = [float(s.tol) for s in sessions]
        return _RUST.ridge_path_cv_rmse(
            q_folds, s_folds, c_folds, z_folds, ybars, tols, _f64_c(alphas), bool(fold_weighted)
        )

    n_total = sum(int(va.sum()) for va in val_masks)
    out = np.empty(len(alphas), dtype=np.float64)
    for idx, a in enumerate(alphas):
        aggregate = 0.0
        for s, va, (mu, sd) in zip(sessions, val_masks, transforms):
            err = s.predict({"alpha": float(a)})["val"] * sd + mu - z[va]
            se = float(err @ err)
            aggregate += np.sqrt(len(err) * se) if fold_weighted else se
        mean = aggregate / max(n_total, 1)
        out[idx] = mean if fold_weighted else np.sqrt(mean)
    return out


def ridge_max_contrib(x_query: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Compute Ridge reliability diagnostic `max_j |x_j w_j|` (Paper Sec. IV E)."""
    x_query, coef = _f64_c(x_query), _f64_c(coef)
    if x_query.ndim != 2 or coef.shape != (x_query.shape[1],):
        raise ValueError("one coefficient per query column is required")
    if has_rust():
        return _RUST.ridge_max_contrib(x_query, coef)
    return np.abs(x_query * coef[None, :]).max(1, initial=0.0)


def build_triplets(
    src: np.ndarray,
    dst: np.ndarray,
    image: np.ndarray,
    vec: np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate non-backtracking `(k -> j -> i)` edge pairs and angles in `[0, pi]`."""
    src, dst, image, vec = _i64_c(src), _i64_c(dst), _i64_c(image), _f64_c(vec)
    n_atoms = index(n_atoms)
    if n_atoms < 0:
        raise ValueError("n_atoms must be non-negative")
    if src.ndim != 1 or dst.shape != src.shape or image.shape != (len(src), 3) or vec.shape != image.shape:
        raise ValueError("edge arrays must have shapes (n_edges,) and (n_edges, 3)")
    if has_rust():
        return _RUST.build_triplets(src, dst, image, vec, n_atoms)

    n_edges = len(src)
    if n_edges == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if (src < 0).any() or (dst < 0).any() or (src >= n_atoms).any() or (dst >= n_atoms).any():
        raise ValueError("edge has out-of-range atom index")

    order = np.argsort(dst, kind="stable")
    counts = np.bincount(dst, minlength=n_atoms)
    starts = np.cumsum(counts) - counts
    n_in = counts[src]
    idx_ji = np.repeat(np.arange(n_edges, dtype=np.int64), n_in)
    offs = np.arange(int(n_in.sum()), dtype=np.int64) - np.repeat(np.cumsum(n_in) - n_in, n_in)
    idx_kj = order[starts[src][idx_ji] + offs]
    opposite_image = (image[idx_kj] == -image[idx_ji]) & (image[idx_ji] != np.iinfo(np.int64).min)
    back = (src[idx_kj] == dst[idx_ji]) & np.all(opposite_image, axis=1)
    idx_kj, idx_ji = idx_kj[~back], idx_ji[~back]
    v_ji, v_kj = vec[idx_ji], vec[idx_kj]
    a = (v_ji * v_kj).sum(-1)
    b = np.linalg.norm(np.cross(v_ji, v_kj), axis=-1)
    return idx_kj, idx_ji, np.arctan2(b, a)
