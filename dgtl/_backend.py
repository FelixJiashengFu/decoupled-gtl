"""Optional Rust (`dgtl_core`) dispatch with transparent pure-NumPy fallback."""
from __future__ import annotations

import os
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


def topk_neighbors_from_gram(gq: np.ndarray, sq_q: np.ndarray, sq_t: np.ndarray, k: int) -> np.ndarray:
    """Return sorted indices of the `k` nearest training points per query row."""
    if has_rust() and k > 0:
        return _RUST.topk_neighbors_from_gram(_f64_c(gq), _f64_c(sq_q), _f64_c(sq_t), int(k))
    d = np.maximum(0.0, sq_q[:, None] + sq_t[None, :] - 2.0 * gq)
    if k < d.shape[1]:
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        return np.take_along_axis(part, np.argsort(np.take_along_axis(d, part, 1), axis=1), axis=1).astype(np.int64)
    return np.argsort(d, axis=1).astype(np.int64)


def local_ridge_predict(
    gtt: np.ndarray,
    gq: np.ndarray,
    ytr: np.ndarray,
    order: np.ndarray,
    n_neighbors: int,
    alpha: float,
) -> np.ndarray:
    """Doubly-centered dual Local Ridge prediction across queries."""
    if has_rust() and n_neighbors > 0:
        return _RUST.local_ridge_predict(
            _f64_c(gtt),
            _f64_c(gq),
            _f64_c(ytr),
            _i64_c(order),
            int(n_neighbors),
            float(alpha),
        )
    n = int(n_neighbors)
    reg = max(float(alpha), 1e-10)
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
    if has_rust():
        return _RUST.fused_rbf_from_gram(_f64_c(gram), _f64_c(sq_a), _f64_c(sq_b), float(gamma))
    d2 = np.maximum(0.0, sq_a[:, None] + sq_b[None, :] - 2.0 * gram)
    K = np.exp(-float(gamma) * d2)
    row_max = K.max(1) if K.shape[1] > 0 else np.zeros(K.shape[0], dtype=np.float64)
    return K, row_max


def ridge_path_cv_rmse(
    sessions: list,
    val_masks: list[np.ndarray],
    z: np.ndarray,
    alphas: np.ndarray,
    *,
    fold_weighted: bool = False,
) -> np.ndarray:
    """Evaluate CV RMSE across all candidate Ridge `alpha` values."""
    if has_rust() and len(sessions) > 0:
        q_folds = [_f64_c(s.Q["val"]) for s in sessions]
        s_folds = [_f64_c(s.s) for s in sessions]
        c_folds = [_f64_c(s.c) for s in sessions]
        z_folds = [_f64_c(z[va]) for va in val_masks]
        ybars = [float(s.ybar) for s in sessions]
        tols = [float(s.tol) for s in sessions]
        return _RUST.ridge_path_cv_rmse(
            q_folds, s_folds, c_folds, z_folds, ybars, tols, _f64_c(alphas), bool(fold_weighted)
        )

    n_total = sum(int(va.sum()) for va in val_masks)
    out = np.empty(len(alphas), dtype=np.float64)
    for idx, a in enumerate(alphas):
        p = {"alpha": float(a)}
        if fold_weighted:
            ws = 0.0
            for s, va in zip(sessions, val_masks):
                n_va = int(va.sum())
                if n_va > 0:
                    err = s.predict(p)["val"] - z[va]
                    ws += n_va * float(np.sqrt(np.mean(err * err)))
            out[idx] = ws / max(n_total, 1)
        else:
            se = 0.0
            for s, va in zip(sessions, val_masks):
                err = s.predict(p)["val"] - z[va]
                se += float(np.dot(err, err))
            out[idx] = float(np.sqrt(se / max(n_total, 1)))
    return out


def ridge_max_contrib(x_query: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Compute Ridge reliability diagnostic `max_j |x_j w_j|` (Paper Sec. IV E)."""
    if has_rust():
        return _RUST.ridge_max_contrib(_f64_c(x_query), _f64_c(coef))
    return np.abs(x_query * coef[None, :]).max(1)


def build_triplets(
    src: np.ndarray,
    dst: np.ndarray,
    image: np.ndarray,
    vec: np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate non-backtracking `(k -> j -> i)` edge pairs and angles in `[0, pi]`."""
    if has_rust():
        return _RUST.build_triplets(_i64_c(src), _i64_c(dst), _i64_c(image), _f64_c(vec), int(n_atoms))

    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    image = np.asarray(image, dtype=np.int64)
    vec = np.asarray(vec, dtype=np.float64)
    n_edges = len(src)
    if n_edges == 0 or n_atoms == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    order = np.argsort(dst, kind="stable")
    counts = np.bincount(dst, minlength=n_atoms)
    starts = np.cumsum(counts) - counts
    n_in = counts[src]
    idx_ji = np.repeat(np.arange(n_edges, dtype=np.int64), n_in)
    offs = np.arange(int(n_in.sum()), dtype=np.int64) - np.repeat(np.cumsum(n_in) - n_in, n_in)
    idx_kj = order[starts[src][idx_ji] + offs]
    back = (src[idx_kj] == dst[idx_ji]) & np.all(image[idx_kj] == -image[idx_ji], axis=1)
    idx_kj, idx_ji = idx_kj[~back], idx_ji[~back]
    v_ji, v_kj = vec[idx_ji], vec[idx_kj]
    a = (v_ji * v_kj).sum(-1)
    b = np.linalg.norm(np.cross(v_ji, v_kj), axis=-1)
    return idx_kj, idx_ji, np.arctan2(b, a)
