"""Numerical parity tests comparing compiled Rust (`dgtl_core`) kernels with pure NumPy."""
from __future__ import annotations

import os

import numpy as np
import pytest

from dgtl import _backend
from dgtl.regressors import KernelSVR, LocalRidge, Ridge


@pytest.fixture
def force_python(monkeypatch):
    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")


def test_backend_reports_active():
    if _backend._RUST is not None and os.environ.get("DGTL_DISABLE_RUST", "0") != "1":
        assert _backend.has_rust()
        assert "rust" in _backend.backend_name()
    else:
        assert not _backend.has_rust()
        assert "python" in _backend.backend_name()


@pytest.mark.skipif(_backend._RUST is None, reason="dgtl_core Rust extension not built")
def test_local_ridge_rust_vs_python_parity(monkeypatch):
    rng = np.random.default_rng(10)
    Xtr = rng.normal(size=(90, 24))
    ytr = rng.normal(size=90)
    Xq = rng.normal(size=(25, 24))
    # Inject exact duplicate training rows to also stress-test singular local Gram matrices
    Xtr[5] = Xtr[4]
    ytr[5] = ytr[4]

    monkeypatch.setenv("DGTL_DISABLE_RUST", "0")
    s_rs = LocalRidge(neighbors=[15, 30]).session(Xtr, ytr, {"q": Xq})
    p_rs = s_rs.predict({"n_neighbors": 15, "alpha": 0.15})["q"]
    p_rs0 = s_rs.predict({"n_neighbors": 30, "alpha": 0.0})["q"]

    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")
    s_py = LocalRidge(neighbors=[15, 30]).session(Xtr, ytr, {"q": Xq})
    p_py = s_py.predict({"n_neighbors": 15, "alpha": 0.15})["q"]
    p_py0 = s_py.predict({"n_neighbors": 30, "alpha": 0.0})["q"]

    assert np.max(np.abs(p_rs - p_py)) < 1e-11
    # At alpha=0 with n_neighbors > d, K_c + 1e-10*I has condition number ~1e11; Cholesky vs LU agrees to ~1e-3.
    assert np.max(np.abs(p_rs0 - p_py0)) < 1e-3

    # Without tied rows, top-k neighbor index ordering matches element-for-element
    X_u = rng.normal(size=(80, 16))
    y_u = rng.normal(size=80)
    monkeypatch.setenv("DGTL_DISABLE_RUST", "0")
    ord_rs = LocalRidge(neighbors=[15]).session(X_u, y_u, {"q": Xq[:, :16]}).order["q"]
    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")
    ord_py = LocalRidge(neighbors=[15]).session(X_u, y_u, {"q": Xq[:, :16]}).order["q"]
    assert np.array_equal(ord_rs, ord_py)


@pytest.mark.skipif(_backend._RUST is None, reason="dgtl_core Rust extension not built")
def test_fused_rbf_rust_vs_python_parity(monkeypatch):
    rng = np.random.default_rng(11)
    Xtr = rng.uniform(size=(75, 16))
    Xq = rng.uniform(size=(30, 16))

    monkeypatch.setenv("DGTL_DISABLE_RUST", "0")
    sr = KernelSVR("rbf").session(Xtr, rng.normal(size=75), {"test": Xq})
    diag_rs = sr.diagnostic({}, key="test")

    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")
    sp = KernelSVR("rbf").session(Xtr, rng.normal(size=75), {"test": Xq})
    diag_py = sp.diagnostic({}, key="test")

    assert np.max(np.abs(sr.Ktt - sp.Ktt)) < 1e-14
    assert np.max(np.abs(sr.Kq["test"] - sp.Kq["test"])) < 1e-14
    assert np.max(np.abs(diag_rs - diag_py)) < 1e-14


@pytest.mark.skipif(_backend._RUST is None, reason="dgtl_core Rust extension not built")
@pytest.mark.parametrize("shape", [(90, 14), (20, 45)])
@pytest.mark.parametrize("fold_weighted", [False, True])
def test_ridge_path_and_diag_rust_vs_python_parity(monkeypatch, shape, fold_weighted):
    rng = np.random.default_rng(12)
    n, d = shape
    X = rng.normal(size=(n, d))
    z = rng.normal(size=n)
    folds = np.arange(n) % 4
    sessions, val_masks = [], []
    r = Ridge(alpha_max=4.0, alpha_step=0.25)
    for k in range(4):
        tr = folds != k
        va = folds == k
        sessions.append(r.session(X[tr], z[tr], {"val": X[va]}))
        val_masks.append(va)
    alphas = np.array([p["alpha"] for p in r.grid], dtype=np.float64)

    monkeypatch.setenv("DGTL_DISABLE_RUST", "0")
    rs_scores = _backend.ridge_path_cv_rmse(sessions, val_masks, z, alphas, fold_weighted=fold_weighted)
    rs_diag = sessions[0].diagnostic({"alpha": 0.25}, X)

    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")
    py_scores = _backend.ridge_path_cv_rmse(sessions, val_masks, z, alphas, fold_weighted=fold_weighted)
    py_diag = sessions[0].diagnostic({"alpha": 0.25}, X)

    assert np.max(np.abs(rs_scores - py_scores)) < 1e-13
    assert np.max(np.abs(rs_diag - py_diag)) < 1e-14


@pytest.mark.skipif(_backend._RUST is None, reason="dgtl_core Rust extension not built")
def test_triplets_rust_vs_python_parity(monkeypatch):
    rng = np.random.default_rng(13)
    n_atoms, n_edges = 12, 64
    src = rng.integers(0, n_atoms, size=n_edges, dtype=np.int64)
    dst = rng.integers(0, n_atoms, size=n_edges, dtype=np.int64)
    image = rng.integers(-1, 2, size=(n_edges, 3), dtype=np.int64)
    # Include an explicit periodic backtracking pair (0 -> 1 with img [1,0,0] and 1 -> 0 with img [-1,0,0])
    src[0], dst[0], image[0] = 0, 1, [1, 0, 0]
    src[1], dst[1], image[1] = 1, 0, [-1, 0, 0]
    vec = rng.normal(size=(n_edges, 3))
    vec[0] = [2.0, 0.0, 0.0]
    vec[1] = [-2.0, 0.0, 0.0]

    monkeypatch.setenv("DGTL_DISABLE_RUST", "0")
    kj_rs, ji_rs, ang_rs = _backend.build_triplets(src, dst, image, vec, n_atoms)

    monkeypatch.setenv("DGTL_DISABLE_RUST", "1")
    kj_py, ji_py, ang_py = _backend.build_triplets(src, dst, image, vec, n_atoms)

    assert np.array_equal(kj_rs, kj_py)
    assert np.array_equal(ji_rs, ji_py)
    assert np.max(np.abs(ang_rs - ang_py)) < 1e-12
    assert not np.any((kj_rs == 0) & (ji_rs == 1))
    assert not np.any((kj_rs == 1) & (ji_rs == 0))
