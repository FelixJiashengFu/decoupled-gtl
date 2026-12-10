"""Regressions for small, constant, or tied feature tables and backend contracts."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge
from sklearn.svm import SVR

from dgtl import _backend
from dgtl.regressors import KernelSVR, LocalRidge, Ridge


@pytest.fixture(params=["numpy", "rust"])
def backend_mode(request, monkeypatch):
    if request.param == "rust" and _backend._RUST is None:
        pytest.skip("dgtl_core Rust extension not built")
    monkeypatch.setenv("DGTL_DISABLE_RUST", "1" if request.param == "numpy" else "0")


@pytest.mark.parametrize("kernel", ["rbf", "poly"])
def test_svr_constant_feature_scale_gamma(backend_mode, kernel):
    x_train = np.full((6, 2), 0.25)
    y_train = np.arange(6.0)
    x_query = np.array([[0.25, 0.25], [0.3, 0.7]])
    params = {"C": 10, "epsilon": 0.02}
    model = KernelSVR(kernel).session(x_train, y_train, {"test": x_query, "empty": x_query[:0]})
    reference = SVR(kernel=kernel, gamma="scale", **params).fit(x_train, y_train)
    assert model.gamma == 1.0
    np.testing.assert_allclose(model.predict(params)["test"], reference.predict(x_query))
    assert model.predict(params, keys=["empty"])["empty"].shape == (0,)


def test_tied_neighbor_cutoff_prefers_lowest_training_indices(backend_mode):
    squared_norms = np.array([3, 1, 1, 3, 0, 2, 0, 1, 3, 2, 0, 4, 4, 0, 1, 4, 0, 2, 4, 1, 1, 0, 0, 3])
    gram = np.zeros((1, len(squared_norms)))
    order = _backend.topk_neighbors_from_gram(gram, np.zeros(1), squared_norms, 5)
    np.testing.assert_array_equal(order, [[4, 6, 10, 13, 16]])
    with pytest.raises(ValueError, match="k must"):
        _backend.topk_neighbors_from_gram(gram, np.zeros(1), squared_norms, 0)


def test_local_ridge_small_training_set(backend_mode):
    x_train = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]])
    y_train = np.array([2.0, 3.0, 5.0])
    x_query = np.array([[1.0, 1.5], [3.0, 0.0]])
    model = LocalRidge().session(x_train, y_train, {"test": x_query})
    predicted = model.predict({"n_neighbors": 200, "alpha": 0.2})["test"]
    np.testing.assert_allclose(predicted, SkRidge(alpha=0.2).fit(x_train, y_train).predict(x_query))

    for alpha in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="alpha must be finite and non-negative"):
            model.predict({"n_neighbors": 3, "alpha": alpha})


def test_ridge_constant_features_and_selected_queries():
    x_train = np.full((2, 10), 0.25)
    y_train = np.array([2, 7])
    x_query = np.zeros((3, 10))
    session = Ridge().session(x_train, y_train, {"val": x_query, "test": x_query})
    with np.errstate(all="raise"):
        prediction = session.predict({"alpha": 0.0}, keys=["test"])
    assert set(prediction) == {"test"}
    np.testing.assert_array_equal(prediction["test"], np.full(3, 4.5))
    with pytest.raises(ValueError, match="one target per row"):
        Ridge().session(x_train, y_train[:, None], {})


def test_triplets_reject_edges_without_atoms(backend_mode):
    with pytest.raises(ValueError, match="out-of-range atom index"):
        _backend.build_triplets(np.array([0]), np.array([0]), np.zeros((1, 3)), np.zeros((1, 3)), 0)


@pytest.mark.skipif(_backend._RUST is None, reason="dgtl_core Rust extension not built")
def test_raw_rust_binding_rejects_fortran_gram():
    gram = np.asfortranarray(np.arange(6.0).reshape(2, 3))
    with pytest.raises(ValueError, match="gram must be C-contiguous"):
        _backend._RUST.fused_rbf_from_gram(gram, np.zeros(2), np.zeros(3), 1.0)
