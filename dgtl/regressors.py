"""Second-stage regressors on frozen features.

Each regressor opens a *session* per training fold: the expensive, hyperparameter-
independent work (eigendecomposition, kernel matrices, neighbour search) is done once,
after which every grid point is cheap. This is what makes the paper's full grids run on
a laptop CPU instead of needing a GPU SVR.
"""
from __future__ import annotations

from operator import index

import numpy as np
from sklearn.svm import SVR

from . import _backend


def _session_inputs(Xtr, ytr, queries):
    Xtr, ytr = np.asarray(Xtr, dtype=np.float64), np.asarray(ytr, dtype=np.float64)
    if Xtr.ndim != 2 or 0 in Xtr.shape or ytr.shape != (len(Xtr),):
        raise ValueError("training requires a nonempty 2-D feature matrix and one target per row")
    if not np.isfinite(Xtr).all() or not np.isfinite(ytr).all():
        raise ValueError("training features and targets must be finite")
    queries = {k: np.asarray(Xq, dtype=np.float64) for k, Xq in queries.items()}
    for key, Xq in queries.items():
        if Xq.ndim != 2 or Xq.shape[1] != Xtr.shape[1] or not np.isfinite(Xq).all():
            raise ValueError(f"query {key!r} must have finite values and the same columns as training features")
    return Xtr, ytr, queries


# --------------------------------------------------------------------------- ridge
class RidgeSession:
    """Exact ridge path from one eigendecomposition (intercept unpenalised, like sklearn)."""

    def __init__(self, Xtr, ytr, queries):
        Xtr, ytr, queries = _session_inputs(Xtr, ytr, queries)
        self.mu, self.ybar = Xtr.mean(0), ytr.mean()
        Xc = Xtr - self.mu
        n, d = Xc.shape
        if n >= d:
            s, V = np.linalg.eigh(Xc.T @ Xc)
        else:                                   # dual form: fewer samples than features
            s, U = np.linalg.eigh(Xc @ Xc.T)
        self.s = np.maximum(s, 0.0)
        self.tol = self.s.max() * max(n, d) * np.finfo(float).eps
        if n < d:
            scale = np.divide(1.0, np.sqrt(self.s), out=np.zeros_like(self.s), where=self.s > self.tol)
            V = Xc.T @ (U * scale)
        self.V = V
        self.c = self.V.T @ (Xc.T @ (ytr - self.ybar))
        self.Q = {k: (Xq - self.mu) @ self.V for k, Xq in queries.items()}

    def _inv(self, alpha):
        alpha = _backend.validate_alpha(alpha)
        # At alpha = 0, invert only the eigenvalues above the numerical rank threshold.
        return np.divide(1.0, np.maximum(self.s, 1e-300) + alpha,
                         out=np.zeros_like(self.s), where=self.s > self.tol)

    def predict(self, p, keys=None):
        w = self._inv(p["alpha"]) * self.c
        return {k: self.Q[k] @ w + self.ybar for k in (self.Q if keys is None else keys)}

    def coef(self, p):
        return self.V @ (self._inv(p["alpha"]) * self.c)

    def diagnostic(self, p, Xq):
        """max_j |x_j w_j|: the largest single-feature contribution (paper Sec. IV E)."""
        return _backend.ridge_max_contrib(Xq, self.coef(p))


class Ridge:
    name = "ridge"

    def __init__(self, alpha_max=10.0, alpha_step=0.05):
        alpha_max = _backend.validate_alpha(alpha_max)
        if not np.isfinite(alpha_step) or alpha_step <= 0:
            raise ValueError("alpha_step must be finite and positive")
        self.grid = [{"alpha": float(a)} for a in np.arange(0.0, alpha_max + 1e-9, alpha_step)]

    def session(self, Xtr, ytr, queries):
        return RidgeSession(Xtr, ytr, queries)


# --------------------------------------------------------------------------- SVR
class SVRSession:
    def __init__(self, Xtr, ytr, queries, kernel, degree, max_iter):
        Xtr, ytr, queries = _session_inputs(Xtr, ytr, queries)
        self.ytr, self.kernel, self.max_iter = ytr, kernel, max_iter
        variance = Xtr.var()
        self.gamma = 1.0 / (Xtr.shape[1] * variance) if variance > 0 else 1.0  # sklearn gamma='scale'
        self._max_sim = {}
        if kernel == "rbf":
            sq_t = np.einsum("ij,ij->i", Xtr, Xtr)
            self.Ktt, _ = _backend.fused_rbf_from_gram(Xtr @ Xtr.T, sq_t, sq_t, self.gamma)
            self.Kq = {}
            for k, Xq in queries.items():
                sq_q = np.einsum("ij,ij->i", Xq, Xq)
                K, max_s = _backend.fused_rbf_from_gram(Xq @ Xtr.T, sq_q, sq_t, self.gamma)
                self.Kq[k] = K
                self._max_sim[k] = max_s
        elif kernel == "linear":
            self.Ktt = Xtr @ Xtr.T
            self.Kq = {k: Xq @ Xtr.T for k, Xq in queries.items()}
        elif kernel == "poly":
            self.Ktt = (self.gamma * (Xtr @ Xtr.T)) ** degree
            self.Kq = {k: (self.gamma * (Xq @ Xtr.T)) ** degree for k, Xq in queries.items()}
        else:
            raise ValueError(kernel)

    def predict(self, p, keys=None):
        m = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"], cache_size=2000, max_iter=self.max_iter)
        m.fit(self.Ktt, self.ytr)
        return {k: m.predict(self.Kq[k]) if len(self.Kq[k]) else np.empty(0)
                for k in (self.Kq if keys is None else keys)}

    def diagnostic(self, p, key="test"):
        """1 - max_i K(x, x_i): distance to the nearest training point in RBF kernel space."""
        if self.kernel != "rbf":
            raise ValueError("dissimilarity diagnostic is defined for the RBF kernel")
        if key in self._max_sim:
            return 1.0 - self._max_sim[key]
        return 1.0 - self.Kq[key].max(1)


class KernelSVR:
    def __init__(self, kernel="rbf", grid="paper", degree=3, max_iter=-1):
        if kernel not in ("rbf", "linear", "poly"):
            raise ValueError(f"unsupported SVR kernel {kernel!r}")
        if kernel == "poly":
            degree = index(degree)
            if degree < 0:
                raise ValueError("polynomial degree must be non-negative")
        self.kernel, self.degree, self.max_iter = kernel, degree, max_iter
        self.name = "svr" if kernel == "rbf" else f"svr_{kernel}"
        if not isinstance(grid, str):
            self.grid = list(grid)
            if not self.grid:
                raise ValueError("SVR grid must not be empty")
        elif grid == "paper":    # C: 10..1000 in 5 geometric steps; eps: 0..0.06 step 0.02
            self.grid = [{"C": float(c), "epsilon": float(e)}
                         for c in np.geomspace(10, 1000, 5) for e in np.arange(0, 0.0601, 0.02)]
        elif grid == "medium":   # 6 of the paper's 20 points; used for the ablation runs
            self.grid = [{"C": float(c), "epsilon": float(e)} for c in (10.0, 100.0, 1000.0) for e in (0.0, 0.02)]
        elif grid == "fast":
            self.grid = [{"C": float(c), "epsilon": 0.02} for c in (10.0, 100.0)]
        else:
            raise ValueError(f"unknown SVR grid {grid!r}")

    def session(self, Xtr, ytr, queries):
        return SVRSession(Xtr, ytr, queries, self.kernel, self.degree, self.max_iter)


# --------------------------------------------------------------------------- similarity-based (local) ridge
class LocalRidgeSession:
    """For each query: ridge on its n nearest training points (Lee et al. 2025 style).

    Solved in dual form from one global Gram matrix; the local centring is applied
    algebraically, so each query costs one n x n solve.
    """

    def __init__(self, Xtr, ytr, queries, n_max):
        Xtr, ytr, queries = _session_inputs(Xtr, ytr, queries)
        self.ytr = ytr
        self.Gtt = Xtr @ Xtr.T
        self.Gq, self.order = {}, {}
        sq_t = np.einsum("ij,ij->i", Xtr, Xtr)
        kk = min(n_max, len(ytr))
        for k, Xq in queries.items():
            G = Xq @ Xtr.T
            sq_q = np.einsum("ij,ij->i", Xq, Xq)
            self.Gq[k] = G
            self.order[k] = _backend.topk_neighbors_from_gram(G, sq_q, sq_t, kk)

    def predict(self, p, keys=None):
        n = min(index(p["n_neighbors"]), len(self.ytr))
        out = {}
        for k in (self.Gq if keys is None else keys):
            out[k] = _backend.local_ridge_predict(self.Gtt, self.Gq[k], self.ytr, self.order[k], n, p["alpha"])
        return out


class LocalRidge:
    name = "local_ridge"

    def __init__(self, neighbors=range(10, 201, 10), alphas=np.arange(0.0, 1.0001, 0.05), alpha0=0.05,
                 val_subsample=300, seed=0, refit_pool=False):
        self.neighbors = [index(n) for n in neighbors]
        self.alphas = [_backend.validate_alpha(a) for a in alphas]
        self.alpha0 = _backend.validate_alpha(alpha0)
        if not self.neighbors or min(self.neighbors) <= 0 or not self.alphas:
            raise ValueError("LocalRidge requires positive neighbor counts and at least one alpha")
        if val_subsample is not None and index(val_subsample) < 0:
            raise ValueError("val_subsample must be non-negative")
        self.val_subsample, self.seed, self.refit_pool = val_subsample, seed, refit_pool
        self.grid = None           # tuned in two stages by the pipeline (n first, then alpha)

    def session(self, Xtr, ytr, queries):
        return LocalRidgeSession(Xtr, ytr, queries, max(self.neighbors))


# --------------------------------------------------------------------------- small MLP head
class MLPSession:
    def __init__(self, Xtr, ytr, queries, seed):
        self.Xtr, self.ytr, self.queries = _session_inputs(Xtr, ytr, queries)
        self.seed = seed

    def predict(self, p, keys=None):
        from sklearn.neural_network import MLPRegressor

        early_stop = len(self.ytr) >= 5  # R² validation needs at least two rows
        train_size = len(self.ytr) - int(np.ceil(0.25 * len(self.ytr))) if early_stop else len(self.ytr)
        m = MLPRegressor(hidden_layer_sizes=(512, 128, 128), learning_rate_init=1e-4, batch_size=min(32, train_size),
                         early_stopping=early_stop, validation_fraction=0.25, n_iter_no_change=5, max_iter=200,
                         random_state=self.seed).fit(self.Xtr, self.ytr)
        return {k: m.predict(self.queries[k]) if len(self.queries[k]) else np.empty(0)
                for k in (self.queries if keys is None else keys)}


class MLP:
    """Neural-network head on the frozen features (512-128-128, as in the paper's comparison;
    ReLU here via scikit-learn; use `mlp_softplus` for the paper's Softplus + AdamW variant)."""
    name = "mlp"

    def __init__(self, seed=0):
        self.seed, self.grid = seed, [{}]

    def session(self, Xtr, ytr, queries):
        return MLPSession(Xtr, ytr, queries, self.seed)


class MLPSoftplusSession:
    """Paper Sec. IV A/C neural head: 512-128-128 with Softplus activations & AdamW."""

    def __init__(self, Xtr, ytr, queries, seed, max_epochs=200, batch_size=32, lr=1e-4, weight_decay=1e-4):
        self.Xtr, self.ytr, self.queries = _session_inputs(Xtr, ytr, queries)
        self.seed, self.max_epochs, self.batch_size = seed, max_epochs, batch_size
        self.lr, self.weight_decay = lr, weight_decay

    @staticmethod
    def _softplus(x):
        return np.logaddexp(0.0, x)

    @staticmethod
    def _sigmoid(x):
        return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(x, 0.0, 500.0))),
                        np.exp(np.clip(x, -500.0, 0.0)) / (1.0 + np.exp(np.clip(x, -500.0, 0.0))))

    def _forward(self, X, params):
        h = X
        cache = []
        for idx, (W, b) in enumerate(params):
            z = h @ W + b
            if idx < len(params) - 1:
                a = self._softplus(z)
                cache.append((h, z))
                h = a
            else:
                cache.append((h, z))
                h = z
        return h.ravel(), cache

    def predict(self, p, keys=None):
        rng = np.random.default_rng(self.seed)
        n, d = self.Xtr.shape
        perm = rng.permutation(n)
        n_val = max(1, int(round(0.25 * n))) if n >= 4 else 0
        if n_val > 0:
            Xva, yva = self.Xtr[perm[:n_val]], self.ytr[perm[:n_val]]
            Xtr, ytr = self.Xtr[perm[n_val:]], self.ytr[perm[n_val:]]
        else:
            Xtr, ytr, Xva, yva = self.Xtr, self.ytr, self.Xtr, self.ytr

        dims = (d, 512, 128, 128, 1)
        params = [
            [rng.normal(0.0, np.sqrt(2.0 / dims[i]), size=(dims[i], dims[i + 1])),
             np.zeros(dims[i + 1], dtype=np.float64)]
            for i in range(len(dims) - 1)
        ]
        m_buf = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        v_buf = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        lr = self.lr
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_rmse = np.inf
        best_params = [[W.copy(), b.copy()] for W, b in params]
        stale = 0

        for _epoch in range(self.max_epochs):
            order = rng.permutation(len(Xtr))
            for start in range(0, len(Xtr), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = Xtr[idx], ytr[idx]
                pred, cache = self._forward(xb, params)
                grad_out = (2.0 / len(xb)) * (pred - yb)[:, None]
                grads = [None] * len(params)
                g = grad_out
                for layer in range(len(params) - 1, -1, -1):
                    h_in, z_pre = cache[layer]
                    if layer < len(params) - 1:
                        g = g * self._sigmoid(z_pre)
                    dW = h_in.T @ g
                    db = g.sum(0)
                    grads[layer] = (dW, db)
                    if layer > 0:
                        g = g @ params[layer][0].T

                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                for layer in range(len(params)):
                    W, b = params[layer]
                    dW, db = grads[layer]
                    W *= (1.0 - lr * self.weight_decay)
                    for i_p, (arr, grad) in enumerate(((W, dW), (b, db))):
                        m_buf[layer][i_p] = beta1 * m_buf[layer][i_p] + (1.0 - beta1) * grad
                        v_buf[layer][i_p] = beta2 * v_buf[layer][i_p] + (1.0 - beta2) * (grad * grad)
                        m_hat = m_buf[layer][i_p] / bc1
                        v_hat = v_buf[layer][i_p] / bc2
                        arr -= lr * m_hat / (np.sqrt(v_hat) + eps)

            va_pred, _ = self._forward(Xva, params)
            va_rmse = float(np.sqrt(np.mean((va_pred - yva) ** 2)))
            if va_rmse < best_rmse:
                best_rmse = va_rmse
                best_params = [[W.copy(), b.copy()] for W, b in params]
                stale = 0
            else:
                stale += 1
                if stale % 2 == 0:
                    lr *= 0.5
                if stale >= 5:
                    break

        return {k: self._forward(self.queries[k], best_params)[0]
                for k in (self.queries if keys is None else keys)}


class MLPSoftplus:
    """NumPy neural head inspired by Sec. IV A/C (512-128-128, Softplus, AdamW, 3:1 early stop)."""
    name = "mlp_softplus"

    def __init__(self, seed=0, max_epochs=200):
        self.max_epochs = index(max_epochs)
        if self.max_epochs <= 0:
            raise ValueError("max_epochs must be positive")
        self.seed, self.grid = seed, [{}]

    def session(self, Xtr, ytr, queries):
        return MLPSoftplusSession(Xtr, ytr, queries, self.seed, max_epochs=self.max_epochs)


def get_regressor(name: str, svr_grid="paper", *, local_ridge_refit_pool=False):
    if name == "ridge":
        return Ridge()
    if name == "svr":
        return KernelSVR("rbf", svr_grid)
    if name in ("svr_linear", "svr_poly"):       # capped: unbounded kernels can stall libsvm at large C
        return KernelSVR(name.split("_")[1], svr_grid, max_iter=500_000)
    if name == "local_ridge":
        return LocalRidge(refit_pool=local_ridge_refit_pool)
    if name == "mlp":
        return MLP()
    if name == "mlp_softplus":
        return MLPSoftplus()
    raise ValueError(f"unknown regressor {name!r}")


REGRESSORS = ("ridge", "svr", "svr_linear", "svr_poly", "local_ridge", "mlp", "mlp_softplus")
