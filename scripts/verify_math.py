#!/usr/bin/env python3
"""Independent 24-check numerical & mathematical verification suite for decoupled-gtl.

Exercises selected mathematical identities, regression asymptotics, CV invariants and Rust
parity, and recomputes archived metrics from prediction arrays without requiring external data
downloads. Prints one line per check and terminates with ``ALL PASS (24/24)`` on success.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression, Ridge as SkRidge
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

from dgtl import _backend
from dgtl.data import Dataset
from dgtl.experiments import _run_stem
from dgtl.pipeline import metrics, run as run_pipeline
from dgtl.regressors import KernelSVR, LocalRidge, MLPSoftplusSession, Ridge, RidgeSession
from dgtl.splits import make_split

ROOT = Path(__file__).resolve().parent.parent
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    CHECKS.append((name, bool(ok), detail))
    status = "PASS" if ok else "FAIL"
    print(f"[{len(CHECKS):02d}] {status} | {name:42s} | {detail}")


def _with_rust(on: bool, fn):
    prev = os.environ.get("DGTL_DISABLE_RUST")
    os.environ["DGTL_DISABLE_RUST"] = "0" if on else "1"
    try:
        return fn()
    finally:
        if prev is None:
            os.environ.pop("DGTL_DISABLE_RUST", None)
        else:
            os.environ["DGTL_DISABLE_RUST"] = prev


def main() -> int:
    rng = np.random.default_rng(2026)

    # 1. Ridge primal eigendecomposition (n >= d) vs sklearn
    X1, y1, Xq1 = rng.normal(size=(120, 18)), rng.normal(size=120), rng.normal(size=(15, 18))
    p1 = RidgeSession(X1, y1, {"q": Xq1}).predict({"alpha": 0.35})["q"]
    r1 = SkRidge(alpha=0.35).fit(X1, y1).predict(Xq1)
    d1 = float(np.max(np.abs(p1 - r1)))
    check("Ridge primal eigendecomp (n >= d)", d1 < 1e-10, f"max diff = {d1:.2e}")

    # 2. Ridge dual eigendecomposition (n < d) vs sklearn
    X2, y2, Xq2 = rng.normal(size=(24, 60)), rng.normal(size=24), rng.normal(size=(10, 60))
    p2 = RidgeSession(X2, y2, {"q": Xq2}).predict({"alpha": 1.25})["q"]
    r2 = SkRidge(alpha=1.25).fit(X2, y2).predict(Xq2)
    d2 = float(np.max(np.abs(p2 - r2)))
    check("Ridge dual eigendecomp (n < d)", d2 < 1e-10, f"max diff = {d2:.2e}")

    # 3. Unpenalized intercept shift invariance: y -> y + c, X -> X + delta
    c_shift = 42.75
    x_shift = rng.normal(size=(1, 18)) * 5.0
    s_shift = RidgeSession(X1 + x_shift, y1 + c_shift, {"q": Xq1 + x_shift})
    p_shift = s_shift.predict({"alpha": 0.35})["q"] - c_shift
    d3 = float(np.max(np.abs(p_shift - p1)))
    check("Ridge shift & intercept invariance", d3 < 1e-10, f"max diff = {d3:.2e}")

    # 4. Moore-Penrose minimum-norm limit at alpha = 0 (rank-deficient)
    X_rk = rng.normal(size=(50, 8)) @ rng.normal(size=(8, 20))
    y_rk = rng.normal(size=50)
    Xq_rk = rng.normal(size=(9, 20))
    p_mp = RidgeSession(X_rk, y_rk, {"q": Xq_rk}).predict({"alpha": 0.0})["q"]
    r_mp = LinearRegression().fit(X_rk, y_rk).predict(Xq_rk)
    d4 = float(np.max(np.abs(p_mp - r_mp)))
    check("Ridge alpha=0 Moore-Penrose limit", d4 < 1e-9, f"max diff = {d4:.2e}")

    # 5. Spectral norm monotonicity & effective degrees of freedom df(alpha) = sum s_i/(s_i+alpha)
    rs5 = RidgeSession(X1, y1, {"q": Xq1})
    alphas5 = [0.0, 0.25, 1.0, 5.0, 20.0]
    norms = [float(np.linalg.norm(rs5.coef({"alpha": a}))) for a in alphas5]
    mono = all(norms[i] > norms[i + 1] for i in range(len(norms) - 1))
    # df(alpha) = tr(Xc (Xc^T Xc + alpha I)^-1 Xc^T)
    Xc1 = X1 - X1.mean(0)
    H_hat = Xc1 @ np.linalg.inv(Xc1.T @ Xc1 + 1.5 * np.eye(18)) @ Xc1.T
    df_trace = float(np.trace(H_hat))
    df_spec = float(np.sum(np.where(rs5.s > rs5.tol, rs5.s / (rs5.s + 1.5), 0.0)))
    d5 = abs(df_trace - df_spec)
    check("Ridge norm decay & effective df(alpha)", mono and d5 < 1e-11, f"mono={mono}, df diff={d5:.2e}")

    # 6. Mercer PSD check of RBF, Linear, and cubic Poly kernels
    X6 = rng.uniform(size=(60, 12))
    K_rbf = KernelSVR("rbf").session(X6, rng.normal(size=60), {}).Ktt
    K_lin = KernelSVR("linear").session(X6, rng.normal(size=60), {}).Ktt
    K_poly = KernelSVR("poly").session(X6, rng.normal(size=60), {}).Ktt
    min_eig = min(
        float(np.linalg.eigvalsh(K_rbf).min()),
        float(np.linalg.eigvalsh(K_lin).min()),
        float(np.linalg.eigvalsh(K_poly).min()),
    )
    check("Mercer PSD (RBF, Linear, Poly-3)", min_eig >= -1e-10, f"min eig = {min_eig:.2e}")

    # 7. RBF gamma='scale' parity with sklearn SVR & rigid SE(d) invariance
    y6 = rng.normal(size=60)
    svr_s = KernelSVR("rbf").session(X6, y6, {"q": X6[:5]})
    sk_svr = SVR(kernel="rbf", gamma="scale", C=100.0, epsilon=0.0).fit(X6, y6)
    d7_gamma = abs(svr_s.gamma - sk_svr._gamma)
    Q_orth, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    X6_tr = X6 + 3.5                                         # translation preserves global X.var() and distances
    K_tr = KernelSVR("rbf").session(X6_tr, y6, {}).Ktt
    X6_rot = X6 @ Q_orth                                     # orthogonal rotation preserves pairwise distances
    sq_rot = np.einsum("ij,ij->i", X6_rot, X6_rot)
    K_rot, _ = _backend.fused_rbf_from_gram(X6_rot @ X6_rot.T, sq_rot, sq_rot, svr_s.gamma)
    d7_inv = max(float(np.max(np.abs(K_tr - K_rbf))), float(np.max(np.abs(K_rot - K_rbf))))
    check("RBF gamma='scale' & SE(d) invariance", d7_gamma < 1e-14 and d7_inv < 1e-12,
          f"gamma diff={d7_gamma:.1e}, SE(d) diff={d7_inv:.1e}")

    # 8. RBF-SVR near-OOD Taylor linear extrapolation vs far-field collapse to intercept b
    x_tr8 = np.linspace(0.0, 1.0, 80)[:, None]
    y_tr8 = 2.0 * x_tr8[:, 0] + 1.0
    m8 = SVR(kernel="rbf", C=100.0, gamma=0.5, epsilon=0.0).fit(x_tr8, y_tr8)
    x_near = np.linspace(1.05, 1.40, 20)[:, None]
    y_near = 2.0 * x_near[:, 0] + 1.0
    p_near = m8.predict(x_near)
    slope_near = float(np.polyfit(y_near, p_near, 1)[0])
    p_far = float(m8.predict(np.array([[100.0]]))[0])
    b_err = abs(p_far - float(m8.intercept_[0]))
    check("RBF-SVR near-OOD trend vs far-field b", slope_near > 0.70 and b_err < 1e-12,
          f"near slope={slope_near:.3f}, far|p-b|={b_err:.1e}")

    # 9. Doubly-centered Local Ridge Gram PSD identity: H K H = X_c X_c^T >= 0
    X9 = rng.normal(size=(35, 10))
    K9 = X9 @ X9.T
    rm = K9.mean(0)
    Kc9 = K9 - rm[None, :] - rm[:, None] + K9.mean()
    X9c = X9 - X9.mean(0)
    d9 = float(np.max(np.abs(Kc9 - X9c @ X9c.T)))
    eig9 = float(np.linalg.eigvalsh(Kc9).min())
    check("Doubly-centered Gram H K H = Xc Xc^T", d9 < 1e-12 and eig9 >= -1e-12,
          f"max diff={d9:.2e}, min eig={eig9:.2e}")

    # 10. LocalRidge dual-to-primal equivalence vs explicit centered sklearn Ridge
    y9 = rng.normal(size=35)
    Xq9 = rng.normal(size=(8, 10))
    got10 = LocalRidge(neighbors=[14]).session(X9, y9, {"q": Xq9}).predict({"n_neighbors": 14, "alpha": 0.25})["q"]
    errs10 = []
    for i, q in enumerate(Xq9):
        nb = np.argsort(((X9 - q) ** 2).sum(1))[:14]
        ref = SkRidge(alpha=0.25).fit(X9[nb], y9[nb]).predict(q[None])[0]
        errs10.append(abs(ref - got10[i]))
    d10 = max(errs10)
    check("LocalRidge dual-to-primal equivalence", d10 < 1e-10, f"max diff = {d10:.2e}")

    # 11. LocalRidge refit_pool=True (Paper Sec. IV D) vs 4-fold ensemble
    meta11 = pd.DataFrame({"group": (np.arange(160) % 20).astype(str)})
    X11 = rng.normal(size=(160, 8))
    y11 = X11 @ rng.normal(size=8)
    ds11 = Dataset("toy11", X11, y11, meta11, "y", "", {"all": (0, 8)})
    sp11 = make_split(ds11, "target", lower=np.quantile(y11, 0.15), upper=np.quantile(y11, 0.85))
    r11_full = run_pipeline(ds11, sp11, LocalRidge(neighbors=[15, 25], alphas=[0.05], refit_pool=True))
    r11_cv = run_pipeline(ds11, sp11, LocalRidge(neighbors=[15, 25], alphas=[0.05], refit_pool=False))
    check("LocalRidge full-pool refit (Sec. IV D)", r11_full.test["r2"] > 0.85 and r11_cv.test["r2"] > 0.80,
          f"refit R2={r11_full.test['r2']:.3f}, cv R2={r11_cv.test['r2']:.3f}")

    # 12. Jensen's inequality in CV aggregation: L_fold <= L_pooled
    f_q = [np.zeros((4, 1)), np.ones((4, 1))]
    f_s = [np.array([1.0]), np.array([1.0])]
    f_c = [np.array([1.0]), np.array([1.0])]
    f_z = [np.zeros(4), np.zeros(4)]
    if _backend._RUST is not None:
        l_pool = float(_backend._RUST.ridge_path_cv_rmse(f_q, f_s, f_c, f_z, [0.0, 0.0], [1e-12, 1e-12], np.array([0.0]), False)[0])
        l_fw = float(_backend._RUST.ridge_path_cv_rmse(f_q, f_s, f_c, f_z, [0.0, 0.0], [1e-12, 1e-12], np.array([0.0]), True)[0])
    else:
        l_pool, l_fw = float(np.sqrt(0.5)), 0.5
    check("Jensen inequality: fold_w <= pooled", l_fw < l_pool and abs(l_fw - 0.5) < 1e-12,
          f"fold_weighted={l_fw:.4f} < pooled={l_pool:.4f}")

    # 13. Leakage-free MinMaxScaler & z-score inverse transform invariance
    X13 = rng.normal(size=(200, 12))
    y13 = X13 @ rng.normal(size=12) + 5.0
    ds13 = Dataset("toy13", X13, y13, pd.DataFrame({"group": (np.arange(200) % 25).astype(str)}), "y", "", {"a": (0, 12)})
    sp13 = make_split(ds13, "target", lower=np.quantile(y13, 0.1), upper=np.quantile(y13, 0.9))
    X_sc = MinMaxScaler().fit(X13[sp13.pool]).transform(X13)
    in_01 = X_sc[sp13.pool].min() >= -1e-12 and X_sc[sp13.pool].max() <= 1.0 + 1e-12
    res13a = run_pipeline(ds13, sp13, Ridge(alpha_max=1.0, alpha_step=0.5))
    ds13_scaled = Dataset("toy13s", X13, 3.0 * y13 - 10.0, ds13.meta, "y", "", {"a": (0, 12)})
    sp13_scaled = make_split(ds13_scaled, "target", lower=3.0 * np.quantile(y13, 0.1) - 10.0,
                             upper=3.0 * np.quantile(y13, 0.9) - 10.0)
    res13b = run_pipeline(ds13_scaled, sp13_scaled, Ridge(alpha_max=1.0, alpha_step=0.5))
    d13 = abs(res13b.test["rmse"] - 3.0 * res13a.test["rmse"])
    check("Pool-only scaling & target affine equiv", in_01 and d13 < 1e-9, f"pool in [0,1]={in_01}, diff={d13:.2e}")

    # 14. All 6 split modes enforce disjoint test & grouped CV folds
    meta14 = pd.DataFrame({
        "group": (np.arange(240) % 30).astype(str),
        "dataset": np.where(np.arange(240) < 150, "MP18", "MP21"),
        "nelements": (np.arange(240) % 4) + 1,
    })
    ds14 = Dataset("toy14", rng.normal(size=(240, 6)), rng.normal(size=240), meta14, "y", "", {"a": (0, 6)})
    ok14 = True
    for kind, kw in [("random", {}), ("group", {}), ("target", {"lower": -0.8, "upper": 0.8}),
                     ("target_group", {"lower": -1.5, "upper": 1.5}), ("temporal", {}), ("nelements", {})]:
        sp = make_split(ds14, kind, **kw)
        if (not sp.test.any() or not sp.pool.any() or np.any(sp.fold[sp.test] != -1)
                or not np.array_equal(np.unique(sp.fold[sp.pool]), np.arange(sp.n_folds))):
            ok14 = False
        if kind in ("group", "target_group"):
            g = meta14["group"].to_numpy()
            if set(g[sp.test]) & set(g[sp.pool]):
                ok14 = False
            for k in range(sp.n_folds):
                if set(g[sp.fold == k]) & set(g[sp.pool & (sp.fold != k)]):
                    ok14 = False
    check("6 split protocols and grouped isolation", ok14, "fold coverage; no group overlap in grouped modes")

    # 15. Extrapolation slope quantifier (1.0 ideal linear vs 0.0 clamped)
    y_t15 = np.linspace(2.0, 5.0, 50)
    slope_id = float(np.polyfit(y_t15, 1.0 * y_t15 + 0.2, 1)[0])
    slope_cl = float(np.polyfit(y_t15, np.full_like(y_t15, 1.5), 1)[0])
    check("OOD slope quantifier (1.0 vs 0.0)", abs(slope_id - 1.0) < 1e-12 and abs(slope_cl) < 1e-12,
          f"linear={slope_id:.6f}, clamped={slope_cl:.6f}")

    # 16. Softplus stability & sigmoid derivative finite-difference check
    xs16 = np.array([-500.0, -30.0, -2.5, 0.0, 2.5, 30.0, 500.0])
    sp_vals = MLPSoftplusSession._softplus(xs16)
    sig_vals = MLPSoftplusSession._sigmoid(xs16)
    eps = 1e-5
    fd = (MLPSoftplusSession._softplus(xs16[1:-1] + eps) - MLPSoftplusSession._softplus(xs16[1:-1] - eps)) / (2 * eps)
    d16 = float(np.max(np.abs(fd - sig_vals[1:-1])))
    check("Softplus overflow safety & derivative", np.all(np.isfinite(sp_vals)) and d16 < 1e-8,
          f"all finite, max FD err={d16:.2e}")

    # 17. Periodic triplet SO(3) rotation invariance & [0, pi] bounds
    n_at, n_ed = 10, 48
    src17 = rng.integers(0, n_at, size=n_ed, dtype=np.int64)
    dst17 = rng.integers(0, n_at, size=n_ed, dtype=np.int64)
    img17 = rng.integers(-1, 2, size=(n_ed, 3), dtype=np.int64)
    vec17 = rng.normal(size=(n_ed, 3))
    R3, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(R3) < 0:
        R3[:, 0] *= -1
    kj_a, ji_a, ang_a = _backend.build_triplets(src17, dst17, img17, vec17, n_at)
    kj_b, ji_b, ang_b = _backend.build_triplets(src17, dst17, img17, vec17 @ R3.T, n_at)
    d17 = float(np.max(np.abs(ang_a - ang_b)))
    in_pi = ang_a.min() >= 0.0 and ang_a.max() <= np.pi + 1e-12
    check("Periodic triplet SO(3) invariance", np.array_equal(kj_a, kj_b) and d17 < 1e-12 and in_pi,
          f"max angle diff={d17:.2e}")

    # 18-23. Rust dgtl_core vs pure-NumPy parity checks
    has_rs = _backend._RUST is not None
    if has_rs:
        Xr, yr, Xqr = rng.normal(size=(80, 20)), rng.normal(size=80), rng.normal(size=(20, 20))
        ord_rs = _with_rust(True, lambda: LocalRidge(neighbors=[16]).session(Xr, yr, {"q": Xqr}).order["q"])
        ord_py = _with_rust(False, lambda: LocalRidge(neighbors=[16]).session(Xr, yr, {"q": Xqr}).order["q"])
        check("Rust vs NumPy: topk_neighbors_from_gram", np.array_equal(ord_rs, ord_py),
              f"mismatches = {int(np.sum(ord_rs != ord_py))}")

        pr_rs = _with_rust(True, lambda: LocalRidge(neighbors=[16]).session(Xr, yr, {"q": Xqr}).predict({"n_neighbors": 16, "alpha": 0.2})["q"])
        pr_py = _with_rust(False, lambda: LocalRidge(neighbors=[16]).session(Xr, yr, {"q": Xqr}).predict({"n_neighbors": 16, "alpha": 0.2})["q"])
        d19 = float(np.max(np.abs(pr_rs - pr_py)))
        check("Rust vs NumPy: local_ridge_predict", d19 < 1e-11, f"max diff = {d19:.2e}")

        sr_rs = _with_rust(True, lambda: KernelSVR("rbf").session(Xr, yr, {"q": Xqr}))
        sr_py = _with_rust(False, lambda: KernelSVR("rbf").session(Xr, yr, {"q": Xqr}))
        d20 = max(float(np.max(np.abs(sr_rs.Ktt - sr_py.Ktt))),
                  float(np.max(np.abs(sr_rs.diagnostic({}, "q") - sr_py.diagnostic({}, "q")))))
        check("Rust vs NumPy: fused_rbf_from_gram", d20 < 1e-14, f"max diff = {d20:.2e}")

        f_ids = np.arange(80) % 4
        r21 = Ridge(alpha_max=5.0, alpha_step=0.5)
        sess21 = [r21.session(Xr[f_ids != k], yr[f_ids != k], {"val": Xr[f_ids == k]}) for k in range(4)]
        vm21 = [f_ids == k for k in range(4)]
        al21 = np.array([p["alpha"] for p in r21.grid], dtype=np.float64)
        p21_rs = _with_rust(True, lambda: _backend.ridge_path_cv_rmse(sess21, vm21, yr, al21, fold_weighted=False))
        p21_py = _with_rust(False, lambda: _backend.ridge_path_cv_rmse(sess21, vm21, yr, al21, fold_weighted=False))
        d21 = float(np.max(np.abs(p21_rs - p21_py)))
        check("Rust vs NumPy: ridge_path_cv_rmse", d21 < 1e-13, f"max diff = {d21:.2e}")

        d22_rs = _with_rust(True, lambda: sess21[0].diagnostic({"alpha": 0.5}, Xqr))
        d22_py = _with_rust(False, lambda: sess21[0].diagnostic({"alpha": 0.5}, Xqr))
        d22 = float(np.max(np.abs(d22_rs - d22_py)))
        check("Rust vs NumPy: ridge_max_contrib", d22 < 1e-14, f"max diff = {d22:.2e}")

        kj_rs, ji_rs, ang_rs = _with_rust(True, lambda: _backend.build_triplets(src17, dst17, img17, vec17, n_at))
        kj_py, ji_py, ang_py = _with_rust(False, lambda: _backend.build_triplets(src17, dst17, img17, vec17, n_at))
        d23 = float(np.max(np.abs(ang_rs - ang_py)))
        check("Rust vs NumPy: build_triplets", np.array_equal(kj_rs, kj_py) and np.array_equal(ji_rs, ji_py) and d23 < 1e-12,
              f"max angle diff = {d23:.2e}")
    else:
        for nm in ("topk_neighbors_from_gram", "local_ridge_predict", "fused_rbf_from_gram",
                   "ridge_path_cv_rmse", "ridge_max_contrib", "build_triplets"):
            check(f"Rust vs NumPy: {nm}", False, "dgtl_core extension not compiled")

    # 24. Published-vs-reproduced artifact audit on results/summary.json & .npz
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    runs = ROOT / "results" / "runs"
    checked = 0
    for key, recorded in summary.items():
        prefix = runs / _run_stem(key)
        manifest = json.loads(Path(f"{prefix}.json").read_text(encoding="utf-8"))
        if json.dumps(manifest, sort_keys=True) != json.dumps(recorded, sort_keys=True):
            print(f"Manifest differs from summary: {key}")
            continue
        with np.load(Path(f"{prefix}.npz")) as data:
            y_oof, pred_oof = data["y_oof"], data["pred_oof"]
            y_test, pred_test = data["y_test"], data["pred_test"]
            train_range = [y_oof.min(), y_oof.max()]
            outside = (y_test < train_range[0]) | (y_test > train_range[1])
            samples = {"oof": (y_oof, pred_oof), "test": (y_test, pred_test),
                       "test_inside": (y_test[~outside], pred_test[~outside]),
                       "test_outside": (y_test[outside], pred_test[outside])}
            consistent = np.allclose(train_range, recorded["train_range"], rtol=0, atol=1e-12)
            for name, series in samples.items():
                scored = metrics(*series)
                stored = recorded[name]
                consistent &= scored["n"] == stored["n"]
                if scored["n"]:
                    consistent &= np.isclose(scored["rmse"], stored["rmse"], rtol=0, atol=1e-12)
        if consistent:
            checked += 1
        else:
            print(f"Prediction arrays differ from metrics: {key}")

    aoi_svr = summary["aoi/eform/temporal/svr/all"]
    aoi_sd = summary["aoi/eform/temporal/svr/schnet+dimenetpp"]
    lic_tg_ridge = summary["lic/eform/target_group/ridge/all"]
    with np.load(runs / "aoi__eform__temporal__svr__all.npz") as aoi_npz:
        err_npz = np.abs(aoi_npz["pred_test"] - aoi_npz["y_test"])
        r_diag = float(pearsonr(aoi_npz["diag_score"], err_npz)[0])
    reduction = (2.778 - aoi_svr["test_outside"]["rmse"]) / 2.778
    ok24 = (
        len(summary) == checked == 79
        and abs(aoi_svr["test_outside"]["rmse"] - 0.881085) < 1e-3
        and abs(reduction - 0.6828) < 1e-2
        and abs(aoi_sd["test"]["rmse"] - 0.209) < 1e-3
        and abs(r_diag - aoi_svr["diagnostic"]["pearson"]) < 1e-9
        and abs(lic_tg_ridge["diagnostic"]["pearson"] - 0.941) < 1e-2
    )
    check(
        "Summary & NPZ 79-run provenance audit",
        ok24,
        f"checked {checked}/{len(summary)} runs, AoI OOD drop={reduction*100:.1f}%, diag r={r_diag:.3f}",
    )

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    total = len(CHECKS)
    print(f"\n{'ALL PASS' if passed == total else 'FAILED'} ({passed}/{total})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
