#!/usr/bin/env python3
"""Render the archive, its published reference values, and synthetic timings."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))  # Preserve direct invocation from a checkout.

from dgtl.experiments import PAPER, PAPER_BASELINES, _run_stem

RUNS = ROOT / "results" / "runs"
SUMMARY_PATH = ROOT / "results" / "summary.json"
BENCH_PATH = ROOT / "benchmarks" / "results.json"
AOI = "aoi/eform/temporal/svr"
AOI_BASELINE = PAPER_BASELINES["aoi/eform/temporal"]["End-to-end CGCNN"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fcfdff",
        "savefig.dpi": 300,
    }
)


def _esc(s: str) -> str:
    return html.escape(s, quote=False)


def _load_npz(key: str):
    with np.load(RUNS / f"{_run_stem(key)}.npz", allow_pickle=False) as run:
        return dict(run)


def generate_logo_svg(assets: Path) -> None:
    # Extrapolation trajectory crossing training boundary band
    pts_ext = []
    for i in range(60):
        t = i / 59.0
        x = 535.0 + t * 305.0
        y = 650.0 - 340.0 * t - 22.0 * math.sin(1.4 * math.pi * t)
        pts_ext.append(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}")
    ext_path = " ".join(pts_ext)

    # Collapsed end-to-end flattening baseline after leaving band
    pts_e2e = []
    for i in range(60):
        t = i / 59.0
        x = 535.0 + t * 305.0
        y = 650.0 - 190.0 * math.tanh(2.1 * t)
        pts_e2e.append(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}")
    e2e_path = " ".join(pts_e2e)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" role="img" aria-label="decoupled-gtl logo">
  <title>dgtl — Decoupled GNN Transfer Learning</title>
  <defs>
    <linearGradient id="bg-tile" x1="0" y1="0" x2="0.25" y2="1">
      <stop offset="0%" stop-color="#172c50"/>
      <stop offset="55%" stop-color="#0f1d36"/>
      <stop offset="100%" stop-color="#08101e"/>
    </linearGradient>
    <radialGradient id="glow-c" cx="0.72" cy="0.26" r="0.62">
      <stop offset="0%" stop-color="#5cc8ff" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="#5cc8ff" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glow-m" cx="0.25" cy="0.78" r="0.60">
      <stop offset="0%" stop-color="#58e6c1" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#58e6c1" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="ext-grad" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#58e6c1"/>
      <stop offset="55%" stop-color="#67b7ff"/>
      <stop offset="100%" stop-color="#b49bff"/>
    </linearGradient>
    <linearGradient id="prism-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#58e6c1" stop-opacity="0.9"/>
      <stop offset="50%" stop-color="#67b7ff" stop-opacity="0.7"/>
      <stop offset="100%" stop-color="#b49bff" stop-opacity="0.9"/>
    </linearGradient>
  </defs>

  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#bg-tile)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#glow-c)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#glow-m)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="none" stroke="#67b7ff" stroke-opacity="0.24" stroke-width="6"/>

  <!-- Periodic crystal lattice unit box & graph (Stage 1: Frozen GNNs) -->
  <rect x="166" y="294" width="234" height="330" rx="18" fill="#13233d" fill-opacity="0.65" stroke="#67b7ff" stroke-opacity="0.28" stroke-width="4" stroke-dasharray="12 10"/>
  <g stroke="#67b7ff" stroke-opacity="0.55" stroke-width="9" stroke-linecap="round">
    <line x1="224" y1="362" x2="342" y2="394"/>
    <line x1="224" y1="362" x2="210" y2="508"/>
    <line x1="342" y1="394" x2="292" y2="494"/>
    <line x1="210" y1="508" x2="292" y2="494"/>
    <line x1="292" y1="494" x2="352" y2="564"/>
    <line x1="210" y1="508" x2="352" y2="564"/>
    <line x1="342" y1="394" x2="462" y2="416"/>
    <line x1="292" y1="494" x2="462" y2="468"/>
    <line x1="352" y1="564" x2="462" y2="520"/>
  </g>
  <circle cx="224" cy="362" r="24" fill="#0d1b31" stroke="#58e6c1" stroke-width="10"/>
  <circle cx="342" cy="394" r="22" fill="#0d1b31" stroke="#67b7ff" stroke-width="10"/>
  <circle cx="210" cy="508" r="20" fill="#0d1b31" stroke="#b49bff" stroke-width="10"/>
  <circle cx="292" cy="494" r="25" fill="#0d1b31" stroke="#58e6c1" stroke-width="10"/>
  <circle cx="352" cy="564" r="20" fill="#0d1b31" stroke="#67b7ff" stroke-width="10"/>

  <!-- Decoupling Barrier / Frozen Feature Projection -->
  <rect x="458" y="258" width="22" height="414" rx="11" fill="url(#prism-grad)"/>

  <!-- Stage 2: Training Band & Smooth OOD Extrapolation -->
  <rect x="530" y="458" width="320" height="206" rx="14" fill="#94a3b8" fill-opacity="0.14"/>
  <line x1="528" y1="458" x2="854" y2="458" stroke="#dbeafe" stroke-opacity="0.45" stroke-width="5" stroke-dasharray="14 10"/>
  <path d="{e2e_path}" fill="none" stroke="#ff7675" stroke-opacity="0.72" stroke-width="11" stroke-dasharray="16 14" stroke-linecap="round"/>
  <path d="{ext_path}" fill="none" stroke="#67b7ff" stroke-opacity="0.28" stroke-width="38" stroke-linecap="round"/>
  <path d="{ext_path}" fill="none" stroke="url(#ext-grad)" stroke-width="18" stroke-linecap="round"/>
  <circle cx="840" cy="310" r="20" fill="#0d1b31" stroke="#b49bff" stroke-width="10"/>

  <!-- Wordmark -->
  <text x="512" y="838" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="74" font-weight="700" fill="#dbeafe" fill-opacity="0.88">DGTL</text>
</svg>
"""
    (assets / "logo.svg").write_text(svg, encoding="utf-8")


def _build_hero_svg(summary: dict, bench: dict, lang: str) -> str:
    is_zh = lang == "zh"
    svr = summary[f"{AOI}/all"]
    two = summary[f"{AOI}/schnet+dimenetpp"]
    matminer = summary[f"{AOI}/matminer"]
    z_svr = _load_npz(f"{AOI}/all")
    z_sd = _load_npz(f"{AOI}/schnet+dimenetpp")
    z_mat = _load_npz(f"{AOI}/matminer")
    aoi_rmse = svr["test_outside"]["rmse"]
    paper_rmse = AOI_BASELINE["rmse_outside"]
    aoi_change = 100 * (aoi_rmse / paper_rmse - 1)
    aoi_values = f"{aoi_rmse:.3f} vs {paper_rmse:.3f}"
    two_values = f"{two['test']['rmse']:.3f} / {two['test_outside']['rmse']:.3f}"
    aoi_r = svr["diagnostic"]["pearson"]
    lic_r = summary["lic/eform/target_group/ridge/all"]["diagnostic"]["pearson"]

    # Plot coordinate system inside left card: x=[94..672], y=[192..446]
    px0, px1 = 94.0, 672.0
    py0, py1 = 446.0, 192.0  # y_min=-1.3, y_max=4.6
    vmin, vmax = -1.3, 4.6

    def mx(val: float) -> float:
        return px0 + (val - vmin) / (vmax - vmin) * (px1 - px0)

    def my(val: float) -> float:
        return py0 - (val - vmin) / (vmax - vmin) * (py0 - py1)

    train_lo, train_hi = svr["train_range"]
    bx0, bx1 = mx(train_lo), mx(train_hi)
    by_top = my(train_hi)

    # Binned median trend lines for 3GNN+SVR, SchNet+DimeNet++, Matminer+SVR
    bins = np.linspace(vmin, vmax, 13)

    def trend_path(y_true: np.ndarray, y_pred: np.ndarray) -> str:
        pts = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (y_true >= lo) & (y_true < hi)
            if mask.sum() >= 3:
                cx = float(np.median(y_true[mask]))
                cy = float(np.median(y_pred[mask]))
                pts.append((mx(cx), my(cy)))
        return " ".join(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))

    path_svr = trend_path(z_svr["y_test"], z_svr["pred_test"])
    path_sd = trend_path(z_sd["y_test"], z_sd["pred_test"])
    path_mat = trend_path(z_mat["y_test"], z_mat["pred_test"])

    # Stratified sample of test scatter dots (exact points from .npz)
    order_svr = np.argsort(z_svr["y_test"], kind="stable")
    out_svr = (z_svr["y_test"][order_svr] < train_lo) | (z_svr["y_test"][order_svr] > train_hi)
    pick_in = order_svr[~out_svr][::55]
    pick_out = order_svr[out_svr][::6]
    picks = np.concatenate([pick_in, pick_out])
    dots_svg = []
    for idx in picks:
        cx, cy = mx(float(z_svr["y_test"][idx])), my(float(z_svr["pred_test"][idx]))
        dots_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="#67b7ff" fill-opacity="0.58"/>')

    order_mat = np.argsort(z_mat["y_test"], kind="stable")
    out_mat = (z_mat["y_test"][order_mat] < train_lo) | (z_mat["y_test"][order_mat] > train_hi)
    pick_mat_out = order_mat[out_mat][::14]
    for idx in pick_mat_out:
        cx, cy = mx(float(z_mat["y_test"][idx])), my(float(z_mat["pred_test"][idx]))
        dots_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="#ff7675" fill-opacity="0.48"/>')

    # Grid lines for ticks -1, 0, 1, 2, 3, 4
    grid_svg = []
    for t in (-1, 0, 1, 2, 3, 4):
        gx, gy = mx(float(t)), my(float(t))
        grid_svg.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="#20324b" stroke-width="1"/>')
        grid_svg.append(f'<text x="{px0-8:.1f}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#7c93ad">{t}</text>')
        grid_svg.append(f'<text x="{gx:.1f}" y="{py0+15:.1f}" text-anchor="middle" font-size="10.5" fill="#7c93ad">{t}</text>')

    # Bottom strip inside left card: LIC 4-scenario RMSE comparison
    lic_keys = [
        ("random", "Random" if not is_zh else "随机内插"),
        ("group", "Unseen Host" if not is_zh else "结构外推"),
        ("target", "Out-of-Range" if not is_zh else "性质外推"),
        ("target_group", "Coupled" if not is_zh else "耦合外推"),
    ]
    lic_svg = []
    for i, (sk, lbl) in enumerate(lic_keys):
        svr_v = summary[f"lic/eform/{sk}/svr/all"]["test"]["rmse"]
        e2e_v = PAPER_BASELINES[f"lic/eform/{sk}"]["End-to-end CGCNN"]["rmse"]
        bx = 58.0 + i * 158.0
        lic_svg.append(f'<rect x="{bx:.1f}" y="520" width="146" height="86" rx="10" fill="#0d1726" stroke="#22344c"/>')
        lic_svg.append(f'<text x="{bx+10:.1f}" y="539" font-size="11" font-weight="600" fill="#cbd5e1">{_esc(lbl)}</text>')
        w_svr = (svr_v / 0.40) * 86.0
        w_e2e = (e2e_v / 0.40) * 86.0
        lic_svg.append(f'<rect x="{bx+10:.1f}" y="551" width="{w_svr:.1f}" height="10" rx="4" fill="#58e6c1"/>')
        lic_svg.append(f'<text x="{bx+10+w_svr+6:.1f}" y="560" font-size="10.5" font-family="ui-monospace, Menlo, monospace" font-weight="700" fill="#58e6c1">{svr_v:.3f}</text>')
        lic_svg.append(f'<rect x="{bx+10:.1f}" y="571" width="{w_e2e:.1f}" height="10" rx="4" fill="#ff7675" fill-opacity="0.82"/>')
        lic_svg.append(f'<text x="{bx+10+w_e2e+6:.1f}" y="580" font-size="10.5" font-family="ui-monospace, Menlo, monospace" fill="#fda4af">{e2e_v:.3f}</text>')
        lic_svg.append(f'<text x="{bx+10:.1f}" y="598" font-size="9.2" fill="#7c93ad">{"dgtl SVR vs CGCNN" if not is_zh else "dgtl SVR vs 端到端"}</text>')

    # Right top card: Rust speedups from benchmarks/results.json
    k_by_name = {k["name"]: k for k in bench["kernels"] + bench["end_to_end"]}
    bar_items = [
        ("local_ridge_predict" if not is_zh else "LocalRidge 逐查询求解", k_by_name["local_ridge_predict (1800q, n=120)"]["speedup"], "#58e6c1"),
        ("e2e LocalRidge CV" if not is_zh else "端到端 LocalRidge 调参", k_by_name["e2e LocalRidge CV (n=1200,d=512)"]["speedup"], "#67b7ff"),
        ("topk_neighbors" if not is_zh else "Top-K 最近邻检索", k_by_name["topk_neighbors_from_gram (5400x1800)"]["speedup"], "#82ccdd"),
        ("ridge_max_contrib" if not is_zh else "Ridge 特征贡献诊断", k_by_name["ridge_max_contrib (5539x2304)"]["speedup"], "#a29bfe"),
        ("ridge_path_cv (201α)" if not is_zh else "Ridge 201-α 正则路径", k_by_name["ridge_path_cv_rmse (201 alphas)"]["speedup"], "#78e08f"),
        ("fused_rbf_from_gram" if not is_zh else "融合 RBF 核与相似度", k_by_name["fused_rbf_from_gram (1800x5400)"]["speedup"], "#f6b93b"),
    ]
    max_log = math.log10(1500.0)
    bars_svg = []
    for i, (lbl, sp, col) in enumerate(bar_items):
        yy = 114.0 + i * 39.0
        bw = max(24.0, (math.log10(max(sp, 1.1)) / max_log) * 246.0)
        sp_txt = f"{sp:.1f}×" if sp < 100 else f"{sp:,.0f}×"
        bars_svg.append(f'<text x="758" y="{yy:.1f}" font-size="11" fill="#cbd5e1">{_esc(lbl)}</text>')
        bars_svg.append(f'<rect x="758" y="{yy+6:.1f}" width="246" height="11" rx="5.5" fill="#1b2b42"/>')
        bars_svg.append(f'<rect x="758" y="{yy+6:.1f}" width="{bw:.1f}" height="11" rx="5.5" fill="{col}"/>')
        bars_svg.append(f'<text x="1102" y="{yy+16:.1f}" text-anchor="end" font-size="11.5" font-weight="700" font-family="ui-monospace, Menlo, monospace" fill="{col}">{_esc(sp_txt)}</text>')

    # Right bottom card: 2x2 KPI tiles
    bench_max_diff = max(x["max_diff"] for x in k_by_name.values())
    kpis = (
        [
            ("AoI Outside-Range RMSE", f"{aoi_change:.1f}%", f"{aoi_values} eV/atom"),
            ("SchNet+DimeNet++", two_values, "AoI all / outside (eV/atom)"),
            ("Absolute Error Correlation", f"r = {aoi_r:.2f} / {lic_r:.2f}", "SVR (AoI) & Ridge (LIC)"),
            ("Benchmark Parity", f"{bench_max_diff:.2e}", "Largest Rust–NumPy difference"),
        ]
        if not is_zh
        else [
            ("AoI 范围外 RMSE", f"{aoi_change:.1f}%", f"{aoi_values} eV/atom"),
            ("SchNet+DimeNet++", two_values, "AoI 全部 / 范围外 (eV/atom)"),
            ("诊断与绝对误差相关", f"r = {aoi_r:.2f} / {lic_r:.2f}", "SVR (AoI) 与 Ridge (LIC)"),
            ("性能测试数值对照", f"{bench_max_diff:.2e}", "Rust 与 NumPy 最大绝对差"),
        ]
    )
    kpi_svg = []
    for idx, (kl, kv, ks) in enumerate(kpis):
        ci, ri = idx % 2, idx // 2
        kx = 758.0 + ci * 181.0
        ky = 434.0 + ri * 88.0
        kpi_svg.append(f'<rect x="{kx:.1f}" y="{ky:.1f}" width="171" height="78" rx="10" fill="#0d1726" stroke="#243750"/>')
        kpi_svg.append(f'<text x="{kx+11:.1f}" y="{ky+21:.1f}" font-size="10.8" fill="#9fb2c8">{_esc(kl)}</text>')
        kpi_svg.append(f'<text x="{kx+11:.1f}" y="{ky+46:.1f}" font-size="16" font-weight="700" font-family="ui-monospace, Menlo, monospace" fill="#58e6c1">{_esc(kv)}</text>')
        kpi_svg.append(f'<text x="{kx+11:.1f}" y="{ky+65:.1f}" font-size="9.5" fill="#7c93ad">{_esc(ks)}</text>')

    t_badge = _esc(f"{aoi_change:.1f}% outside RMSE · {aoi_values}" if not is_zh else f"范围外 RMSE {aoi_change:.1f}% · {aoi_values}")
    t_ltitle = _esc("AoI Temporal Extrapolation (MP18 -> MP21)" if not is_zh else "AoI 合金时间外推预测 (MP18 → MP21)")
    t_lsub = _esc(f"Archived MP21 predictions · {svr['n_test']:,} rows, {svr['test_outside']['n']:,} outside range" if not is_zh else f"MP21 归档预测 · 共 {svr['n_test']:,} 条，范围外 {svr['test_outside']['n']:,} 条")
    t_xaxis = _esc("DFT Formation Energy (eV/atom)" if not is_zh else "DFT 形成能真值 (eV/atom)")
    t_yaxis = _esc("Predicted (eV/atom)" if not is_zh else "预测值 (eV/atom)")
    t_band = _esc("MP18 Train Range" if not is_zh else "MP18 训练范围")
    t_strip = _esc("LIC 4-Scenario Test RMSE (eV/atom): dgtl 3GNN+SVR vs Paper End-to-end CGCNN" if not is_zh else "LIC 四场景测试集 RMSE (eV/atom): dgtl 三模型+SVR 对比论文端到端 CGCNN")
    t_r1 = _esc("Rust (dgtl_core) Speedup vs NumPy" if not is_zh else "Rust (dgtl_core) 实测加速比")
    t_r1sub = _esc("Log scale · archived Windows timings · synthetic data" if not is_zh else "对数坐标 · Windows 归档 · 合成数据")
    t_r2 = _esc("Archived Results" if not is_zh else "归档结果")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" role="img" aria-label="dgtl benchmark and physics showcase">
  <title>Archived decoupled-gtl evaluation</title>
  <desc>{_esc('Dots are sampled test predictions and curves show binned medians. The LIC paper CGCNN values are published references. Rust timings are synthetic.' if not is_zh else '散点抽样自测试预测，曲线为分箱中位数。LIC 的 CGCNN 值来自论文。Rust 用时来自合成数据。')}</desc>
  <defs>
    <linearGradient id="hbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#14233c"/>
      <stop offset="55%" stop-color="#0b1322"/>
      <stop offset="100%" stop-color="#070c16"/>
    </linearGradient>
    <radialGradient id="hg1" cx="0.22" cy="0.16" r="0.55">
      <stop offset="0%" stop-color="#67b7ff" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#67b7ff" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="hg2" cx="0.86" cy="0.84" r="0.55">
      <stop offset="0%" stop-color="#58e6c1" stop-opacity="0.15"/>
      <stop offset="100%" stop-color="#58e6c1" stop-opacity="0"/>
    </radialGradient>
    <filter id="hshadow" x="-0.08" y="-0.08" width="1.16" height="1.2">
      <feDropShadow dx="0" dy="12" stdDeviation="14" flood-color="#02050b" flood-opacity="0.55"/>
    </filter>
    <clipPath id="plot-clip"><rect x="{px0}" y="{py1}" width="{px1-px0}" height="{py0-py1}"/></clipPath>
  </defs>

  <g font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', system-ui, sans-serif">
    <rect width="1160" height="660" rx="24" fill="url(#hbg)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hg1)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hg2)"/>

    <!-- LEFT CARD -->
    <g filter="url(#hshadow)"><rect x="32" y="34" width="676" height="592" rx="16" fill="#111d30" stroke="#253853"/></g>
    <rect x="32" y="34" width="676" height="44" rx="16" fill="#0d1727"/>
    <rect x="32" y="62" width="676" height="16" fill="#0d1727"/>
    <line x1="32" y1="78" x2="708" y2="78" stroke="#23364f"/>
    <circle cx="56" cy="56" r="5.5" fill="#e17055"/>
    <circle cx="74" cy="56" r="5.5" fill="#fdcb6e"/>
    <circle cx="92" cy="56" r="5.5" fill="#55efc4"/>
    <text x="112" y="60" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="#9eb2c9">dgtl · PRX Intelligence 1, 023019 (2026)</text>
    <rect x="462" y="44" width="228" height="24" rx="12" fill="#58e6c1" fill-opacity="0.12" stroke="#58e6c1" stroke-opacity="0.5"/>
    <text x="576" y="60" text-anchor="middle" font-size="10.5" font-weight="600" fill="#58e6c1">{t_badge}</text>

    <text x="56" y="108" font-size="17" font-weight="700" fill="#f1f5f9">{t_ltitle}</text>
    <text x="56" y="128" font-size="11.8" fill="#94a3b8">{t_lsub}</text>

    <!-- Legend -->
    <g font-size="11" fill="#dbeafe">
      <line x1="56" y1="152" x2="76" y2="152" stroke="#58e6c1" stroke-width="3.2"/>
      <text x="82" y="156">SchNet+DimeNet++ ({two['test_outside']['rmse']:.3f})</text>
      <line x1="232" y1="152" x2="252" y2="152" stroke="#67b7ff" stroke-width="3"/>
      <text x="258" y="156">3GNN+SVR ({aoi_rmse:.3f})</text>
      <line x1="378" y1="152" x2="398" y2="152" stroke="#ff7675" stroke-width="2.8" stroke-dasharray="6 4"/>
      <text x="404" y="156">Matminer+SVR ({matminer['test_outside']['rmse']:.3f})</text>
      <line x1="548" y1="152" x2="568" y2="152" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 4"/>
      <text x="574" y="156">Ideal y = x</text>
    </g>

    <!-- Parity Plot Frame -->
    <rect x="{px0}" y="{py1}" width="{px1-px0}" height="{py0-py1}" rx="6" fill="#0d1726" stroke="#22354f"/>
    <rect x="{bx0:.1f}" y="{py1}" width="{bx1-bx0:.1f}" height="{py0-py1}" fill="#94a3b8" fill-opacity="0.11"/>
    <line x1="{bx1:.1f}" y1="{py1}" x2="{bx1:.1f}" y2="{py0}" stroke="#94a3b8" stroke-opacity="0.45" stroke-dasharray="5 4"/>
    <line x1="{px0}" y1="{by_top:.1f}" x2="{px1}" y2="{by_top:.1f}" stroke="#94a3b8" stroke-opacity="0.25" stroke-dasharray="4 5"/>
    <text x="{(bx0+bx1)/2:.1f}" y="{py1+16:.1f}" text-anchor="middle" font-size="10" fill="#94a3b8">{t_band}</text>
    {''.join(grid_svg)}
    <g clip-path="url(#plot-clip)">
      <line x1="{mx(-1.3):.1f}" y1="{my(-1.3):.1f}" x2="{mx(4.6):.1f}" y2="{my(4.6):.1f}" stroke="#94a3b8" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="5 4"/>
      {''.join(dots_svg)}
      <path d="{path_mat}" fill="none" stroke="#ff7675" stroke-width="2.6" stroke-dasharray="6 4" stroke-linecap="round"/>
      <path d="{path_svr}" fill="none" stroke="#67b7ff" stroke-width="3.0" stroke-linecap="round"/>
      <path d="{path_sd}" fill="none" stroke="#58e6c1" stroke-width="3.2" stroke-linecap="round"/>
    </g>
    <text x="{(px0+px1)/2:.1f}" y="476" text-anchor="middle" font-size="11" fill="#9fb2c8">{t_xaxis}</text>
    <text x="52" y="{(py0+py1)/2:.1f}" text-anchor="middle" transform="rotate(-90 52 {(py0+py1)/2:.1f})" font-size="11" fill="#9fb2c8">{t_yaxis}</text>

    <!-- Bottom Strip inside Left Card -->
    <line x1="54" y1="490" x2="686" y2="490" stroke="#22354f"/>
    <text x="58" y="510" font-size="11.5" font-weight="600" fill="#cbd5e1">{t_strip}</text>
    {''.join(lic_svg)}

    <!-- RIGHT TOP CARD -->
    <g filter="url(#hshadow)"><rect x="732" y="34" width="396" height="330" rx="16" fill="#111d30" stroke="#253853"/></g>
    <text x="758" y="68" font-size="16" font-weight="700" fill="#f1f5f9">{t_r1}</text>
    <text x="758" y="88" font-size="11" fill="#94a3b8">{t_r1sub}</text>
    {''.join(bars_svg)}

    <!-- RIGHT BOTTOM CARD -->
    <g filter="url(#hshadow)"><rect x="732" y="384" width="396" height="242" rx="16" fill="#111d30" stroke="#253853"/></g>
    <text x="758" y="418" font-size="16" font-weight="700" fill="#f1f5f9">{t_r2}</text>
    {''.join(kpi_svg)}
  </g>
</svg>
"""


def _build_arch_svg(lang: str, assets: Path) -> None:
    is_zh = lang == "zh"
    c1 = "1. 基准数据与可选提取" if is_zh else "1. Data & Optional Extraction"
    c2 = "2. 基准的已发布特征" if is_zh else "2. Released Benchmark Features"
    c3 = "3. 划分与预处理" if is_zh else "3. Partitions & Preprocessing"
    c4 = "4. 简单回归与可靠性诊断" if is_zh else "4. Regressors & Diagnostics"
    sub = "解耦迁移学习与 Rust (dgtl_core) 加速管线" if is_zh else "Decoupled Transfer Learning & Rust (dgtl_core) Acceleration Pipeline"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 400" role="img" aria-label="dgtl pipeline architecture">
  <title>dgtl Pipeline Architecture</title>
  <defs>
    <linearGradient id="abg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#111e34"/>
      <stop offset="100%" stop-color="#09111f"/>
    </linearGradient>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#58e6c1"/>
    </marker>
    <marker id="arrb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#67b7ff"/>
    </marker>
  </defs>
  <g font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif">
    <rect width="1120" height="400" rx="18" fill="url(#abg)" stroke="#243750"/>
    <text x="32" y="36" font-size="16" font-weight="700" fill="#f1f5f9">{_esc(sub)}</text>

    <!-- Column headers -->
    <text x="32" y="66" font-size="11.5" font-weight="700" fill="#7c93ad">{_esc(c1)}</text>
    <text x="292" y="66" font-size="11.5" font-weight="700" fill="#7c93ad">{_esc(c2)}</text>
    <text x="572" y="66" font-size="11.5" font-weight="700" fill="#7c93ad">{_esc(c3)}</text>
    <text x="842" y="66" font-size="11.5" font-weight="700" fill="#7c93ad">{_esc(c4)}</text>

    <!-- Col 1 -->
    <rect x="32" y="84" width="220" height="92" rx="10" fill="#132238" stroke="#f6b93b" stroke-opacity="0.65"/>
    <text x="46" y="108" font-size="13" font-weight="700" fill="#f6b93b">LIC (9,024) · AoI (7,800)</text>
    <text x="46" y="130" font-size="11" fill="#cbd5e1">{"带行标识的 CSV 与 .npy" if is_zh else "CSV labels + row-aligned .npy"}</text>
    <text x="46" y="150" font-size="10.5" fill="#94a3b8">{"273 维 Matminer 基线" if is_zh else "273 Matminer baseline"}</text>

    <rect x="32" y="200" width="220" height="106" rx="10" fill="#132238" stroke="#58e6c1" stroke-opacity="0.7"/>
    <text x="46" y="224" font-size="13" font-weight="700" fill="#58e6c1">{"可选 · dgtl.extract" if is_zh else "Optional · dgtl.extract"}</text>
    <text x="46" y="246" font-size="11" fill="#cbd5e1">{"晶体图 + 权重 → 新特征" if is_zh else "Crystal graph + weights → features"}</text>
    <rect x="46" y="262" width="192" height="28" rx="6" fill="#0c1829" stroke="#58e6c1" stroke-opacity="0.45"/>
    <text x="142" y="280" text-anchor="middle" font-size="10.5" font-weight="600" fill="#58e6c1">{"可选 Rust build_triplets" if is_zh else "Optional Rust build_triplets"}</text>

    <!-- Col 2 -->
    <rect x="292" y="84" width="236" height="222" rx="10" fill="#132238" stroke="#67b7ff" stroke-opacity="0.65"/>
    <text x="308" y="108" font-size="13" font-weight="700" fill="#67b7ff">{"OC20 S2EF 已发布嵌入" if is_zh else "Released OC20 S2EF Embeddings"}</text>
    <rect x="308" y="122" width="204" height="36" rx="7" fill="#0d1727" stroke="#284060"/>
    <text x="320" y="144" font-size="11.5" fill="#e2e8f0">CGCNN (3 conv) → 512-D</text>
    <rect x="308" y="166" width="204" height="36" rx="7" fill="#0d1727" stroke="#284060"/>
    <text x="320" y="188" font-size="11.5" fill="#e2e8f0">SchNet (5 int) → 1,024-D</text>
    <rect x="308" y="210" width="204" height="36" rx="7" fill="#0d1727" stroke="#284060"/>
    <text x="320" y="232" font-size="11.5" fill="#e2e8f0">DimeNet++ (4×192) → 768-D</text>
    <text x="410" y="274" text-anchor="middle" font-size="11.5" font-weight="700" fill="#58e6c1">Concat → 2,304-D (Frozen)</text>
    <text x="410" y="292" text-anchor="middle" font-size="10" fill="#94a3b8">{"与目标分布彻底解耦" if is_zh else "Decoupled from target labels"}</text>

    <!-- Col 3 -->
    <rect x="572" y="84" width="228" height="222" rx="10" fill="#132238" stroke="#a29bfe" stroke-opacity="0.65"/>
    <text x="588" y="108" font-size="13" font-weight="700" fill="#a29bfe">{"6 种测试集划分协议" if is_zh else "6 Partition Protocols"}</text>
    <text x="588" y="132" font-size="11" fill="#cbd5e1">random · group · target</text>
    <text x="588" y="150" font-size="11" fill="#cbd5e1">target_group · temporal · nelem</text>
    <line x1="588" y1="164" x2="784" y2="164" stroke="#243750"/>
    <text x="588" y="186" font-size="11.5" font-weight="600" fill="#e2e8f0">{"逐折训练行拟合变换（默认）" if is_zh else "Fit transforms per fold (default)"}</text>
    <text x="588" y="206" font-size="10.5" fill="#94a3b8">{"全池预处理用于历史协议" if is_zh else "Pool preprocessing for archive"}</text>
    <text x="588" y="226" font-size="10.5" fill="#94a3b8">{"分组场景强制分组交叉验证" if is_zh else "Grouped 4-fold CV when grouped"}</text>
    <text x="588" y="246" font-size="10.5" fill="#94a3b8">cv_agg: pooled | fold_weighted</text>
    <text x="588" y="268" font-size="10.5" fill="#58e6c1">{"四折集成 / 全池重拟合" if is_zh else "4-Fold Ensemble / Pool Refit"}</text>

    <!-- Col 4 -->
    <rect x="842" y="84" width="246" height="284" rx="10" fill="#132238" stroke="#58e6c1" stroke-opacity="0.75"/>
    <text x="858" y="108" font-size="13" font-weight="700" fill="#58e6c1">{"第二阶段回归与 Rust 内核" if is_zh else "Stage 2 + Rust (dgtl_core)"}</text>
    <rect x="858" y="122" width="214" height="44" rx="7" fill="#0d1727" stroke="#58e6c1" stroke-opacity="0.45"/>
    <text x="868" y="140" font-size="11" font-weight="600" fill="#e2e8f0">RBF / Linear / Poly SVR</text>
    <text x="868" y="156" font-size="10" fill="#58e6c1">Rust fused_rbf + K_max</text>
    <rect x="858" y="174" width="214" height="44" rx="7" fill="#0d1727" stroke="#58e6c1" stroke-opacity="0.45"/>
    <text x="868" y="192" font-size="11" font-weight="600" fill="#e2e8f0">Exact Ridge (201 α)</text>
    <text x="868" y="208" font-size="10" fill="#58e6c1">Rust path + max feature contribution</text>
    <rect x="858" y="226" width="214" height="44" rx="7" fill="#0d1727" stroke="#58e6c1" stroke-opacity="0.45"/>
    <text x="868" y="244" font-size="11" font-weight="600" fill="#e2e8f0">LocalRidge (Lee 2025)</text>
    <text x="868" y="260" font-size="10" fill="#58e6c1">Rust Cholesky</text>
    <rect x="858" y="278" width="214" height="36" rx="7" fill="#0d1727" stroke="#284060"/>
    <text x="868" y="300" font-size="11" fill="#cbd5e1">Softplus MLP (512-128-128)</text>
    <text x="858" y="336" font-size="10.5" font-weight="600" fill="#f6b93b">{"诊断 1−K_max · max|xw|" if is_zh else "Diagnostics 1−K_max · max|xw|"}</text>
    <text x="858" y="354" font-size="10" fill="#94a3b8">{"DGTL_DISABLE_RUST=1 回退" if is_zh else "DGTL_DISABLE_RUST=1 fallback"}</text>

    <!-- Arrows -->
    <line x1="252" y1="130" x2="288" y2="130" stroke="#67b7ff" stroke-width="2.2" marker-end="url(#arrb)"/>
    <line x1="528" y1="195" x2="568" y2="195" stroke="#58e6c1" stroke-width="2.2" marker-end="url(#arr)"/>
    <line x1="800" y1="195" x2="838" y2="195" stroke="#58e6c1" stroke-width="2.2" marker-end="url(#arr)"/>
  </g>
</svg>
"""
    fname = "architecture-pipeline.zh.svg" if is_zh else "architecture-pipeline.svg"
    (assets / fname).write_text(svg, encoding="utf-8")


def fig1_extrapolation(summary: dict, figures: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.4))
    lic_specs = [
        ("lic/eform/random/svr/all", "(a) LIC Interpolation (Random)"),
        ("lic/eform/group/svr/all", "(b) LIC Structural Extrap. (Host)"),
        ("lic/eform/target/svr/all", "(c) LIC Property Extrap. (Target)"),
        ("lic/eform/target_group/svr/all", "(d) LIC Coupled Extrap. (Host+Target)"),
    ]
    for ax, (key, title) in zip(axes.ravel()[:4], lic_specs):
        d = summary[key]
        z = _load_npz(key)
        yo, po, yt, pt = z["y_oof"], z["pred_oof"], z["y_test"], z["pred_test"]
        rng = d["train_range"]
        lo = min(yo.min(), po.min(), yt.min(), pt.min())
        hi = max(yo.max(), po.max(), yt.max(), pt.max())
        pad = 0.05 * (hi - lo)
        ax.axvspan(rng[0], rng[1], color="#e2e8f0", alpha=0.55, zorder=0, label="Train target range")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#64748b", lw=1.0, zorder=1)
        ax.scatter(yo, po, s=6, color="#3b82f6", alpha=0.25, lw=0, rasterized=True, label="OOF validation")
        ax.scatter(yt, pt, s=7, color="#ea580c", alpha=0.48, lw=0, rasterized=True, label="Test predictions")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("DFT $E_{\\mathrm{form}}$ (eV/atom)", fontsize=9.5)
        ax.set_ylabel("Predicted (eV/atom)", fontsize=9.5)
        slope = d.get("slope_outside")
        slope_str = f"\nOOD slope={slope:.2f}" if slope is not None and not np.isnan(slope) else ""
        ax.text(
            0.04, 0.95,
            f"RMSE={d['test']['rmse']:.3f} eV/at\nR²={d['test']['r2']:.3f}{slope_str}",
            transform=ax.transAxes, va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92),
        )
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8, markerscale=2.2)

    # Panel (e): AoI Temporal Parity comparing 3GNN+SVR, SchNet+DimeNet++, Matminer+SVR
    ax_e = axes[1, 1]
    d_aoi = summary["aoi/eform/temporal/svr/all"]
    z_svr = _load_npz("aoi/eform/temporal/svr/all")
    z_sd = _load_npz("aoi/eform/temporal/svr/schnet+dimenetpp")
    z_mat = _load_npz("aoi/eform/temporal/svr/matminer")
    rng_a = d_aoi["train_range"]
    ax_e.axvspan(rng_a[0], rng_a[1], color="#e2e8f0", alpha=0.6, zorder=0)
    ax_e.axvline(rng_a[1], color="#475569", ls=":", lw=1.1)
    ax_e.plot([-1.4, 4.7], [-1.4, 4.7], "--", color="#64748b", lw=1.0)
    for feat, run, label, color, alpha in [
        ("matminer", z_mat, "Matminer+SVR", "#ef4444", 0.22),
        ("all", z_svr, "3GNN+SVR", "#2563eb", 0.30),
        ("schnet+dimenetpp", z_sd, "SchNet+DimeNet++", "#0d9488", 0.36),
    ]:
        outside = summary[f"{AOI}/{feat}"]["test_outside"]["rmse"]
        ax_e.scatter(run["y_test"], run["pred_test"], s=6, color=color, alpha=alpha,
                     lw=0, rasterized=True, label=f"{label} (outside {outside:.3f})")
    ax_e.set_xlim(-1.4, 4.7)
    ax_e.set_ylim(-1.4, 4.7)
    ax_e.set_aspect("equal")
    ax_e.set_title("(e) AoI Temporal (MP18 → MP21)", fontsize=11, fontweight="bold", loc="left")
    ax_e.set_xlabel("DFT $E_{\\mathrm{form}}$ (eV/atom)", fontsize=9.5)
    ax_e.set_ylabel("Predicted (eV/atom)", fontsize=9.5)
    ax_e.legend(loc="upper left", frameon=True, fontsize=7.8, markerscale=2.2)

    # Panel (f): AoI Inside vs Outside RMSE bar chart including Paper E2E CGCNN 2.778
    ax_f = axes[1, 2]
    models = ["SchNet+\nDimeNet++", "3GNN+\nRidge", "3GNN+\nSVR", "Matminer+\nSVR", "E2E CGCNN\n(Paper)"]
    inside_v = [
        summary["aoi/eform/temporal/svr/schnet+dimenetpp"]["test_inside"]["rmse"],
        summary["aoi/eform/temporal/ridge/all"]["test_inside"]["rmse"],
        summary["aoi/eform/temporal/svr/all"]["test_inside"]["rmse"],
        summary["aoi/eform/temporal/svr/matminer"]["test_inside"]["rmse"],
        AOI_BASELINE["rmse_inside"],
    ]
    outside_v = [
        summary["aoi/eform/temporal/svr/schnet+dimenetpp"]["test_outside"]["rmse"],
        summary["aoi/eform/temporal/ridge/all"]["test_outside"]["rmse"],
        summary["aoi/eform/temporal/svr/all"]["test_outside"]["rmse"],
        summary["aoi/eform/temporal/svr/matminer"]["test_outside"]["rmse"],
        AOI_BASELINE["rmse_outside"],
    ]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax_f.bar(x - w / 2, inside_v, w, color="#3b82f6", label="True target inside pool range")
    b2 = ax_f.bar(x + w / 2, outside_v, w, color="#ea580c", label="True target outside pool range")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax_f.text(rect.get_x() + rect.get_width() / 2, h + 0.05, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_f.set_xticks(x)
    ax_f.set_xticklabels(models, fontsize=8.4)
    ax_f.set_ylim(0, 3.25)
    ax_f.set_ylabel("Test RMSE (eV/atom)", fontsize=9.5)
    ax_f.set_title("(f) AoI Interpolation vs Extrapolation RMSE", fontsize=11, fontweight="bold", loc="left")
    ax_f.legend(loc="upper left", frameon=True, fontsize=8)

    fig.suptitle("Decoupled Transfer Learning Across Four LIC Scenarios and MP18→MP21 Temporal Extrapolation", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(figures / "fig1_extrapolation_scenarios.png")
    plt.close(fig)


def fig2_ablations(summary: dict, figures: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) 7 GNN feature combinations heatmap
    feats = ["cgcnn", "schnet", "dimenetpp", "cgcnn+schnet", "cgcnn+dimenetpp", "schnet+dimenetpp", "all"]
    feat_lbls = ["CGCNN", "SchNet", "DimeNet++", "CG+SchNet", "CG+DimeNet++", "SchNet+DimeNet++", "All 3 GNNs"]
    cols = [
        ("lic/eform/random/svr", "LIC\nRandom", "test"),
        ("lic/eform/group/svr", "LIC\nHost", "test"),
        ("lic/eform/target/svr", "LIC\nTarget", "test"),
        ("lic/eform/target_group/svr", "LIC\nCoupled", "test"),
        ("aoi/eform/temporal/svr", "AoI\nAll", "test"),
        ("aoi/eform/temporal/svr", "AoI\nOutside", "test_outside"),
    ]
    mat = np.zeros((len(feats), len(cols)))
    for i, f in enumerate(feats):
        for j, (prefix, _, subk) in enumerate(cols):
            mat[i, j] = summary[f"{prefix}/{f}"][subk]["rmse"]
    # Column-normalized shading so best/worst in each task stands out cleanly
    col_norm = (mat - mat.min(0, keepdims=True)) / (mat.max(0, keepdims=True) - mat.min(0, keepdims=True) + 1e-12)
    ax1.imshow(col_norm, cmap="YlGnBu_r", aspect="auto", vmin=-0.1, vmax=1.15)
    ax1.grid(False)
    for i in range(len(feats)):
        for j in range(len(cols)):
            is_best = abs(mat[i, j] - mat[:, j].min()) < 1e-6
            txt = f"{mat[i, j]:.3f}" + (" ★" if is_best else "")
            col_txt = "#ffffff" if col_norm[i, j] < 0.35 else "#0f172a"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=9, fontweight="bold" if is_best else "normal", color=col_txt)
    ax1.set_xticks(range(len(cols)))
    ax1.set_xticklabels([c[1] for c in cols], fontsize=9.2)
    ax1.set_yticks(range(len(feats)))
    ax1.set_yticklabels(feat_lbls, fontsize=9.5)
    ax1.set_title("(a) GNN Feature Ablation (RBF-SVR Test RMSE, ★ = Column Best)", fontsize=11, fontweight="bold", loc="left")

    # (b) Regressor & Kernel stability-extrapolation trade-off
    regs = [
        ("svr", "SVR (RBF)", "#0d9488", "o"),
        ("ridge", "Ridge", "#2563eb", "s"),
        ("svr_linear", "SVR (Linear)", "#7c3aed", "^"),
        ("svr_poly", "SVR (Poly-3)", "#d97706", "D"),
        ("local_ridge", "LocalRidge", "#0284c7", "P"),
        ("mlp", "MLP (ReLU)", "#dc2626", "X"),
    ]
    offsets = {
        "svr": (8, -4),
        "ridge": (8, 4),
        "svr_linear": (-62, 6),
        "svr_poly": (8, -10),
        "local_ridge": (8, 4),
        "mlp": (-32, 9),
    }
    for r, lbl, col, mk in regs:
        x_lic = summary[f"lic/eform/target_group/{r}/all"]["test"]["rmse"]
        y_aoi = summary[f"aoi/eform/temporal/{r}/all"]["test_outside"]["rmse"]
        slp = summary[f"aoi/eform/temporal/{r}/all"]["slope_outside"]
        ax2.scatter(x_lic, y_aoi, s=130, color=col, marker=mk, edgecolor="#0f172a", lw=0.8, zorder=4, label=lbl)
        dx, dy = offsets[r]
        ax2.annotate(f"{lbl}\n(slope={slp:.2f})", (x_lic, y_aoi), xytext=(dx, dy), textcoords="offset points", fontsize=8.4, color="#1e293b", fontweight="bold")

    ax2.set_xlim(0.15, 0.85)
    ax2.set_ylim(0.50, 1.08)
    ax2.set_xlabel("LIC Coupled Extrap. RMSE (Host + Target, eV/atom)", fontsize=9.8)
    ax2.set_ylabel("AoI Temporal Outside-Range RMSE (eV/atom)", fontsize=9.8)
    ax2.set_title("(b) Regressor RMSE on Two Holdouts", fontsize=11, fontweight="bold", loc="left")

    fig.tight_layout()
    fig.savefig(figures / "fig2_ablations_and_kernels.png")
    plt.close(fig)


def fig3_diagnostics(summary: dict, figures: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.4))

    # (a) AoI SVR dissimilarity diagnostic
    ax = axes[0, 0]
    d_a = summary["aoi/eform/temporal/svr/all"]
    z_a = _load_npz("aoi/eform/temporal/svr/all")
    err_a = np.abs(z_a["pred_test"] - z_a["y_test"])
    out_a = (z_a["y_test"] < d_a["train_range"][0]) | (z_a["y_test"] > d_a["train_range"][1])
    ax.scatter(z_a["diag_score"][~out_a], err_a[~out_a], s=7, color="#3b82f6", alpha=0.25, lw=0, rasterized=True, label="Inside range")
    ax.scatter(z_a["diag_score"][out_a], err_a[out_a], s=10, color="#ea580c", alpha=0.55, lw=0, rasterized=True, label="Outside range")
    ax.set_xlabel("RBF Dissimilarity Score $s_{\\mathrm{SVR}}(x) = 1 - K_{\\max}(x)$", fontsize=9.5)
    ax.set_ylabel("Absolute Prediction Error (eV/atom)", fontsize=9.5)
    ax.set_title(f"(a) AoI SVR Diagnostic (Pearson $r = {d_a['diagnostic']['pearson']:.3f}$)", fontsize=11, fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5, markerscale=2.0)

    # (b) LIC Coupled Ridge diagnostic
    ax = axes[0, 1]
    d_b = summary["lic/eform/target_group/ridge/all"]
    z_b = _load_npz("lic/eform/target_group/ridge/all")
    err_b = np.abs(z_b["pred_test"] - z_b["y_test"])
    out_b = (z_b["y_test"] < d_b["train_range"][0]) | (z_b["y_test"] > d_b["train_range"][1])
    ax.scatter(z_b["diag_score"][~out_b], err_b[~out_b], s=8, color="#3b82f6", alpha=0.35, lw=0, rasterized=True, label="Inside range")
    ax.scatter(z_b["diag_score"][out_b], err_b[out_b], s=10, color="#dc2626", alpha=0.55, lw=0, rasterized=True, label="Outside range")
    ax.set_xlabel("Ridge Max Feature Contribution $s_{\\mathrm{Ridge}}(x) = \\max_j |x_j w_j|$", fontsize=9.5)
    ax.set_ylabel("Absolute Prediction Error (eV/atom)", fontsize=9.5)
    ax.set_title(f"(b) LIC Coupled Ridge Diagnostic (Pearson $r = {d_b['diagnostic']['pearson']:.2f}$)", fontsize=11, fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5, markerscale=2.0)

    # (c) Threshold sensitivity sweeps (LIC target, LIC target_group, AoI target)
    ax = axes[1, 0]
    sweep_keys = [
        ("lic/eform/target[-2.0,0.3]/svr/all", "LIC target\n[-2.0, 0.3]"),
        ("lic/eform/target/svr/all", "LIC target\n[-1.7, 0.1]"),
        ("lic/eform/target[-1.4,-0.1]/svr/all", "LIC target\n[-1.4, -0.1]"),
        ("lic/eform/target_group[-2.9,0.5]/svr/all", "LIC coupled\n[-2.9, 0.5]"),
        ("lic/eform/target_group/svr/all", "LIC coupled\n[-2.6, 0.4]"),
        ("lic/eform/target_group[-2.3,0.3]/svr/all", "LIC coupled\n[-2.3, 0.3]"),
        ("aoi/eform/target[<1.0]/svr/all", "AoI target\n(<1.0)"),
        ("aoi/eform/target[<0.5]/svr/all", "AoI target\n(<0.5)"),
    ]
    xs = np.arange(len(sweep_keys))
    rmses = [summary[k]["test_outside"]["rmse"] for k, _ in sweep_keys]
    slopes = [summary[k]["slope_outside"] for k, _ in sweep_keys]
    ax.bar(xs, rmses, 0.56, color=["#0d9488"] * 3 + ["#2563eb"] * 3 + ["#d97706"] * 2, alpha=0.85, label="OOD RMSE (eV/atom)")
    ax.set_ylabel("Outside-Range RMSE (eV/atom)", fontsize=9.5, color="#0f172a")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in sweep_keys], fontsize=7.8)
    ax.set_ylim(0, 1.18)
    ax_r = ax.twinx()
    ax_r.plot(xs, slopes, "o", color="#dc2626", ms=6, label="Outside-range slope")
    ax_r.set_ylabel("OOD Extrapolation Slope", fontsize=9.5, color="#dc2626")
    ax_r.set_ylim(0.0, 1.12)
    ax_r.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=8.2)
    ax.set_title("(c) Threshold Sensitivity Across Held-out Cohorts", fontsize=11, fontweight="bold", loc="left")

    # (d) Fermi energy 4-scenario generalization (Table S1 & dgtl runs)
    ax = axes[1, 1]
    scens = ["random", "group", "target", "target_group"]
    scen_lbls = ["Interpolation\n(Random)", "Structural\n(Host)", "Property\n(q05/q95)", "Coupled\n(q01/q99)"]
    dgtl_svr = [summary[f"lic/efermi/{s}/svr/all"]["test"]["rmse"] for s in scens]
    dgtl_rdg = [summary[f"lic/efermi/{s}/ridge/all"]["test"]["rmse"] for s in scens]
    paper_svr = [PAPER[f"lic/efermi/{s}/svr/all"]["rmse"] for s in scens]
    paper_cgcnn = [PAPER_BASELINES[f"lic/efermi/{s}"]["End-to-end CGCNN"]["rmse"] for s in scens]
    x4 = np.arange(4)
    w4 = 0.20
    ax.bar(x4 - 1.5 * w4, dgtl_svr, w4, color="#0d9488", label="Archived dgtl 3GNN+SVR")
    ax.bar(x4 - 0.5 * w4, dgtl_rdg, w4, color="#2563eb", label="Archived dgtl 3GNN+Ridge")
    ax.bar(x4 + 0.5 * w4, paper_svr, w4, color="#64748b", label="Paper 3GNN+SVR (Table S1)")
    ax.bar(x4 + 1.5 * w4, paper_cgcnn, w4, color="#ef4444", label="Paper E2E CGCNN (Table S1)")
    ax.set_xticks(x4)
    ax.set_xticklabels(scen_lbls, fontsize=8.8)
    ax.set_ylabel("Fermi Energy Test RMSE (eV)", fontsize=9.5)
    ax.set_ylim(0, 1.80)
    ax.set_title("(d) LIC Fermi Energy (Local Splits and Published References)", fontsize=11, fontweight="bold", loc="left")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(figures / "fig3_diagnostics_and_thresholds.png")
    plt.close(fig)


def fig4_rust_benchmarks(bench: dict, figures: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

    items = bench["kernels"] + bench["end_to_end"]
    labels = [
        "local_ridge_predict\n(1800q, n=120)",
        "e2e LocalRidge CV\n(n=1200, d=512)",
        "topk_neighbors_from_gram\n(5400 x 1800)",
        "ridge_max_contrib\n(5539 x 2304)",
        "ridge_path_cv_rmse\n(4 folds x 201 alphas)",
        "fused_rbf_from_gram\n(1800 x 5400)",
        "build_triplets\n(64 atoms, 2400 edges)",
        "e2e Ridge 201-α CV\n(eig dominates)",
        "e2e SVR-RBF medium\n(libsvm QP dominates)",
    ]
    by_name = {x["name"]: x for x in items}
    order_names = [
        "local_ridge_predict (1800q, n=120)",
        "e2e LocalRidge CV (n=1200,d=512)",
        "topk_neighbors_from_gram (5400x1800)",
        "ridge_max_contrib (5539x2304)",
        "ridge_path_cv_rmse (201 alphas)",
        "fused_rbf_from_gram (1800x5400)",
        "build_triplets (64 atoms, 2400e)",
        "e2e Ridge 201-a CV (n=1200,d=512)",
        "e2e SVR-RBF medium (libsvm-bound)",
    ]
    ordered = [by_name[n] for n in order_names]
    speedups = [x["speedup"] for x in ordered]
    y_pos = np.arange(len(ordered))[::-1]
    colors = ["#0d9488", "#0284c7", "#2563eb", "#4f46e5", "#7c3aed", "#d97706", "#059669", "#64748b", "#94a3b8"]

    ax1.barh(y_pos, speedups, height=0.64, color=colors)
    ax1.set_xscale("log")
    ax1.axvline(1.0, color="#475569", ls="--", lw=1.0)
    ax1.set_xlim(0.5, 6500.0)
    for yp, item in zip(y_pos, ordered):
        sp = item["speedup"]
        precision = 2 if sp < 2 else 1
        sp_txt = f"{sp:,.{precision}f}× ({item['python_ms']:,.1f}→{item['rust_ms']:,.1f} ms)"
        ax1.text(sp * 1.12, yp, sp_txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlabel("Measured Speedup over Pure Python / NumPy (log10 scale)", fontsize=9.5)
    ax1.set_title("(a) Rust (dgtl_core + Rayon) Speedups (Interleaved Medians)", fontsize=11, fontweight="bold", loc="left")

    # (b) Machine-precision numerical parity residuals
    diffs = [max(item["max_diff"], 1e-16) for item in ordered]
    exact_flags = [item["max_diff"] == 0.0 for item in ordered]
    bar_cols = ["#0d9488" if ex else "#2563eb" for ex in exact_flags]
    ax2.barh(y_pos, diffs, height=0.62, color=bar_cols)
    ax2.set_xscale("log")
    ax2.set_xlim(3e-17, 2e-10)
    for yp, d, ex in zip(y_pos, diffs, exact_flags):
        lbl = "0 (shown at floor)" if ex else f"{d:.2e}"
        ax2.text(d * 1.25, yp, lbl, va="center", ha="left", fontsize=8.3, color="#0f172a")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([l.split("\n")[0] for l in labels], fontsize=8.3)
    ax2.set_xlabel("Max |Rust − Python| Residual (log10 scale)", fontsize=9.5)
    ax2.set_title("(b) Numerical Parity Against Pure Python / NumPy", fontsize=11, fontweight="bold", loc="left")

    fig.tight_layout()
    fig.savefig(figures / "fig4_rust_benchmarks_and_parity.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs",
                        help="parent directory of assets/ and figures/ (default: docs)")
    out = parser.parse_args().output_dir
    assets, figures = out / "assets", out / "figures"
    assets.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    generate_logo_svg(assets)
    for lang, suffix in (("en", ""), ("zh", ".zh")):
        svg = _build_hero_svg(summary, bench, lang)
        (assets / f"hero-showcase{suffix}.svg").write_text(svg, encoding="utf-8")
        _build_arch_svg(lang, assets)

    fig1_extrapolation(summary, figures)
    fig2_ablations(summary, figures)
    fig3_diagnostics(summary, figures)
    fig4_rust_benchmarks(bench, figures)
    print(f"Generated 5 SVGs under {assets} and 4 PNGs under {figures}.")


if __name__ == "__main__":
    main()
