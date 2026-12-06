<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="decoupled-gtl logo">

<h1>decoupled-gtl (dgtl)</h1>

<p><b>Decoupled GNN Transfer Learning for Extrapolative Materials Property Prediction</b><br>
Frozen OC20 S2EF Embeddings · 6 Leakage-Free Splits · 79 Reproduced Runs · 24 Verified Math Checks · Optional Rust (PyO3 + Rayon) Core</p>

<p>
  <a href="https://doi.org/10.1103/pbrg-x848"><img alt="PRX Intelligence 1, 023019" src="https://img.shields.io/badge/PRX%20Intelligence-1%2C%20023019%20(2026)-0f766e?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2602.18054"><img alt="arXiv 2602.18054" src="https://img.shields.io/badge/arXiv-2602.18054-b31b1b?style=flat-square"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-2a47a8?style=flat-square">
  <img alt="Rust 1.85+ PyO3" src="https://img.shields.io/badge/Rust-1.85%2B%20%C2%B7%20PyO3-1b5e91?style=flat-square">
  <a href="https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="Math verified 24 of 24 checks" src="https://img.shields.io/badge/math%20verified-24%20%2F%2024-0f7466?style=flat-square"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-3c7a1e?style=flat-square"></a>
</p>

<p><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="docs/architecture.html">Interactive Architecture</a></p>

<p>
  <a href="#at-a-glance">Overview</a> ·
  <a href="#research-update--paper-audit">Paper Update &amp; Audit</a> ·
  <a href="#mathematical-framework--pipeline">Framework</a> ·
  <a href="#reproduced-benchmarks--79-run-discoveries">Benchmarks</a> ·
  <a href="#rust-pyo3--rayon-acceleration">Rust Core</a> ·
  <a href="#installation--quickstart">Quickstart</a> ·
  <a href="#known-limitations--citation">Citation</a>
</p>

<a href="docs/MATH_AND_PHYSICS.md"><img src="docs/assets/hero-showcase.svg" width="880" alt="decoupled-gtl Showcase: AoI MP18->MP21 temporal extrapolation (-68.3% OOD RMSE), LIC 4-scenario benchmarks vs End-to-end CGCNN, measured Rust (dgtl_core) speedups, and verified invariants"></a>

<p><sub>Every scatter point, trend curve, speedup bar, and KPI above is computed directly from <a href="results/summary.json"><code>results/summary.json</code></a>, <a href="results/runs/"><code>results/runs/*.npz</code></a>, <a href="benchmarks/results.json"><code>benchmarks/results.json</code></a>, and <a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a>.</sub></p>

</div>

---

## At a Glance

`decoupled-gtl` (`dgtl`) is an independent, clean-room re-implementation and scientific audit of:

> **T. Sugiura and T. Mizoguchi**, *Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning*, **PRX Intelligence 1**, 023019 (published **24 November 2026**). [doi:10.1103/pbrg-x848](https://doi.org/10.1103/pbrg-x848) · [arXiv:2602.18054](https://arxiv.org/abs/2602.18054)

No source code is copied from the authors' repository (`nmdl-mizo/decoupled-gnn-transfer-learning`); benchmark CSVs and released embeddings (CC BY 4.0) are downloaded via [`scripts/fetch_data.sh`](scripts/fetch_data.sh) rather than redistributed.

<table>
  <tr>
    <td align="center" width="25%"><h3>−68.3%</h3><sub>AoI Out-of-Range RMSE<br><code>0.881</code> vs <code>2.778 eV/at</code> (CGCNN)</sub></td>
    <td align="center" width="25%"><h3>0.209 / 0.578</h3><sub><code>SchNet+DimeNet++</code> Discovery<br>Beats 3-GNN on AoI (CV &amp; Test)</sub></td>
    <td align="center" width="25%"><h3>1,035× / 413×</h3><sub>Rust <code>LocalRidge</code> Speedup<br><code>13.5 s → 13 ms</code> · <code>232 s → 0.56 s</code></sub></td>
    <td align="center" width="25%"><h3>24 / 24</h3><sub>Math, Physics &amp; Parity Checks<br>Rust vs NumPy <code>≤ 1.2×10⁻¹²</code></sub></td>
  </tr>
</table>

> **Deep-Dive Monographs, Bilingual Architecture & Interactive Explorer**
> - **Full 9-Chapter Mathematical Monograph**: [`docs/MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) ([简体中文版](docs/MATH_AND_PHYSICS.zh-CN.md)) — complete derivations of Ridge primal/dual spectral paths, RBF Taylor/far-field asymptotics, doubly-centered Local Ridge Cholesky SPD guarantees, CV Jensen inequality, and Sec. IV E diagnostics.
> - **Architecture, Upstream Audit & Paper Errata (Bilingual)**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — one-page paper summary, paper-to-code map, 79-run walkthrough, and source-level audit of `nmdl-mizo/decoupled-gnn-transfer-learning`.
> - **Interactive Architecture Explorer & Full Results**: [`docs/architecture.html`](docs/architecture.html) · [`results/RESULTS.md`](results/RESULTS.md).

---

## Research Update & Paper Audit

A full verification across APS *PRX Intelligence*, arXiv, Crossref, OpenAlex, and the authors' GitHub repository (checked **2026-12-06**) confirms:

- **Formal Journal & Expanded Supplemental Material (`rev4`)**: The work was formally published open-access (CC BY 4.0) in **PRX Intelligence 1, Issue 2, 023019 (24 November 2026)** alongside **`Manuscript_Supplementary_TSugiura-Final_rev4.pdf`** (expanded from 10 figures in `arXiv:2602.18054v1` to **24 supplementary figures S1–S24 + Table S1**).
- **No Post-Publication Changes**: Neither `arXiv:2602.18054` (still `v1`) nor `nmdl-mizo/decoupled-gnn-transfer-learning` (single commit `b5a0ce6` on 2026-10-17, covering formation-energy scripts only) has received newer commits, errata, or follow-up releases since publication.
- **Upgrades Added Here to Align 100% With Formal `rev4` & Upstream Code**:
  - Added complete published **Table I**, **Table II** (including End-to-end CGCNN's `2.778 eV/atom` OOD RMSE), and **Supplemental Table S1 / Fig. S23** Fermi-energy baselines in [`dgtl/experiments.py`](dgtl/experiments.py) and [`results/RESULTS.md`](results/RESULTS.md).
  - Implemented upstream fold-weighted CV aggregation (`--cv-agg fold_weighted`) alongside `dgtl`'s pooled OOF RMSE (Theorem 3.1: Jensen's inequality $`\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}}`$), explaining part of the small LIC `group`/`target_group` CV shifts.
  - Added `--local-ridge-refit-pool` matching Paper Sec. IV D (refitting `LocalRidge` on all non-test rows for test prediction) and pure-NumPy **`mlp_softplus`** matching the exact `(512, 128, 128)` Softplus + AdamW neural head.
  - Fixed Windows NTFS `<` filename incompatibility (`target[<0.5]` → `target[lt0.5]` via bit-exact git renames + `_run_stem()` in `dgtl/experiments.py`).

<details>
<summary><strong>Paper &amp; Supplemental <code>rev4</code> Errata Identified During Close Reading</strong></summary>

| Location | Printed in Published Paper / `rev4` | Verified Correction |
| :--- | :--- | :--- |
| **Main Sec. IV D (p. 13)** | Cites Ref. `[33]` (own Supplemental Material) for similarity-based ridge regression | Should cite Ref. `[34]` (S. Lee *et al.*, *Mach. Learn. Sci. Technol.* **6**, 035052, 2025) |
| **Main Table II (p. 7)** | Labels baselines as `"Previous study [21]"` (Gibson *et al.*, 2022) | AoI temporal baselines originate from Ref. `[23]` (K. Li *et al.*, *npj Comput. Mater.* **9**, 55, 2023) |
| **Supp. Fig. S22 Caption** | States Fermi-energy property extrapolation RMSE = `1.270 eV` | Both Main Sec. III G and Supp. Table S1 report `1.269 eV` |
| **Supp. Figs. S23–S24** | Internal cross-references retain pre-revision numbering (`Fig. 8`, `Fig. 6`, `Figs. 8-9`) | Correspond to `Fig. S22`, `Fig. S8`, and `Figs. S22–S23` in the 24-figure `rev4` supplement |

</details>

---

## Mathematical Framework & Pipeline

<div align="center">
<img src="docs/assets/architecture-pipeline.svg" width="880" alt="Decoupled transfer learning and Rust acceleration pipeline">
</div>

End-to-end GNN fine-tuning couples structural feature extraction $`\phi_\theta(\mathcal{C})`$ with downstream label variance, collapsing predictions toward the training interval $`[y_{\min}, y_{\max}]`$ under extrapolation. Decoupled transfer learning separates the stages completely:

1. **Frozen Structural Extraction (`2,304-D`)**: Three OC20 S2EF models extract $`SE(3)`$- and supercell-invariant atom-mean embeddings before their energy heads: $`\mathbf{x}(\mathcal{C}) = [\phi_{\mathrm{CGCNN}}(\mathcal{C}) \in \mathbb{R}^{512};\; \phi_{\mathrm{SchNet}}(\mathcal{C}) \in \mathbb{R}^{1024};\; \phi_{\mathrm{DimeNet++}}(\mathcal{C}) \in \mathbb{R}^{768}]`$.
2. **Leakage-Free Splits & Pool-Only Scaling**: Test sets are isolated **first** according to six realistic deployment regimes (`random`, `group`, `target`, `target_group`, `temporal`, `nelements`), with `GroupKFold` enforced inside validation whenever hosts are grouped. Both `MinMaxScaler` and target standardization $`z = (y - \mu_{\mathrm{pool}})/\sigma_{\mathrm{pool}}`$ are fit strictly on non-test rows.
3. **Second-Stage Regressors**:
   - **Exact Ridge Path (`201` $`\alpha`$-values)**: One primal/dual eigendecomposition solves the entire grid analytically, $`\hat{\mathbf{w}}(\alpha) = \mathbf{V}\operatorname{diag}(\mathbb{1}_{s_m > \tau}/(s_m + \alpha))\mathbf{c}`$.
   - **Kernel SVR (`rbf`, `linear`, `poly`)**: Precomputed Gram matrices with `gamma = 1 / (d * Var(X_tr))` provide smooth near-OOD Taylor extrapolation while bounding far-OOD host jumps toward bias $`b`$.
   - **Local Ridge (`Lee et al. 2025`)**: Doubly centered sub-Gram $`\mathbf{K}_c = \mathbf{H}_n \mathbf{K} \mathbf{H}_n \succeq 0`$ solved via Rust Cholesky in $`O(n^3)`$ per query.
4. **Sec. IV E Applicability Diagnostics**: Label-free uncertainty proxies $`s_{\mathrm{SVR}}(\mathbf{x}) = 1 - \max_i K_{\mathrm{RBF}}(\mathbf{x}, \mathbf{x}_i)`$ and $`s_{\mathrm{Ridge}}(\mathbf{x}) = \max_j \lvert \tilde{x}_j w_j \rvert`$.

---

## Reproduced Benchmarks & 79-Run Discoveries

Full tables across all **79 runs** live in [`results/RESULTS.md`](results/RESULTS.md). Headline test-set metrics (RMSE and MAE in `eV/atom` for formation energy; `eV` for Fermi energy):

### Layered Intercalation Compounds (LIC, 9,024 structures — Table I)

| Scenario | $`n_{\mathrm{test}}`$ | `dgtl` SVR RMSE | Paper SVR RMSE | `dgtl` Ridge RMSE | Paper E2E CGCNN | `dgtl` SVR MAE | `dgtl` SVR $`R^2`$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpolation (`random`) | 1,804 | **0.055** | 0.055 | 0.081 | 0.063 | 0.035 | 0.995 |
| Structural (`group`, unseen hosts) | 1,776 | **0.112** | 0.099 | 0.153 | 0.120 | 0.080 | 0.985 |
| Property (`target`, out-of-range) | 2,035 | 0.198 | 0.205 | **0.190** | 0.378 | 0.144 | 0.976 |
| Coupled (`target_group`, host + target) | 2,688 | **0.216** | 0.199 | 0.624 | 0.308 | 0.166 | 0.960 |

### Alloys of Interest Temporal Benchmark (MP18 → MP21 — Table II)

Train/validation pool spans `[-1.090, 1.575] eV/atom` (2,261 structures); MP21 test additions (5,539 structures) extend to `4.416 eV/atom`.

| Model | RMSE All | RMSE Inside | RMSE Outside | MAE | $`R^2`$ | Paper (All / In / Out) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`SchNet + DimeNet++` + SVR (`dgtl`)** | **0.209** | 0.127 | **0.578** | 0.114 | **0.937** | — *(ablation discovery)* |
| **3 GNNs + Ridge (`dgtl`)** | 0.269 | **0.126** | 0.818 | 0.130 | 0.895 | — |
| **3 GNNs + SVR (`dgtl`)** | 0.296 | 0.151 | 0.881 | 0.143 | 0.873 | `0.296 / 0.151 / 0.881` |
| Matminer + SVR (`dgtl`) | 0.702 | 0.240 | 2.262 | 0.297 | 0.284 | `0.702 / 0.240 / 2.262` |
| End-to-end CGCNN *(Paper Table II)* | 0.876 | 0.332 | 2.778 | 0.356 | -0.112 | `0.876 / 0.332 / 2.778` |
| XGBoost / Linear forest / ALIGNN / RF *(Paper)* | 0.537–0.879 | — | — | 0.239–0.382 | -0.119–0.582 | Ref. `[23]` baselines |

<div align="center">
<img src="docs/figures/fig1_extrapolation_scenarios.png" width="900" alt="Figure 1: LIC four extrapolation scenarios and AoI MP18->MP21 temporal extrapolation parity plots">
</div>

### Five Key Findings Beyond the Main Paper

1. **Removing CGCNN Dramatically Improves AoI Extrapolation**: Dropping CGCNN (`SchNet+DimeNet++`) cuts AoI overall RMSE from `0.296` to **`0.209`** and out-of-range RMSE from `0.881` to **`0.578 eV/atom`** — and validation OOF RMSE drops synchronously (`0.076 → 0.059`), so standard CV model selection picks it without peeking at the test set. Conversely, LIC coupled extrapolation needs all 3 GNNs (`0.216` vs `0.283`).
2. **Quantifying Real Extrapolation via OOD Slope ($`\beta_{\mathrm{OOD}}`$)**: Aggregate RMSE hides flattening. Over test rows beyond `1.575 eV/atom`, `SchNet+DimeNet++` retains slope **`0.76`**, `3GNN+SVR` **`0.66`**, `3GNN+Ridge` **`0.53`**, and `Matminer+SVR` collapses to **`0.10`**.
3. **Host-Shift Stability vs. Aggressive Extrapolation Trade-Off**: Cubic polynomial SVR (`svr_poly`) pushes AoI OOD slope to `1.44` (`RMSE_out = 0.578`), yet blows up on unseen LIC hosts (`0.476`) alongside `Ridge` (`0.624`) and `svr_linear` (`0.770`). Only bounded-kernel `RBF-SVR` (`0.216`) and `LocalRidge` (`0.276`) survive host shifts cleanly.
4. **Regime-Dependent Reliability Diagnostics**: RBF dissimilarity $`1 - K_{\max}`$ strongly flags error on AoI temporal extrapolation (Pearson $`r = 0.822`$) but drops to $`r = 0.24`$ on LIC host shifts, whereas Ridge's $`\max_j \lvert x_j w_j \rvert`$ spikes (`r = 0.941`) specifically on exploding host-shift outliers in `lic/eform/target_group/ridge`.
5. **Generalization to Electronic Properties (`efermi`, Supp. Table S1)**: On Fermi energy across LIC splits, `3GNN+SVR` achieves `0.375 / 0.345 / 1.558 / 1.531 eV` (quantile cuts, vs Paper Table S1's `0.352 / 0.502 / 1.269 / 1.200 eV` vs End-to-end CGCNN `0.381 / 0.613 / 1.517 / 1.330 eV`).

<div align="center">
<img src="docs/figures/fig2_ablations_and_kernels.png" width="900" alt="Figure 2: GNN feature ablation heatmap and regressor host-stability vs AoI OOD trade-off">
<img src="docs/figures/fig3_diagnostics_and_thresholds.png" width="900" alt="Figure 3: Reliability diagnostics, threshold sensitivity sweeps, and Fermi energy comparison">
</div>

---

## Rust (PyO3 + Rayon) Acceleration

Profiling the unmodified Python implementation revealed that per-query `LocalRidge` solves accounted for `13.5 s` on a single 1,800-query predict call (`232 s` in full CV), while fused RBF kernels, 201-`\alpha` Ridge paths, neighbor selection, and periodic triplet building formed secondary bottlenecks. `crates/dgtl-core` + `crates/dgtl-py` (`dgtl_core`) accelerate those exact kernels in parallel safe Rust (zero C/Fortran dependencies) with automatic pure-NumPy fallback (`DGTL_DISABLE_RUST=1` or when uncompiled).

| Benchmark (`AMD64 32-core`, interleaved median) | Pure Python (ms) | Rust `dgtl_core` (ms) | Speedup | Max $`\lvert \mathrm{Rust} - \mathrm{Py} \rvert`$ |
| :--- | ---: | ---: | ---: | ---: |
| `local_ridge_predict` (`1800q, n=120`) | 13,477.1 | 13.0 | **1,034.6×** | `5.27e-16` |
| End-to-end `LocalRidge` 2-stage CV (`n=1200, d=512`) | 232,089.6 | 562.5 | **412.6×** | `1.24e-12` |
| `topk_neighbors_from_gram` (`5400 × 1800, k=200`) | 74.2 | 4.0 | **18.7×** | `0` (exact) |
| `ridge_max_contrib` (`5539 × 2304`) | 33.2 | 2.1 | **16.0×** | `0.00` (bit-exact) |
| `ridge_path_cv_rmse` (`4 folds × 201 α`) | 174.8 | 13.1 | **13.4×** | `8.88e-16` |
| `fused_rbf_from_gram` (`1800 × 5400`) | 88.2 | 8.4 | **10.5×** | `0.00` (bit-exact) |
| `build_triplets` (`64 atoms, 2400 edges`) | 9.4 | 1.8 | **5.1×** | `0.00` (bit-exact) |
| End-to-end `Ridge` 201-`\alpha` CV (`n=1200, d=512`) | 353.8 | 328.9 | **1.08×** *(OpenBLAS eig dominates)* | `0.00` |
| End-to-end `KernelSVR` RBF (`medium` grid) | 260.8 | 273.4 | **0.95×** *(libsvm QP dominates)* | `0.00` |

> **Honest Scope Note**: For `KernelSVR`, runtime is dominated by `scikit-learn`'s `libsvm` dual QP solver, so end-to-end wall time stays `~1.0×` even though RBF kernel & dissimilarity construction runs `10.5×` faster. For `LocalRidge` and kernel diagnostics, Rust delivers two-to-three orders of magnitude acceleration.

<div align="center">
<img src="docs/figures/fig4_rust_benchmarks_and_parity.png" width="900" alt="Figure 4: Measured Rust vs Python speedups and machine-precision parity residuals">
</div>

---

## Installation & Quickstart

### Pure-Python Install (Zero Rust Toolchain Required)

```bash
pip install -e ".[dev]"             # numpy, pandas, scipy, scikit-learn, matplotlib, pytest
bash scripts/fetch_data.sh          # downloads LIC & AoI tables + published CC BY 4.0 embeddings (~190 MB) into data/

python -m dgtl info                 # print active compute backend (Rust or NumPy), regressors, and splits
pytest -q                           # 23 core/parity tests (plus test_extract.py when PyTorch+pymatgen installed)
python scripts/verify_math.py       # 24 standalone mathematical, physics & Rust parity checks
```

### Optional Rust (`dgtl_core`) Build for `1,035×` LocalRidge & Fast Kernels

```bash
pip install maturin
maturin develop --release -m crates/dgtl-py/Cargo.toml
python -m dgtl info                 # confirms "rust (dgtl_core 0.2.0)"
python benchmarks/run_benchmarks.py # reproduces benchmarks/results.json
```

### Running Experiments & Reproducing Tables

```bash
# Single experiments (new flags: --cv-agg pooled|fold_weighted, --local-ridge-refit-pool, --regressor mlp_softplus)
python -m dgtl run --dataset lic --split target --lower -1.7 --upper 0.1 --regressor svr --plot parity.png
python -m dgtl run --dataset aoi --split temporal --regressor ridge
python -m dgtl run --dataset lic --split target_group --lower -2.6 --upper 0.4 --regressor local_ridge --local-ridge-refit-pool

# Full paper & ablation suites (resumable, CPU-only)
python -m dgtl suite main --jobs 4
python -m dgtl suite full --jobs 4 --svr-grid medium
python -m dgtl report               # refreshes results/RESULTS.md and summary figures
```

### Using Your Own Crystal Structures or Newer Foundation Models

```bash
# 1. Extract frozen OC20 embeddings (requires pip install -e ".[gnn]" and OC20 checkpoints)
python -m dgtl.extract.run --csv my.csv --structure-col cif --checkpoint-dir checkpoints --out work/emb

# 2. Run regression & extrapolation diagnostics (--embeddings accepts any .npy blocks, e.g. MACE/CHGNet)
python -m dgtl run --dataset custom --csv my.csv --target band_gap --group host \
    --embeddings work/emb/cgcnn.npy work/emb/schnet.npy work/emb/dimenetpp.npy \
    --split target_group --lower 0.5 --upper 3.0 --regressor svr
```

---

## Known Limitations & Citation

- **GNN Checkpoint Numerical Audit**: `dgtl/extract/` matches OC20 parameter naming and passes all unit-cell supercell, rotation, and cutoff invariance tests (`tests/test_extract.py`), though original OC20 `.pt` checkpoint URLs could not be downloaded in the offline authoring sandbox; run `python -m dgtl.extract.run --dataset lic --max-rows 50` against `data/lic/embeddings/` once checkpoints are placed in `checkpoints/`.
- **End-to-End GPU Baselines**: GPU fine-tuned CGCNN / DimeNet++ / ALIGNN baselines from Tables I, II, and S1 are cited directly from the published paper rather than re-trained.
- **Single Seed & Fermi Thresholds**: Following the paper, each split runs a single seed (`3776`), and `suite full` uses quantile cuts (`q05/q95`, `q01/q99`) for `efermi` since explicit cuts were omitted in the paper text.

```bibtex
@article{sugiura2026decoupled,
  title   = {Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning},
  author  = {Sugiura, Tasuku and Mizoguchi, Teruyasu},
  journal = {PRX Intelligence},
  volume  = {1},
  number  = {2},
  pages   = {023019},
  year    = {2026},
  month   = {nov},
  doi     = {10.1103/pbrg-x848},
  url     = {https://doi.org/10.1103/pbrg-x848}
}
```

### License & Attribution

- Code (`dgtl`, `crates/`, `scripts/`): **MIT License** ([`LICENSE`](LICENSE)).
- Datasets, precomputed embeddings, and derived results under [`results/`](results/): **CC BY 4.0** — full provenance and third-party notices in [`NOTICE`](NOTICE).
