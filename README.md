# decoupled-gtl

**English** · [简体中文](README.zh-CN.md) · [Release v0.2.0](https://github.com/FelixJiashengFu/decoupled-gtl/releases/tag/v0.2.0) · [Results](results/RESULTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Mathematics](docs/MATH_AND_PHYSICS.md) · [Research sources](docs/RESEARCH.md)

[Quickstart](#install-and-run) · [Split design](#data-sources-and-split-design) · [Custom features](#use-your-own-crystal-features) · [Reproduction](#reproduce-runs-and-read-the-outputs) · [Rust extension](#optional-rust-acceleration)

[![CI](https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`dgtl` uses frozen crystal graph embeddings with small regression models to study materials property prediction under distribution shift. Run the downstream experiments on CPU with the authors’ released features, or supply your own feature matrices and design a holdout that matches your scientific question.

## What extrapolation looks like

![Alloys of Interest parity plots for three archived models. The shaded region shows the range of formation energies in the MP18 training pool.](results/figures/aoi_parity.png)

In the Alloys of Interest (AoI) temporal split, 479 of 5,539 MP21 test structures have formation energies outside the MP18 training range. Those rows account for about 8.6% of the test set. The archived RBF SVR with three GNN feature blocks has RMSE **0.151 eV/atom inside** the range and **0.881 eV/atom outside**. Quoting only the overall **0.296 eV/atom** would hide that difference. Each dot in the figure is an archived prediction. [AoI run JSON](results/runs/aoi__eform__temporal__svr__all.json) · [Prediction arrays](results/runs/aoi__eform__temporal__svr__all.npz)

| Archived AoI features and regressor | Test rows (outside) | RMSE all / inside / outside, eV/atom |
| --- | ---: | ---: |
| CGCNN + SchNet + DimeNet++ · RBF SVR | 5,539 (479) | 0.296 / 0.151 / 0.881 |
| CGCNN + SchNet + DimeNet++ · Ridge | 5,539 (479) | 0.269 / 0.126 / 0.818 |
| SchNet + DimeNet++ · RBF SVR | 5,539 (479) | 0.209 / 0.127 / 0.578 |
| Matminer descriptors · RBF SVR | 5,515 (475) | 0.702 / 0.240 / 2.262 |

The training range was approximately −1.090 to 1.575 eV/atom. The paper reports 2.778 eV/atom outside the range for its end-to-end CGCNN, compared with 0.881 eV/atom for the archived three-GNN SVR in this setting. The Matminer data path drops 26 rows with missing descriptors across MP18 and MP21. The SchNet + DimeNet++ row is a retrospective feature ablation from this archive, so test-based selection of those blocks needs an independent holdout. [All AoI runs and ablations](results/RESULTS.md) · [Machine-readable summary](results/summary.json) · [Paper Table II](https://doi.org/10.1103/pbrg-x848)

<details>
<summary>Layered intercalation compounds (LIC) and paper reference values</summary>

Formation energy test RMSE in eV/atom. The local archive uses the released GNN embeddings. The rightmost columns are reference values from the paper and the end-to-end CGCNN was evaluated by the paper’s authors.

| Holdout | Archived test rows | Archived RBF SVR | Archived Ridge | Paper RBF SVR | Paper end-to-end CGCNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 1,804 | 0.055 | 0.081 | 0.055 | 0.063 |
| Whole host groups | 1,776 | 0.112 | 0.153 | 0.099 | 0.120 |
| Outside [−1.7, 0.1] | 2,035 | 0.198 | 0.190 | 0.205 | 0.378 |
| Whole hosts touched by values outside [−2.6, 0.4] | 2,688 | 0.216 | 0.624 | 0.199 | 0.308 |

![Archived LIC parity plots for the four holdout designs using three frozen GNN feature blocks and RBF SVR.](results/figures/lic_parity_svr.png)

These are four different test sets. To compare models, read across a row and inspect test membership, especially for the group-based splits. [LIC result tables and per-run settings](results/RESULTS.md) · [Paper](https://doi.org/10.1103/pbrg-x848)

</details>

The repository includes **79 historical experiment records** with summaries and prediction arrays. They include headline runs, feature and regressor ablations, threshold scans, and Fermi-energy runs. The archive mixes search grids, and six RBF SVR records lack an explicit grid label. Fresh runs default to fold-specific preprocessing, so their hyperparameters, CV scores, and test predictions can differ from the archive. [Archive files](results/runs/) · [Historical protocol](#historical-protocol)

## Install and run

From a Git checkout, use Python 3.9 or later for `dgtl`. Python 3.12 is a practical starting point for the optional extensions. The core workflow uses NumPy, pandas, SciPy, scikit-learn, and Matplotlib. The benchmark download requires Bash, Git, and `sha256sum` or `shasum`, with about 200 MiB of space for the installed data.

```bash
git clone https://github.com/FelixJiashengFu/decoupled-gtl.git
cd decoupled-gtl
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m dgtl info
python -m pytest -q
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Run the data fetch with Git Bash or WSL. The `dgtl` console command is equivalent to `python -m dgtl` inside the environment.

### Inspect and fit a real split

```bash
bash scripts/fetch_data.sh
python -m dgtl inspect --dataset lic --split target --lower -1.7 --upper 0.1
python -m dgtl run --dataset lic --split target --lower -1.7 --upper 0.1 \
  --regressor ridge --output work/lic-target --plot work/lic-target.png
```

`inspect` shows feature widths, pool and test sizes, validation fold sizes, the pool target range, and group overlap where the metadata supports it. `run` prints a JSON summary. With `--output`, it also stores a JSON record and compressed NumPy arrays. `--plot` writes the parity plot. Start with Ridge for a compact linear baseline, then compare RBF SVR with `--regressor svr --svr-grid fast` while keeping the split fixed.

```bash
# Change the feature blocks on the same temporal holdout.
python -m dgtl run --dataset aoi --split temporal --gnns schnet,dimenetpp \
  --regressor ridge --output work/aoi-pair
python -m dgtl run --dataset aoi --split temporal --features matminer \
  --regressor ridge --output work/aoi-descriptors
```

## Data sources and split design

| Dataset and target | Available features | Rows | Target unit |
| --- | --- | ---: | --- |
| LIC formation energy (`eform`) | Three released GNN blocks | 9,024 | eV/atom |
| LIC Fermi energy (`efermi`) | Three released GNN blocks | 9,004 | eV |
| AoI formation energy (`eform`) | Three released GNN blocks | 7,800 | eV/atom |
| AoI formation energy (`eform`) | 273 Matminer descriptors from the source table | 7,774 | eV/atom |
| Custom CSV and `.npy` blocks | Finite numeric feature blocks in CSV row order | Input-dependent | Specify `--unit` |

LIC derives formation energy per atom by dividing the source energy per formula unit by the host atom count plus one intercalant atom. Fermi energy uses the source values in eV after excluding the 20 missing targets. The released embedding dimensions are 512 (CGCNN), 1,024 (SchNet), and 768 (DimeNet++). Built-in data loading uses the upstream sort keys to align each block to the table. AoI `temporal` preserves the published MP18 / MP21 membership. The GNN cohort has disjoint material IDs across releases, with 371 shared formula names. [LIC dataset paper](https://doi.org/10.1038/s41597-024-04008-2) · [AoI dataset paper](https://doi.org/10.1038/s41524-023-01012-9) · [Pinned upstream data notice](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/blob/b5a0ce65774c1a41918ea764f5f01bd8fbde0834/NOTICE)

`bash scripts/fetch_data.sh work/data` puts the data elsewhere. Pass `--data-dir work/data` to the CLI in that case. The script uses the pinned authors’ revision and checks 14 data files against the manifest. A repeated fetch can verify existing data offline. [SHA-256 manifest](scripts/benchmark-data.sha256)

| `--split` | Test membership | Typical use and required inputs |
| --- | --- | --- |
| `random` | One fold of a seeded shuffled row partition | Interpolation reference. Check for related structures across the partition. |
| `group` | One group-fold of complete groups | Hold out hosts, elemental systems, families, or repeated measurements together. For custom data, provide `--group COLUMN`. |
| `target` | Rows strictly below `--lower` or above `--upper` | Stress-test known property tails. Supply one or both bounds. Equality stays in the pool. |
| `target_group` | Every row of any group with an out-of-bound target | Combine target shift and group holdout. Supply a bound and group metadata. Some held-out rows can still be inside the target range. |
| `temporal` | Rows from `MP21`, with `MP18` as the pool | Use the AoI release split or provide a compatible `dataset` column. |
| `nelements` | Rows above the allowed element count | Train on simpler compositions. Uses a `nelements` column and `--max-train-elements` (default 2). |

The default is four validation folds inside the training pool. `--n-folds` changes that count, and `--test-frac-folds` changes the number of candidate test folds for `random` or `group`. Group-based tests also group the validation folds. Before long runs, check that the pool and test set contain enough rows and distinct groups. Use `--seed` for the seeded row splits and record it with your results. A split defined by target labels is a retrospective evaluation design. To estimate performance for unlabeled future structures, design the holdout around information available at deployment, such as release date or chemical family.

## Use your own crystal features

Create a CSV with one finite numeric target per row. An optional group column should contain stable identifiers for the structures you want to keep together. For each feature source, provide a numeric `.npy` array of shape `(CSV rows, features)` in exactly the same order. Keep a stable material ID in the table and check the order when exporting features. The downstream CLI accepts the arrays independently of the model that produced them. [Optional crystal graph extraction guide](docs/EXTRACTION.md)

This small synthetic example checks the workflow without downloading scientific data. The data and errors in this example are for testing the CLI.

```bash
python - <<'PY'
from pathlib import Path

import numpy as np
import pandas as pd

out = Path("work/example")
out.mkdir(parents=True, exist_ok=True)
x = np.linspace(0, 3, 40)
pd.DataFrame({
    "material_id": [f"example-{i:02d}" for i in range(len(x))],
    "host": [f"host-{i // 4}" for i in range(len(x))],
    "band_gap": 0.6 + 1.1 * x + 0.1 * np.sin(x) + 0.01 * np.cos(4 * x),
}).to_csv(out / "materials.csv", index=False)
np.save(out / "features.npy", np.column_stack((x, np.sin(x))))
PY
python -m dgtl inspect --dataset custom --csv work/example/materials.csv \
  --target band_gap --unit eV --group host --embeddings work/example/features.npy \
  --split target_group --upper 3
python -m dgtl run --dataset custom --csv work/example/materials.csv \
  --target band_gap --unit eV --group host --embeddings work/example/features.npy \
  --split target_group --upper 3 --regressor ridge \
  --output work/example/ridge --plot work/example/ridge.png
```

When using external frozen models, record the checkpoint identifier or hash, extraction settings, pooling rule, and feature order. Compare feature families on the same test IDs. For a foundation-model experiment, document possible exposure to the evaluation materials during pretraining. The downstream holdout constrains regression and hyperparameter selection.

## Reproduce runs and read the outputs

```bash
python -m dgtl suite main --list
python -m dgtl suite main --data-dir data --out-dir work/runs --svr-grid fast
python -m dgtl report --runs work/runs --out work/report
```

`main` lists 12 headline downstream configurations. `full` lists 79 configurations and adds feature combinations, other regressors, threshold scans, and LIC Fermi-energy runs. Use `--only aoi/eform/temporal` to select matching experiment keys. Set `--jobs` conservatively. Each process may hold large Gram and kernel matrices, and numerical libraries can also use multiple threads. `--svr-grid fast` checks the workflow, while `paper` uses the larger configured RBF grid. Completed matching runs can be reused after verifying their recorded input and prediction digests. A different configuration with the same experiment key requires a fresh output directory or `--force`. Use a fresh `--out-dir` when comparing protocols side by side.

| Output | What to use it for |
| --- | --- |
| `PREFIX.json` | Target, split, feature settings, selected hyperparameters, metrics, input and prediction digests, and runtime package versions. |
| `PREFIX.npz` | Test and out-of-fold (OOF) labels and predictions. Fresh runs include `test_index`, `oof_index` and `fold`, with `-1` for test rows in `fold`. Join positional indices to the loaded dataset. Use `material_id` when comparing fresh AoI runs across descriptors. |
| Parity plot | Compare true and predicted values against the $`y = x`$ line. A shaded band shows the pool target range. |
| `RESULTS.md`, `summary.json`, `figures/` | Compare runs and read the aggregated values in a script. |

Compare `test_inside` and `test_outside` alongside the overall metrics and their row counts. Membership uses the *observed* minimum and maximum target of the whole training pool, which can differ from the requested split bounds. Undefined statistics, such as $`R^2`$ on a constant target or the outside slope with insufficient variation, carry no numerical interpretation. The reliability diagnostics in RBF SVR and Ridge are model-specific scores. Their relationship to error is evaluated post hoc with labels, and the scores need independent calibration before use as acceptance thresholds.

### Compare the current and historical protocols

These two fresh runs used the same AoI split, all three GNN blocks and Ridge on Python 3.12.14 with `dgtl_core` 0.2.0. Each selected `alpha=0.05` and evaluated 5,539 test rows, including 479 outside the training range.

| Preprocessing | OOF RMSE | Test RMSE | Outside RMSE |
| --- | ---: | ---: | ---: |
| `fold` (default) | 0.086744 | 0.271025 | 0.825988 |
| `pool` (historical) | 0.086496 | 0.269015 | 0.818238 |

All errors are in eV/atom. The `pool` test and outside RMSE match the archived Ridge record at the precision shown. [Historical Ridge record](results/runs/aoi__eform__temporal__ridge__all.json)

```bash
for mode in fold pool; do
  python -m dgtl run --dataset aoi --split temporal --regressor ridge \
    --preprocessing "$mode" --output "work/aoi-ridge-$mode"
done
```

### Historical protocol

Fresh runs use `--preprocessing fold`. For each validation fold, feature scaling and target normalization are fit on that fold’s training rows. CV comparisons and reported metrics use the target’s original unit. After model selection, individual fold models predict the held-out test set and their predictions are averaged. `--local-ridge-refit-pool` uses a single full-pool Local Ridge fit for the final test prediction.

The archive predates fold-specific preprocessing. Use `--preprocessing pool` to fit transforms on the entire non-test pool, including the downstream validation rows, as in the historical implementation. These preprocessing statistics exclude held-out test rows. Historical scores also depend on split membership, CV reduction, and SVR grid. `--cv-agg pooled` uses the RMSE across all OOF errors. `--cv-agg fold_weighted` takes the size-weighted mean of each fold’s RMSE. The archived Fermi-energy threshold runs use local quantile choices, and the two energy targets have different units. [Archived metrics and configurations](results/RESULTS.md) · [Math and CV details](docs/MATH_AND_PHYSICS.md) · [Paper-to-code audit](docs/ARCHITECTURE.md)

## How the implementation fits together

```mermaid
flowchart LR
    A["Benchmark tables and released features<br/>or custom CSV and NumPy arrays"] --> B["Load and validate<br/>Align features and targets"]
    B --> C["Choose holdout<br/>Assign validation folds in the pool"]
    C --> D["Fit transforms and select regressor<br/>Ridge, SVR, Local Ridge, MLP"]
    D --> E["Predict holdout and aggregate folds"]
    E --> F["Metrics, prediction arrays and figures"]
    G["Optional Rust kernels"] -.-> D
    G -.-> E
```

| Component | Where to start |
| --- | --- |
| Load targets and embeddings, define splits | [`dgtl/data.py`](dgtl/data.py) · [`dgtl/splits.py`](dgtl/splits.py) |
| Preprocess, tune, predict, score | [`dgtl/pipeline.py`](dgtl/pipeline.py) · [`dgtl/regressors.py`](dgtl/regressors.py) |
| CLI, experiment suites, reporting | [`dgtl/cli.py`](dgtl/cli.py) · [`dgtl/experiments.py`](dgtl/experiments.py) · [`dgtl/report.py`](dgtl/report.py) |
| Optional graph extraction and Rust backend | [`dgtl/extract/`](dgtl/extract/) · [`crates/`](crates/) · [`dgtl/_backend.py`](dgtl/_backend.py) |
| Derivations, source audit, explorer | [Mathematical foundations](docs/MATH_AND_PHYSICS.md) · [Architecture and paper audit](docs/ARCHITECTURE.md) · [Interactive HTML source](docs/architecture.html) |

The core regressors are Ridge, RBF/linear/polynomial SVR, and Local Ridge. `mlp` uses scikit-learn’s ReLU model. `mlp_softplus` uses a NumPy Softplus network with AdamW and an internal early-stopping split. The published-data workflow starts from released arrays. The optional CPU extractor loaded all three legacy OC20 checkpoints in the 10 December 2026 check. On ten sampled crystals, fresh SchNet and DimeNet++ embeddings had maximum relative L2 errors of roughly $`7 \times 10^{-6}`$ and $`3 \times 10^{-5}`$ against the released arrays. CGCNN reached 0.51, so use the released arrays for reproducing the published-feature experiments. [Extraction guide](docs/EXTRACTION.md)

## Optional Rust acceleration

Use Python 3.10 or later and a Rust toolchain compatible with the workspace (declared MSRV 1.85). Build the extension in the active environment, then inspect the backend name.

```bash
python -m pip install "maturin>=1.7,<2"
maturin develop --release --locked -m crates/dgtl-py/Cargo.toml
python -m dgtl info
cargo test --locked -p dgtl-core --release
python -m pytest -q
python scripts/verify_math.py
python benchmarks/run_benchmarks.py --out work/benchmarks.json
```

Set `DGTL_DISABLE_RUST=1` to choose the NumPy path for comparison. The optional extension uses PyO3 and Rayon for numerical hot spots, including Local Ridge, kernel evaluation, Ridge path scoring, and graph triplets. The scikit-learn SVR optimization still runs through libsvm.

| Synthetic workload | Archived Windows (NumPy → Rust) | Fresh Linux (NumPy → Rust) |
| --- | ---: | ---: |
| Local Ridge prediction, 1,800 queries and 120 neighbors | 13.48 s → 13.0 ms | 858 ms → 310 ms |
| Local Ridge CV, 1,200 rows and 512 features | 232.09 s → 562 ms | 9.91 s → 10.50 s |
| Ridge CV, 201 regularization strengths | 354 ms → 329 ms | 201 ms → 202 ms |
| RBF SVR end to end, `medium` grid | 261 ms → 273 ms | 433 ms → 443 ms |

The columns are interleaved medians from separate environments. The archive used Windows on AMD64 with 32 reported logical CPUs. The fresh benchmark used Linux on AMD EPYC with a four-vCPU quota, two OpenBLAS threads, two Rayon threads, and the current fold preprocessing. On Linux, the isolated Local Ridge kernel ran 2.77× faster, while the full CV trial was slightly slower with Rust. The maximum difference across recorded parity checks was $`9.59 \times 10^{-14}`$. Runtime depends on the workload, numerical libraries, compiler, and thread counts. [Historical Windows JSON](benchmarks/results.json) · [Fresh Linux JSON](benchmarks/results-linux-fold.json) · [Benchmark runner](benchmarks/run_benchmarks.py)

### Troubleshooting

| Symptom | Where to look |
| --- | --- |
| Missing data or embeddings | Run the fetch script, then check that `--data-dir` points to the directory containing `lic/` and `aoi/`. |
| CSV and feature row counts differ | Export both from the same ordered material list. Verify that filters, missing rows, or a sort were applied to both. |
| Empty test set or too few groups | Start with `inspect`. Recheck the target units and bounds or choose enough distinct groups for your fold count. |
| `info` still shows NumPy | Build `dgtl_core` into the same environment as `python`, then check `DGTL_DISABLE_RUST`. |
| Suite runs out of memory | Reduce `--jobs` and start with one configuration. Limit BLAS and Rayon threads when multiple workers compete. |
| Recently computed values differ from the published report | Compare preprocessing mode, input revision, split membership, feature blocks, grid, and CV reduction. Check whether the reference is an archived run or a number from the paper. |

## Research sources, citation and license

This is an independent downstream implementation and audit of Sugiura and Mizoguchi’s *Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning*, published on **24 November 2026** in **PRX Intelligence 1(2), 023019**. The upstream code, published paper, supplementary material, and the preprint provide the reference for the method. The architecture audit records protocol differences and links the main equations to the implementation. [Journal article](https://doi.org/10.1103/pbrg-x848) · [Rev. 4 supplement](https://journals.aps.org/prxintelligence/supplemental/10.1103/pbrg-x848/Manuscript_Supplementary_TSugiura-Final_rev4.pdf) · [arXiv v1](https://arxiv.org/abs/2602.18054v1) · [Authors’ implementation](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning) · [Repository audit](docs/ARCHITECTURE.md)

The research guide records the source check on 10 December 2026 and connects the paper to related evaluation protocols. Use MatUQ for examples of uncertainty evaluation under structural shift and Matbench Discovery for a stability-screening benchmark. [Research guide and related work](docs/RESEARCH.md)

```bibtex
@article{sugiura2026decoupled,
  title   = {Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning},
  author  = {Sugiura, Tasuku and Mizoguchi, Teruyasu},
  journal = {PRX Intelligence},
  volume  = {1},
  number  = {2},
  pages   = {023019},
  year    = {2026},
  doi     = {10.1103/pbrg-x848}
}
```

Cite the paper, the dataset(s), and the repository commit used for your run. Code in this repository is MIT-licensed. The authors’ data notice covers their tables and released embeddings under CC BY 4.0. Preserve data attribution when sharing derived results. [MIT license](LICENSE) · [Data and third-party attribution](NOTICE) · [LIC data record](https://doi.org/10.6084/m9.figshare.26885734.v1) · [AoI data record](https://zenodo.org/records/7659267)
