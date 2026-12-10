# Research evidence and evaluation boundaries · 研究依据与评估边界

**核对日期 2026-12-10。** 论文公布的基线、仓库保留的历史实验、按当前默认配置重新运行的结果，各有独立的依据。引用误差时请同时注明数据集、目标及单位、划分、样本数和运行协议。查看本页的公开来源及 [历史结果](../results/RESULTS.md)，或用 [架构说明](ARCHITECTURE.md) 对照代码。

## Publication and data provenance

| Source | What it establishes |
| --- | --- |
| [APS version of record](https://doi.org/10.1103/pbrg-x848) · [Crossref record](https://api.crossref.org/works/10.1103/pbrg-x848) | Tasuku Sugiura and Teruyasu Mizoguchi, *PRX Intelligence* **1**(2), 023019, published 24 November 2026 under CC BY 4.0. Table I covers LIC formation energy. Table II covers AoI temporal formation energy. |
| [Preprint v1](https://arxiv.org/abs/2602.18054v1) · [arXiv submission history](https://arxiv.org/abs/2602.18054) | The arXiv history listed one submission, dated 20 February 2026, at the date of this check. Use the APS version for final table and figure numbers. |
| [APS Supplemental Material rev4](https://journals.aps.org/prxintelligence/supplemental/10.1103/pbrg-x848/Manuscript_Supplementary_TSugiura-Final_rev4.pdf) | Figures S1–S24 and Table S1. Table S1 and paper Sec. III.G agree on LIC property-extrapolation SVR RMSE of 1.269 eV. Fig. S22 reports 1.270 eV. Figure S23 supplies the published Fermi Ridge RMSE values. |
| [Authors’ released code and data](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/tree/b5a0ce65774c1a41918ea764f5f01bd8fbde0834) · [Upstream licensing](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/blob/b5a0ce65774c1a41918ea764f5f01bd8fbde0834/NOTICE) | Upstream `main` pointed to commit `b5a0ce6` (17 October 2026). The documented scope is formation-energy regression. The paper refers readers to the corresponding author for additional material including the Fermi-energy analysis. Upstream specifies CC BY 4.0 for its distributed CSVs and precomputed embeddings. |
| [Original LIC data paper](https://doi.org/10.1038/s41597-024-04008-2) · [LIC dataset](https://doi.org/10.6084/m9.figshare.26885734.v1) · [AoI benchmark paper](https://doi.org/10.1038/s41524-023-01012-9) · [AoI dataset and scripts](https://zenodo.org/records/7659267) | Original layered-compound data and the original MP18→MP21 alloy benchmark. Table II transcribes four values under “Previous study.” The surrounding text cites the AoI benchmark in Ref. [23], while the printed table label points to Ref. [21]. |

## How to read the archived results

- **Formation energy.** Archived AoI 3-GNN + RBF-SVR on 5,539 test alloys gives 0.296 eV/atom overall and 0.881 eV/atom for the 479 alloys whose DFT targets exceed the non-test upper bound. The cited paper’s corresponding end-to-end CGCNN gives 0.876 and 2.778 eV/atom. The 68.3% relative reduction applies to that outside-range RMSE comparison. Published CGCNN, ALIGNN and forest values in the report come from the paper. [Run metrics](../results/summary.json) · [Paper Table II](https://doi.org/10.1103/pbrg-x848)
- **Cohort sizes.** Matminer descriptors exclude 26 rows with missing values, leaving 2,259 pool rows, 5,515 test rows and 475 outside-range test rows. The GNN input includes those 26 rows. Claims about paired prediction errors require predictions evaluated on the same material IDs. [Paper Sec. IV.B](https://doi.org/10.1103/pbrg-x848) · [Run metrics](../results/summary.json)
- **Model and feature ablations.** SchNet + DimeNet++ with RBF-SVR gives 0.209 eV/atom overall and 0.578 eV/atom outside the range on archived AoI, while all three embeddings give 0.296 and 0.881. On LIC coupled extrapolation the all-three model gives lower total RMSE than that pair, 0.216 against 0.283 eV/atom. The AoI ordering is evidence for that dataset and protocol. Use training-only or inner validation for model selection, and an untouched test cohort to evaluate the decision. [Ablation table](../results/RESULTS.md)
- **Fermi energy and threshold sweeps.** The historical LIC Fermi experiment is an independent evaluation with `q05/q95` target cuts and `q01/q99` coupled cuts. Its RMSE is in eV. The publication uses the same broad regimes, and the supplemental captions do not specify numerical Fermi cuts. For formation-energy sensitivity, the repository uses AoI upper cuts 0.5 and 1.0 eV/atom. Paper Figure S11 uses 1.0 and 2.5 eV/atom. A threshold change changes the test population, so consider RMSE and count together. [Archive](../results/RESULTS.md) · [Supplement](https://journals.aps.org/prxintelligence/supplemental/10.1103/pbrg-x848/Manuscript_Supplementary_TSugiura-Final_rev4.pdf)
- **Reliability diagnostics.** The archived AoI SVR diagnostic has Pearson 0.822 and Spearman 0.566 against absolute test error. On LIC coupled Ridge the corresponding values are 0.936 and 0.303. The scores are dimensionless, vary by protocol and are evaluated retrospectively against known DFT values. To use a score for screening, measure performance at retained coverage and select a threshold on separate deployment-like calibration data. [Diagnostic plot and values](../results/RESULTS.md)
- **Runtime.** Archived Rust timings are synthetic workloads measured on a single Windows machine reporting 32 logical CPUs. LocalRidge records 1,034.6× for the isolated prediction kernel and 412.6× for that benchmark’s complete CV operation. Whole-run Ridge reports 1.08× and RBF-SVR 0.95×. The largest recorded absolute Python/Rust prediction difference is `1.24e-12`. A new Linux run on 10 December 2026 with two BLAS/Rayon threads each measures 2.77× on the LocalRidge kernel and 0.94× for its full fold-preprocessed CV operation. Runtime varies with workload, numerical libraries, thread counts, and hardware. [Windows archive](../benchmarks/results.json) · [Linux run](../benchmarks/results-linux-fold.json) · [Benchmark script](../benchmarks/run_benchmarks.py)

### Match the preprocessing protocol before comparing runs

Archived benchmark preprocessing fits feature MinMax and target standardization on the non-test pool. Validation rows contribute to those statistics. Current runs default to `--preprocessing fold`, which fits both transformations on the training portion of each fold and compares prediction errors in original target units. `--preprocessing pool` selects the historical preprocessing. To compare with the authors’ release, use `--cv-agg fold_weighted` for its sample-weighted averaging of fold RMSE. The archive contains mixed SVR grid metadata, and the paper’s original cuML solver and release-specific splitting can still yield different results. [Archived metrics](../results/summary.json) · [Upstream tuning implementation](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/blob/b5a0ce65774c1a41918ea764f5f01bd8fbde0834/src/dtl/training.py)

The archive contains 79 per-run JSON/NPZ pairs. Each NPZ has `y_oof`, `pred_oof`, `y_test` and `pred_test`. When available, `diag_score` is aligned with test rows. This reproduces the headline error from predictions without downloading the feature matrix or retraining:

```bash
python - <<'PY'
import json
from pathlib import Path

import numpy as np

stem = Path("results/runs/aoi__eform__temporal__svr__all")
metrics = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
lo, hi = metrics["train_range"]
with np.load(stem.with_suffix(".npz"), allow_pickle=False) as run:
    y = run["y_test"]
    outside = (y < lo) | (y > hi)
    err = run["pred_test"] - y
    print(f"All {len(y):,}: {np.sqrt(np.mean(err**2)):.3f} eV/atom")
    print(f"Outside {outside.sum():,}: {np.sqrt(np.mean(err[outside]**2)):.3f} eV/atom")
PY
```

`All 5,539: 0.296 eV/atom` and `Outside 479: 0.881 eV/atom` are the archived reference outputs.

## Related evaluation resources

| Question | Resource and scope |
| --- | --- |
| How do uncertainty estimates change under a structural distribution shift? | Tan et al., *npj Computational Materials* **12**, 418 (2026), introduce MatUQ with structural SOAP-LOCO partitions and compare UQ strategies. This is a separate protocol and a reference for designing calibration experiments. [Paper](https://doi.org/10.1038/s41524-026-02272-x) · [Code](https://github.com/researchdev7/MatUQ) |
| How can we identify shifts in chemistry or structure size? | Li et al., *Communications Materials* **6**, 9 (2025), test unseen chemistry and length-scale generalization. Their holdouts illustrate alternative definitions of OOD beyond the target interval. [Paper](https://doi.org/10.1038/s43246-024-00731-w) · [Code](https://github.com/mathsphy/probing-ood) |
| How can we evaluate candidate selection for crystal stability? | Riebesell et al., *Nature Machine Intelligence* **7**, 836–847 (2025), define the Matbench Discovery task around DFT-reference hull stability. Its discovery metrics answer a different question from formation-energy regression RMSE on the AoI split. [Paper](https://doi.org/10.1038/s42256-025-01055-1) · [Benchmark](https://github.com/janosh/matbench-discovery) |
