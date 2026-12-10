# 系统架构、源码审计与论文精读 · Architecture, Upstream Audit & Paper Errata (`decoupled-gtl`)

> **中英对照架构专章 · Bilingual Architecture Monograph** — 按模块、按张量维、按论文方程梳理 `decoupled-gtl`（`dgtl` + Rust `dgtl_core`），对照作者官方仓库 [`nmdl-mizo/decoupled-gnn-transfer-learning`](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning) 与正式发表版论文（T. Sugiura & T. Mizoguchi, *PRX Intelligence* **1**, 023019, 2026 年 11 月 24 日；[doi:10.1103/pbrg-x848](https://doi.org/10.1103/pbrg-x848)）及补充材料 `rev4`。

**导航 · Navigation**: [English README](../README.md) · [简体中文 README](../README.zh-CN.md) · [Math & Physics (EN)](MATH_AND_PHYSICS.md) · [数学原理 (ZH)](MATH_AND_PHYSICS.zh-CN.md) · [Interactive Diagram](architecture.html) · [Research Sources](RESEARCH.md)

---

## 目录 · Contents

1. [一页读懂论文 · Paper on One Page](#1-一页读懂论文--paper-on-one-page)
2. [论文 ↔ 代码对照 · Paper ↔ Code Traceability Map](#2-论文--代码对照--paper--code-traceability-map)
3. [仓库目录结构 · Repository Directory Layout](#3-仓库目录结构--repository-directory-layout)
4. [一次实验从头走到尾 · End-to-End Iteration Walkthrough](#4-一次实验从头走到尾--end-to-end-iteration-walkthrough)
5. [论文写的目标 vs 代码实际优化的目标 · Paper Objective vs Actual Code Objective](#5-论文写的目标-vs-代码实际优化的目标--paper-objective-vs-actual-code-objective)
6. [逐个组件拆解 · Component-by-Component Deep Dive](#6-逐个组件拆解--component-by-component-deep-dive)
7. [精读发现、上游审计与论文勘误 · Close-Reading Findings, Upstream Audit & Paper Errata](#7-精读发现上游审计与论文勘误--close-reading-findings-upstream-audit--paper-errata)

---

## 1. 一页读懂论文 · Paper on One Page

论文把材料性质预测拆成两步。先用在 OC20 S2EF 上预训练的 CGCNN、SchNet 和 DimeNet++ 提取固定结构向量。再用目标性质拟合 RBF-SVR 或 Ridge。仓库的 LIC 和 AoI 基准读取作者发布的 `512 + 1024 + 768 = 2304` 维嵌入。可选的晶体图构建与特征提取有独立入口。 [数据与研究依据](RESEARCH.md) · [特征提取](EXTRACTION.md)

**EN** · The paper compares frozen OC20 S2EF embeddings followed by a regression head with end-to-end fine-tuning. In Table II, three embeddings + RBF-SVR gives **0.881 eV/atom** outside the AoI MP18 target range, versus **2.778 eV/atom** for the published CGCNN baseline. Fermi energy uses the same LIC embeddings and a separate target and regression fit. [Paper](https://doi.org/10.1103/pbrg-x848) · [Protocol and sources](RESEARCH.md)

![Decoupled Pipeline Architecture](assets/architecture-pipeline.svg)

---

## 2. 论文 ↔ 代码对照 · Paper ↔ Code Traceability Map

| 论文章节与图表 · Paper Section / Table | 数学方法 · Method | `dgtl` 实现 · Implementation | Rust 加速 · Rust Kernel |
| :--- | :--- | :--- | :--- |
| Sec. II.A & IV.A, Fig. 1 | OC20 冻结 3-GNN 原子均值池化 (`2304-D`) | `dgtl/data.py`（已发布嵌入），`dgtl/extract/`（可选提取） | `triplets.rs::build_triplets` |
| Sec. II.B–E & IV.B, Fig. 2 | 4 种 LIC 划分（`139` 宿主组，合并 `C8Xabc/abcd`） | `dgtl/splits.py:make_split` | — |
| Sec. II.F & IV.B, Fig. 4, Table II | AoI 时间划分（MP18 `2,261` → MP21 `5,539`）与元素复杂度 | `dgtl/data.py:load_aoi`, `dgtl/splits.py` | — |
| Sec. IV.C | MinMax + 4 折 OOF 选参（RBF-SVR / Ridge） | `dgtl/pipeline.py:run`, `dgtl/regressors.py` | `kernels.rs`, `ridge_path.rs` |
| Sec. IV.C & Fig. S18 | 三层神经网络头 `(512, 128, 128)` Softplus + AdamW | `dgtl/regressors.py:MLPSoftplus` / `MLP` | — |
| Sec. IV.D & Figs. S14–S15 | 相似度局部 Ridge（双中心化局部 Gram + 300 样本/折调参） | `dgtl/regressors.py:LocalRidgeSession` | `local_ridge.rs` |
| Sec. III.F, IV.E & Figs. S19–S20 | 可靠性诊断 $`s_{\mathrm{SVR}} = 1 - K_{\max}`$、$`s_{\mathrm{Ridge}} = \max_j \lvert x_j w_j \rvert`$ | `dgtl/pipeline.py`, `dgtl/regressors.py` | `kernels.rs`, `ridge_path.rs` |
| Sec. III.G, Table S1 & Figs. S21–S24 | 第二性质验证：LIC 费米能（$`E_{\mathrm{fermi}}`$）外推 | `dgtl/data.py:load_lic(target="efermi")` | 同上 |

---

## 3. 仓库目录结构 · Repository Directory Layout

```text
decoupled-gtl/
├── Cargo.toml                     # Rust workspace (LTO fat, opt-level=3)
├── pyproject.toml                 # Pure-Python setuptools package (zero Rust required)
├── .github/workflows/ci.yml       # Ubuntu/macOS Rust+Python, no-Rust Windows/Linux, MathJax CI
├── crates/
│   ├── dgtl-core/src/             # Pure-Rust Rayon kernels (zero C/Fortran dependencies)
│   │   ├── lib.rs                 # Public API + Rust unit tests
│   │   ├── local_ridge.rs         # Per-query doubly centered Cholesky + Top-K neighbor search
│   │   ├── kernels.rs             # Single-pass fused RBF kernel + max_j K_ij diagnostic
│   │   ├── ridge_path.rs          # Parallel 201-alpha CV path sweep + max|x_j w_j| diagnostic
│   │   └── triplets.rs            # Periodic non-backtracking crystal triplet enumeration
│   └── dgtl-py/src/lib.rs         # PyO3 0.30 (abi3-py310) + numpy 0.30 bindings (`dgtl_core`)
├── dgtl/
│   ├── _backend.py                # Transparent Rust dispatch + DGTL_DISABLE_RUST=1 fallback
│   ├── cli.py                     # CLI: `dgtl inspect`, `run`, `suite`, `report`, `info`
│   ├── data.py                    # LIC (9,024), AoI (7,800, 273 matminer), custom CSV + .npy
│   ├── splits.py                  # 6 split modes + grouped CV fold construction
│   ├── regressors.py              # Ridge, KernelSVR, LocalRidge, MLP (ReLU), MLPSoftplus (AdamW)
│   ├── pipeline.py                # Fold/pool scaling, two CV objectives, fold ensemble, OOD metrics
│   ├── experiments.py             # 79-run suite and published reference metrics
│   ├── report.py                  # Generates results/RESULTS.md, parity grids & summary.json
│   └── extract/                   # Optional OC20 S2EF graph and encoder modules
├── benchmarks/
│   ├── run_benchmarks.py          # Interleaved Rust vs pure-Python kernel & e2e benchmarks
│   └── results.json               # Archived synthetic benchmarks on Windows, 32 logical CPUs
├── docs/
│   ├── ARCHITECTURE.md            # This bilingual architecture & audit monograph
│   ├── MATH_AND_PHYSICS.md/.zh-CN.md  # 9-chapter first-principles monographs
│   ├── architecture.html          # Interactive EN/ZH & dark/light HTML architecture explorer
│   ├── assets/                    # Bespoke SVGs (logo, hero-showcase EN/ZH, pipeline EN/ZH)
│   └── figures/                   # 4 figures generated from archived data and baselines
├── results/
│   ├── RESULTS.md & summary.json  # Aggregated 79-run report & metrics
│   └── runs/                      # 79 JSON + NPZ outputs (with Windows-safe `[lt0.5]`/`[lt1.0]` names)
├── scripts/
│   ├── fetch_data.sh              # Downloads the released CSVs and precomputed embeddings
│   ├── verify_math.py             # 24 standalone mathematical, physics & Rust parity checks
│   ├── generate_figures.py        # Reproduces all SVGs and 300-DPI PNG figures from real data
│   └── check_math.mjs             # Automated MathJax + width + table-pipe + link/anchor checker
└── tests/
    ├── test_core.py               # Regression, splitting, Jensen CV, refit_pool, Softplus MLP tests
    ├── test_rust_parity.py        # Numerical parity checks for Rust and NumPy kernels
    └── test_extract.py            # Cutoff, non-backtracking triplets, SE(3) & supercell invariances
```

---

## 4. 一次实验从头走到尾 · End-to-End Iteration Walkthrough

以历史归档中的 **AoI 时间外推 + 3GNN + RBF-SVR** 为例追踪张量与数据流（`n_pool = 2,261`, `n_test = 5,539`, `d = 2,304`）：

1. **对齐加载 (`dgtl/data.py`)**：读取 `AoI_with_timestamp.csv`，生成主键 `sort = 1..7800`，分别加载 `CGCNN` (`512`)、`schnet_mean` (`1024`)、`DimeNetPlusPlus_multi_mean` (`768`) 的 `.npy` 文件并沿第 1 维拼接为 `X ∈ R^(7800, 2304)`。
2. **先切测试集，再切验证折 (`dgtl/splits.py`)**：令 `dataset == "MP21"` 为 `test`（`5,539` 行，形成能延伸至 `4.416 eV/atom`），余下 `MP18`（`2,261` 行，范围 `[-1.090, 1.575]`）作 `pool`，再划分为 4 个交叉验证折。
3. **缩放 (`dgtl/pipeline.py`)**：历史实验在完整非测试池上拟合 `MinMaxScaler` 和目标标准化。当前默认 `--preprocessing fold`，每一折只用该折训练行拟合变换，对验证集与测试集应用同一个变换。测试特征可超出 `[0, 1]`。`--preprocessing pool` 可选择历史缩放协议。
4. **超参搜索 (`dgtl/regressors.py` + 可选 `dgtl_core`)**：各折会话建立所需的 Gram 或核矩阵，复用于各个候选值。按所选 `cv_agg` 汇总验证误差。归档 AoI 模型的参数为 `(C=100.0, ε=0.0)`，论文给出 20 点网格，部分归档运行记录了 6 点 `medium` 网格。
5. **集成预测与诊断**：将各折测试预测转换回原始量纲后取平均。归档 AoI 模型得到总体 RMSE `0.296`、范围外 RMSE `0.881`、范围外斜率 `0.655`。各折 `1 - K_max` 的均值与绝对误差的 Pearson 和 Spearman 相关分别为 `0.822` 和 `0.566`。 [归档与范围](RESEARCH.md)

---

## 5. 论文写的目标 vs 代码实际优化的目标 · Paper Objective vs Actual Code Objective

对照正式出版版、上游 `b5a0ce6` 与 `dgtl` 当前实现。 [研究依据](RESEARCH.md)

| 对比维度 · Aspect | 论文 / 官方代码 · Paper / Upstream `dtl` | `dgtl` 默认实现 · `dgtl` Default | 相关选项 · Option |
| :--- | :--- | :--- | :--- |
| **预处理** | 上游使用完整非测试池统计量 | 每一折独立拟合特征和目标的变换 | `--preprocessing pool` 使用上游同类缩放协议 |
| **交叉验证汇总指标** | `src/dtl/training.py` 最小化样本加权逐折平均 RMSE $`\frac{1}{N}\sum_k n_k \mathrm{RMSE}_k`$ | 最小化合并池 OOF RMSE $`\sqrt{\frac{1}{N}\sum_k n_k \mathrm{RMSE}_k^2}`$（由 Jensen 不等式，$`\ge`$ 上者） | `--cv-agg fold_weighted` 复现上游公式 |
| **LocalRidge 测试推理** | Sec. IV D 明确用**全部非测试池**作为参考集重拟合后预测测试集 | 默认取 4 个 3/4 池验证折模型的预测均值 | `--local-ridge-refit-pool` 使用全池参考行 |
| **MLP 第二阶段头** | Sec. IV A/C 使用 `(512,128,128)` + **Softplus** + AdamW (`lr=1e-4`, 降 LR/早停) | 原仓库仅含 scikit-learn ReLU `MLPRegressor` (`mlp`) | `mlp_softplus` 使用 Softplus 和 AdamW |
| **SVR 求解器** | GPU 上的 `cuML` (`cuml.svm.SVR`) | CPU 上的 `libsvm`（通过预计算核避免重复矩阵求算） | 使用不同的求解器和收敛条件可产生数值差异 |
| **线性/多项式 SVR 上限** | 未在官方仓库包含无界核 | `svr_linear` / `svr_poly` 设 `max_iter=500_000` 限制拟合工作量 | 可在 `KernelSVR(..., max_iter=-1)` 调整 |

---

## 6. 逐个组件拆解 · Component-by-Component Deep Dive

- **`crates/dgtl-core` & `crates/dgtl-py`**：纯 Rust + `rayon` + `PyO3 0.30` (`abi3-py310`) + `numpy 0.30`，零 C/Fortran 依赖。下列数值来自 Windows 合成负载归档。Linux 复测的隔离内核与全流程用时及环境见 [性能数据](../benchmarks/results-linux-fold.json)。
  1. `local_ridge_predict`：每个查询独立复用线程本地缓存构建双中心化局部 Gram $`\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}`$ 并用原地 Cholesky $`\mathbf{L}\mathbf{L}^\top`$ 求解（遇近奇异阵自动回退部分主元高斯消元），归档的 1,800 查询合成样例从 `13,477 ms` 压至 `13.0 ms`（**1,034.6×**，误差 `5.27e-16`）。
  2. `topk_neighbors_from_gram`：零额外大距离矩阵分配，以 `select_nth_unstable_by` + 确定性 `(dist, idx)` 排序取前 $`k`$ 个近邻（**18.7×**，零索引偏差）。
  3. `fused_rbf_from_gram`：单次并行遍历同时写出 `K_ij` 与行最大值 `max_j K_ij`（**10.5×**，归档样例的最大绝对差 `0.00`）。
  4. `ridge_path_cv_rmse` & `ridge_max_contrib`：201 个 $`\alpha`$ 网格并行清扫（**13.4×**，`8.88e-16`）与诊断最大值扫描（**16.0×**，归档样例的最大绝对差 `0.00`）。
  5. `build_triplets`：确定性 CSR 邻接表与非回溯三元组角度构建（**5.1×**，归档样例的最大绝对差 `0.00`）。
- **`dgtl/_backend.py`**：按运行时开关（`DGTL_DISABLE_RUST=1` 或未编译 `dgtl_core`）自动回退至纯 NumPy，基础功能通过 `python -m pip install -e .` 安装。
- **Windows NTFS 跨平台文件名修复**：原主分支在 `results/runs/` 下存在 4 个带 `<` 字符的文件名（`aoi__eform__target[<0.5]...` 与 `[<1.0]...`），导致 Windows 下 `git clone` 检出报错 `invalid path`。本分支在不改动任何字节内容的前提下将其无损重命名为 `[lt0.5]` / `[lt1.0]`，并在 `dgtl/experiments.py` 新增 `_run_stem()` 统一转义输出文件名，同时保留 `summary.json` 内的 `aoi/eform/target[<0.5]/svr/all` 键名完全不变。

---

## 7. 精读发现、上游审计与论文勘误 · Close-Reading Findings, Upstream Audit & Paper Errata

### 7.1 研究动态核查（2026 年 12 月 10 日）

[研究依据](RESEARCH.md) 记录 APS 正式版、Crossref、arXiv 版本与上游 `b5a0ce6` 检查结果。`rev4` 新增至图 S1–S24 与表 S1。公开上游脚本覆盖形成能。费米能分析所需额外材料的获取方式见正式版 Data Availability。

### 7.2 论文正文与补充材料 `rev4` 勘误表 · Errata Found in Published Paper & Supplemental `rev4`

| 位置 · Location | 原文 · Published Text | 本仓库解读 · Repository Interpretation |
| :--- | :--- | :--- |
| 正式版 Sec. IV.D（p. 13） | 相似度局部 Ridge 方法引用 `[33]`（即作者自己的补充材料） | 应引用文献 `[34]`（S. Lee *et al.*, *Mach. Learn. Sci. Technol.* **6**, 035052, 2025） |
| 正式版 Table II 表头（p. 7） | 既往方法标注为 `"Previous study [21]"`（Gibson *et al.*, 2022） | 实际对比数据源自 AoI 时间外推基准文献 `[23]`（K. Li *et al.*, *npj Comput. Mater.* **9**, 55, 2023） |
| 补充材料 `rev4` Fig. S22 图注 | 费米能性质外推 `3GNNs+SVR` 测试 RMSE 写为 `1.270 eV` | 正式版正文 Sec. III.G 与补充表 S1 均报告为 `1.269 eV` |
| 补充材料 `rev4` Figs. S23–S24 图注 | 文内交叉引用保留了扩充前编号 `Supplementary Fig. 8 / 6 / 8-9` | 在 `rev4`（24 图体系）中对应 `Fig. S22`、`Fig. S8` 与 `Figs. S22–S23` |

### 7.3 79 组实测实验关键发现 · Key Empirical Discoveries

1. **AoI 上去除 CGCNN 更优**：在 AoI 时间外推上，`SchNet+DimeNet++` 总体 RMSE 从 `0.296` 降至 **`0.209 eV/atom`**，范围外 RMSE 从 `0.881` 降至 **`0.578 eV/atom`**，且验证集 OOF RMSE 同步从 `0.076` 降至 `0.059`。同一批运行的测试结果已经揭示，新的模型选择结论需要独立评估。
2. **范围外斜率定量揭示低估**：即使 `3GNN+SVR` 将 AoI 范围外 RMSE 较端到端 CGCNN（`2.778`）大幅削减 68.3% 至 `0.881`，其范围外斜率仍为 `0.655`（`SchNet+DimeNet++` 达 `0.763`，`Matminer+SVR` 仅 `0.10`）。
3. **无界核的“性能–稳定性”权衡**：`Poly-3 SVR` 在 AoI 范围外斜率高达 `1.44`（OOD RMSE `0.578`），但与 `Ridge`、`Linear-SVR` 一样在 LIC 耦合换宿主场景下严重失稳（`0.476` / `0.624` / `0.770`）；`RBF-SVR`（`0.216`）、`LocalRidge`（`0.276`）和 ReLU `MLP`（`0.279`）在这组实验中的 LIC 耦合误差较低。
