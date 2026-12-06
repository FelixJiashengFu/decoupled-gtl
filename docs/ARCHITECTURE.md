# 系统架构、源码审计与论文精读 · Architecture, Upstream Audit & Paper Errata (`decoupled-gtl`)

> **中英对照架构专章 · Bilingual Architecture Monograph** — 按模块、按张量维、按论文方程梳理 `decoupled-gtl`（`dgtl` + Rust `dgtl_core`），对照作者官方仓库 [`nmdl-mizo/decoupled-gnn-transfer-learning`](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning) 与正式发表版论文（T. Sugiura & T. Mizoguchi, *PRX Intelligence* **1**, 023019, 2026 年 11 月 24 日；[doi:10.1103/pbrg-x848](https://doi.org/10.1103/pbrg-x848)）及补充材料 `rev4`。

**导航 · Navigation**: [English README](../README.md) · [简体中文 README](../README.zh-CN.md) · [Math & Physics (EN)](MATH_AND_PHYSICS.md) · [数学原理 (ZH)](MATH_AND_PHYSICS.zh-CN.md) · [Interactive Diagram](architecture.html)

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

传统端到端微调 GNN 在预测**训练分布之外**的新晶体性质时会发生结构特征与目标分布的强耦合：表示向量被压缩至训练集均值附近，导致在未见过的高能/低能相上预测坍缩（AoI MP21 范围外 RMSE 高达 `2.778 eV/atom`）。Sugiura 与 Mizoguchi（*PRX Intelligence* **1**, 023019, 2026）提出将**表示提取**与**性质拟合**彻底解耦：

1. **阶段一（冻结表示）**：使用在大规模小分子吸附数据集 OC20 上预训练好的三个互补图神经网络（CGCNN 512 维 + SchNet 1024 维 + DimeNet++ 768 维），不微调任何权重，提取周期性晶体的原子均值池化向量并拼接为 `2304` 维结构嵌入；
2. **阶段二（简单回归）**：严格在非测试训练池上做 MinMax 缩放与目标值 $`z`$-标准化，再以轻量回归器（RBF-SVR 或 Ridge）作 4 折交叉验证选参并集成预测，在 AoI 时间外推区域实现 **68.3% 误差下降**（`0.881` vs `2.778 eV/atom`），并在无额外训练的费米能（$`E_{\mathrm{F}}`$）上同样成立。

**EN** · Conventional end-to-end GNN fine-tuning tightly couples atomic embeddings to the downstream target interval, causing predictions to collapse back toward training values on unprecedented phases (AoI MP21 out-of-range RMSE `2.778 eV/atom`). Sugiura & Mizoguchi (*PRX Intelligence* **1**, 023019, 2026) freeze three OC20 S2EF GNNs (`CGCNN 512 + SchNet 1024 + DimeNet++ 768 = 2304` dimensions) as universal structural encoders and train simple second-stage regressors (`RBF-SVR` or `Ridge`) strictly on pool-scaled features, cutting AoI out-of-range RMSE by **68.3%** (`0.881` vs `2.778 eV/atom`) and generalizing directly to Fermi energies.

![Decoupled Pipeline Architecture](assets/architecture-pipeline.svg)

---

## 2. 论文 ↔ 代码对照 · Paper ↔ Code Traceability Map

| 论文章节与图表 · Paper Section / Table | 数学方法 · Method | `dgtl` 实现 · Implementation | Rust 加速 · Rust Kernel |
| :--- | :--- | :--- | :--- |
| Sec. II.A & IV.A, Fig. 1 | OC20 冻结 3-GNN 原子均值池化 (`2304-D`) | `dgtl/extract/models.py`, `dgtl/data.py` | `triplets.rs::build_triplets` |
| Sec. II.B–E & IV.B, Fig. 2 | 4 种 LIC 划分（`139` 宿主组，合并 `C8Xabc/abcd`） | `dgtl/splits.py:make_split` | — |
| Sec. II.F & IV.B, Fig. 4, Table II | AoI 时间划分（MP18 `2,261` → MP21 `5,539`）与元素复杂度 | `dgtl/data.py:load_aoi`, `dgtl/splits.py` | — |
| Sec. IV.C | 仅非测试池 MinMax + 4 折 OOF 选参（RBF-SVR / Ridge） | `dgtl/pipeline.py:run`, `dgtl/regressors.py` | `kernels.rs`, `ridge_path.rs` |
| Sec. IV.C & Fig. S18 | 三层神经网络头 `(512, 128, 128)` Softplus + AdamW | `dgtl/regressors.py:MLPSoftplus` / `MLP` | — |
| Sec. IV.D & Figs. S14–S15 | 相似度局部 Ridge（双中心化局部 Gram + 300 样本/折调参） | `dgtl/regressors.py:LocalRidgeSession` | `local_ridge.rs` (`1,035×`) |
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
│   ├── cli.py                     # CLI: `dgtl run | suite | report | info`
│   ├── data.py                    # LIC (9,024), AoI (7,800, 273 matminer), custom CSV + .npy
│   ├── splits.py                  # 6 split modes + grouped CV fold construction
│   ├── regressors.py              # Ridge, KernelSVR, LocalRidge, MLP (ReLU), MLPSoftplus (AdamW)
│   ├── pipeline.py                # Scaling, pooled/fold_weighted CV, ensemble/refit_pool, OOD metrics
│   ├── experiments.py             # 79-run suite + complete PRX Table I/II/S1 baselines + _run_stem
│   ├── report.py                  # Generates results/RESULTS.md, parity grids & summary.json
│   └── extract/                   # Clean-room OC20 S2EF graph & encoder modules (CGCNN/SchNet/DimeNet++)
├── benchmarks/
│   ├── run_benchmarks.py          # Interleaved Rust vs pure-Python kernel & e2e benchmarks
│   └── results.json               # Exact 32-core Windows benchmark measurements
├── docs/
│   ├── ARCHITECTURE.md            # This bilingual architecture & audit monograph
│   ├── MATH_AND_PHYSICS.md/.zh-CN.md  # 9-chapter first-principles monographs
│   ├── architecture.html          # Interactive EN/ZH & dark/light HTML architecture explorer
│   ├── assets/                    # Bespoke SVGs (logo, hero-showcase EN/ZH, pipeline EN/ZH)
│   └── figures/                   # 4 publication-grade 300-DPI PNG figures from real runs
├── results/
│   ├── RESULTS.md & summary.json  # Aggregated 79-run report & metrics
│   └── runs/                      # 79 JSON + NPZ outputs (with Windows-safe `[lt0.5]`/`[lt1.0]` names)
├── scripts/
│   ├── fetch_data.sh              # Sparse-clones CC BY 4.0 data & embeddings (~190 MB)
│   ├── verify_math.py             # 24 standalone mathematical, physics & Rust parity checks
│   ├── generate_figures.py        # Reproduces all SVGs and 300-DPI PNG figures from real data
│   └── check_math.mjs             # Automated MathJax + width + table-pipe + link/anchor checker
└── tests/
    ├── test_core.py               # Regression, splitting, Jensen CV, refit_pool, Softplus MLP tests
    ├── test_rust_parity.py        # Bit/machine-precision Rust vs NumPy parity across all 5 kernels
    └── test_extract.py            # Cutoff, non-backtracking triplets, SE(3) & supercell invariances
```

---

## 4. 一次实验从头走到尾 · End-to-End Iteration Walkthrough

以 **AoI 时间外推 + 3GNN + RBF-SVR** 为例追踪张量与数据流（`n_pool = 2,261`, `n_test = 5,539`, `d = 2,304`）：

1. **对齐加载 (`dgtl/data.py`)**：读取 `AoI_with_timestamp.csv`，生成主键 `sort = 1..7800`，分别加载 `CGCNN` (`512`)、`schnet_mean` (`1024`)、`DimeNetPlusPlus_multi_mean` (`768`) 的 `.npy` 文件并沿第 1 维拼接为 `X ∈ R^(7800, 2304)`。
2. **先切测试集，再切验证折 (`dgtl/splits.py`)**：令 `dataset == "MP21"` 为 `test`（`5,539` 行，形成能延伸至 `4.416 eV/atom`），余下 `MP18`（`2,261` 行，范围 `[-1.090, 1.575]`）作 `pool`，再划分为 4 个交叉验证折。
3. **无泄漏缩放 (`dgtl/pipeline.py`)**：仅在 `X[pool]` 上拟合 `MinMaxScaler()` 并变换整张表（允许越界测试样本的缩放特征落在 `[0, 1]` 之外）；仅用 `y[pool]` 计算均值与标准差，构造标准化目标 `z = (y - mu) / sd`。
4. **会话式超参搜索 (`dgtl/regressors.py` + `dgtl_core`)**：
   - 每个折预先计算 Gram 矩阵，由 Rust `dgtl_core::fused_rbf_from_gram` 在单次并行扫描中同时得到核矩阵 $`K_{\mathrm{tt}}, K_{\mathrm{val}}, K_{\mathrm{test}}`$ 以及每行最大相似度 $`\max_i K(\mathbf{x}, \mathbf{x}_i)`$；
   - 在 20 组 `(C, ε)` 网格上评估验证折 OOF RMSE（按 `cv_agg` 汇总），选出最佳 `(C=100.0, ε=0.0)`。
5. **集成预测与诊断输出 (`dgtl/pipeline.py`)**：取 4 个折模型在测试集上的预测均值反标准化为 `pred_test`，计算总体 RMSE (`0.296`)、范围外 RMSE (`0.881`)、范围外斜率 (`0.655`)，以及 Sec. IV E 诊断分数 `1 - K_max` 与绝对误差的 Pearson/Spearman 相关 (`0.822 / 0.566`)。

---

## 5. 论文写的目标 vs 代码实际优化的目标 · Paper Objective vs Actual Code Objective

精确比对论文正文、作者官方仓库 `nmdl-mizo/decoupled-gnn-transfer-learning`（唯一提交 `b5a0ce6`）与 `dgtl`，存在五处关键差异（均已在 `dgtl` 中实现可配置开关或清晰记录）：

| 对比维度 · Aspect | 论文 / 官方代码 · Paper / Upstream `dtl` | `dgtl` 默认实现 · `dgtl` Default | 新增对齐选项 · Exact Alignment Flag |
| :--- | :--- | :--- | :--- |
| **交叉验证汇总指标** | `src/dtl/training.py` 最小化样本加权逐折平均 RMSE $`\frac{1}{N}\sum_k n_k \mathrm{RMSE}_k`$ | 最小化合并池 OOF RMSE $`\sqrt{\frac{1}{N}\sum_k n_k \mathrm{RMSE}_k^2}`$（由 Jensen 不等式，严格 $`\ge`$ 上者） | `--cv-agg fold_weighted` 复现上游公式 |
| **LocalRidge 测试推理** | Sec. IV D 明确用**全部非测试池**作为参考集重拟合后预测测试集 | 默认取 4 个 3/4 池验证折模型的预测均值 | `--local-ridge-refit-pool` 严格对齐论文 Sec. IV D |
| **MLP 第二阶段头** | Sec. IV A/C 使用 `(512,128,128)` + **Softplus** + AdamW (`lr=1e-4`, 降 LR/早停) | 原仓库仅含 scikit-learn ReLU `MLPRegressor` (`mlp`) | 新增纯 NumPy `mlp_softplus` 完整复现 Softplus + AdamW |
| **SVR 求解器** | GPU 上的 `cuML` (`cuml.svm.SVR`) | CPU 上的 `libsvm`（通过预计算核避免重复矩阵求算） | 数值在 `libsvm` 收敛容差（`1e-3`）内 |
| **线性/多项式 SVR 上限** | 未在官方仓库包含无界核 | `svr_linear` / `svr_poly` 设 `max_iter=500_000` 防止 `libsvm` 在大 `C` 下假死 | 可在 `KernelSVR(..., max_iter=-1)` 调整 |

---

## 6. 逐个组件拆解 · Component-by-Component Deep Dive

- **`crates/dgtl-core` & `crates/dgtl-py`**：纯 Rust + `rayon` + `PyO3 0.30` (`abi3-py310`) + `numpy 0.30`，零 C/Fortran 依赖。仅针对真实 CPU 热点实现 5 类并行算子：
  1. `local_ridge_predict`：每个查询独立复用线程本地缓存构建双中心化局部 Gram $`\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}`$ 并用原地 Cholesky $`\mathbf{L}\mathbf{L}^\top`$ 求解（遇近奇异阵自动回退部分主元高斯消元），单核/多核组合将 1,800 次局部求解从 `13,477 ms` 压至 `13.0 ms`（**1,034.6×**，误差 `5.27e-16`）。
  2. `topk_neighbors_from_gram`：零额外大距离矩阵分配，以 `select_nth_unstable_by` + 确定性 `(dist, idx)` 排序取前 $`k`$ 个近邻（**18.7×**，零索引偏差）。
  3. `fused_rbf_from_gram`：单次并行遍历同时写出 `K_ij` 与行最大值 `max_j K_ij`（**10.5×**，逐位一致 `0.00`）。
  4. `ridge_path_cv_rmse` & `ridge_max_contrib`：201 个 $`\alpha`$ 网格并行清扫（**13.4×**，`8.88e-16`）与诊断最大值扫描（**16.0×**，逐位一致 `0.00`）。
  5. `build_triplets`：确定性 CSR 邻接表与非回溯三元组角度构建（**5.1×**，逐位一致 `0.00`）。
- **`dgtl/_backend.py`**：按运行时开关（`DGTL_DISABLE_RUST=1` 或未编译 `dgtl_core`）自动回退至纯 NumPy，保证无 Rust 环境下 `pip install -e .` 100% 可用。
- **Windows NTFS 跨平台文件名修复**：原主分支在 `results/runs/` 下存在 4 个带 `<` 字符的文件名（`aoi__eform__target[<0.5]...` 与 `[<1.0]...`），导致 Windows 下 `git clone` 检出报错 `invalid path`。本分支在不改动任何字节内容的前提下将其无损重命名为 `[lt0.5]` / `[lt1.0]`，并在 `dgtl/experiments.py` 新增 `_run_stem()` 统一转义输出文件名，同时保留 `summary.json` 内的 `aoi/eform/target[<0.5]/svr/all` 键名完全不变。

---

## 7. 精读发现、上游审计与论文勘误 · Close-Reading Findings, Upstream Audit & Paper Errata

### 7.1 研究动态核查（截至 2026 年 12 月 6 日）

- **预印本**：`arXiv:2602.18054v1`（2026-02-20，15 页，10 张补充图）；无 `v2`。
- **正式发表**：*PRX Intelligence* **1**, 023019（2026-11-24，开放获取 **CC BY 4.0**，[doi:10.1103/pbrg-x848](https://doi.org/10.1103/pbrg-x848)），正文扩充至 15 页并随刊发布 **补充材料 `rev4`**（`Manuscript_Supplementary_TSugiura-Final_rev4.pdf`，25 页，补充图扩增至 **S1–S24 + 补充表 S1**）。
- **官方代码库**：[`nmdl-mizo/decoupled-gnn-transfer-learning`](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning) 仅含 2026-10-17 首发提交 `b5a0ce6`（仅覆写形成能回归脚本，费米能与消融脚本需向通讯作者索取），2026-11-25 至今无后续提交或勘误。

### 7.2 论文正文与补充材料 `rev4` 勘误表 · Errata Found in Published Paper & Supplemental `rev4`

| 位置 · Location | 原文印刷错误 · Printed Error | 核实修正 · Verified Correction |
| :--- | :--- | :--- |
| 正式版 Sec. IV.D（p. 13） | 相似度局部 Ridge 方法引用 `[33]`（即作者自己的补充材料） | 应引用文献 `[34]`（S. Lee *et al.*, *Mach. Learn. Sci. Technol.* **6**, 035052, 2025） |
| 正式版 Table II 表头（p. 7） | 既往方法标注为 `"Previous study [21]"`（Gibson *et al.*, 2022） | 实际对比数据源自 AoI 时间外推基准文献 `[23]`（K. Li *et al.*, *npj Comput. Mater.* **9**, 55, 2023） |
| 补充材料 `rev4` Fig. S22 图注 | 费米能性质外推 `3GNNs+SVR` 测试 RMSE 写为 `1.270 eV` | 正式版正文 Sec. III.G 与补充表 S1 均报告为 `1.269 eV` |
| 补充材料 `rev4` Figs. S23–S24 图注 | 文内交叉引用保留了扩充前编号 `Supplementary Fig. 8 / 6 / 8-9` | 在 `rev4`（24 图体系）中对应 `Fig. S22`、`Fig. S8` 与 `Figs. S22–S23` |

### 7.3 79 组实测实验关键发现 · Key Empirical Discoveries

1. **AoI 上去除 CGCNN 更优**：在 AoI 时间外推上，`SchNet+DimeNet++` 总体 RMSE 从 `0.296` 降至 **`0.209 eV/atom`**，范围外 RMSE 从 `0.881` 降至 **`0.578 eV/atom`**，且验证集 OOF RMSE 同步从 `0.076` 降至 `0.059`（无需偷看测试集即可选中）。
2. **范围外斜率定量揭示低估**：即使 `3GNN+SVR` 将 AoI 范围外 RMSE 较端到端 CGCNN（`2.778`）大幅削减 68.3% 至 `0.881`，其范围外斜率仍为 `0.655`（`SchNet+DimeNet++` 达 `0.763`，`Matminer+SVR` 仅 `0.10`）。
3. **无界核的“性能–稳定性”权衡**：`Poly-3 SVR` 在 AoI 范围外斜率高达 `1.44`（OOD RMSE `0.578`），但与 `Ridge`、`Linear-SVR` 一样在 LIC 耦合换宿主场景下严重失稳（`0.476` / `0.624` / `0.770`）；只有 `RBF-SVR`（`0.216`）与 `LocalRidge`（`0.276`）在跨宿主场景稳健。
