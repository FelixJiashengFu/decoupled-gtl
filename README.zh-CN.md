<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="decoupled-gtl logo">

<h1>decoupled-gtl (dgtl)</h1>

<p><b>解耦式 GNN 迁移学习：面向分布外材料性质预测的独立实现、全面审计与 Rust 加速版</b><br>
冻结 OC20 预训练 GNN · 6 种无泄漏外推划分 · 79 组实测复现 · 24 项数学校验 · 可选 Rust (PyO3 + Rayon) 引擎</p>

<p>
  <a href="https://doi.org/10.1103/pbrg-x848"><img alt="PRX Intelligence 1, 023019" src="https://img.shields.io/badge/PRX%20Intelligence-1%2C%20023019%20(2026)-0f766e?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2602.18054"><img alt="arXiv 2602.18054" src="https://img.shields.io/badge/arXiv-2602.18054-b31b1b?style=flat-square"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-2a47a8?style=flat-square">
  <img alt="Rust 1.85+ PyO3" src="https://img.shields.io/badge/Rust-1.85%2B%20%C2%B7%20PyO3-1b5e91?style=flat-square">
  <a href="https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="Math verified 24 of 24 checks" src="https://img.shields.io/badge/math%20verified-24%20%2F%2024-0f7466?style=flat-square"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-3c7a1e?style=flat-square"></a>
</p>

<p><a href="README.md">English</a> · <b>简体中文</b> · <a href="docs/architecture.html">交互式架构图</a></p>

<p>
  <a href="#项目概览">项目概览</a> ·
  <a href="#研究动态跟踪与论文勘误审计">研究动态与勘误</a> ·
  <a href="#数学框架与核心管线">数学框架</a> ·
  <a href="#论文复现与-79-组实验发现">复现与发现</a> ·
  <a href="#rust-pyo3--rayon-热点加速">Rust 加速</a> ·
  <a href="#安装运行与自定义数据">快速开始</a> ·
  <a href="#已知局限引用与许可">引用与许可</a>
</p>

<a href="docs/MATH_AND_PHYSICS.zh-CN.md"><img src="docs/assets/hero-showcase.zh.svg" width="880" alt="decoupled-gtl 视觉概览：AoI MP18→MP21 时间外推 (-68.3% 范围外 RMSE)、LIC 四场景对比、Rust 实测加速比与 24 项核验"></a>

<p><sub>上方所有散点、趋势线、加速柱状图与 KPI 均直接由 <a href="results/summary.json"><code>results/summary.json</code></a>、<a href="results/runs/"><code>results/runs/*.npz</code></a>、<a href="benchmarks/results.json"><code>benchmarks/results.json</code></a> 与 <a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a> 实时计算生成。</sub></p>

</div>

---

## 项目概览

`decoupled-gtl`（`dgtl`）是对下面这篇正式发表论文方法的从头独立重写与深度验证：

> **T. Sugiura, T. Mizoguchi**, *Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning*, **PRX Intelligence 1**, 023019（**2026 年 11 月 24 日**正式发表）。[doi:10.1103/pbrg-x848](https://doi.org/10.1103/pbrg-x848) · [arXiv:2602.18054](https://arxiv.org/abs/2602.18054)

代码严格按论文描述从头实现，未复制作者官方仓库（`nmdl-mizo/decoupled-gnn-transfer-learning`）的任何源文件；数据集与作者公开的 CC BY 4.0 嵌入向量通过 [`scripts/fetch_data.sh`](scripts/fetch_data.sh) 按需下载，不随仓库分发。

<table>
  <tr>
    <td align="center" width="25%"><h3>−68.3%</h3><sub>AoI 范围外 RMSE 降幅<br><code>0.881</code> vs <code>2.778 eV/at</code> (CGCNN)</sub></td>
    <td align="center" width="25%"><h3>0.209 / 0.578</h3><sub><code>SchNet+DimeNet++</code> 消融发现<br>验证集与测试集均胜三模型拼接</sub></td>
    <td align="center" width="25%"><h3>1,035× / 413×</h3><sub>Rust <code>LocalRidge</code> 实测加速<br><code>13.5 s → 13 ms</code> · <code>232 s → 0.56 s</code></sub></td>
    <td align="center" width="25%"><h3>24 / 24</h3><sub>数学与对等核验全部通过<br>Rust vs NumPy 误差 <code>≤ 1.2×10⁻¹²</code></sub></td>
  </tr>
</table>

> **配套技术专著、架构审计与交互式页面**
> - **完整九章第一性原理数学专著（简体中文）**：[`docs/MATH_AND_PHYSICS.zh-CN.md`](docs/MATH_AND_PHYSICS.zh-CN.md)（[English Version](docs/MATH_AND_PHYSICS.md)）—— 涵盖 Ridge 谱路径、RBF 外推渐近、双中心化局部 Ridge Cholesky 定理、交叉验证 Jensen 不等式与 Sec. IV.E 诊断推导。
> - **系统架构、上游源码审计与论文勘误（中英对照）**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) —— 一页读懂论文、论文↔代码对照、张量流拆解与正式版勘误表。
> - **离线/网页交互式架构图与全量表格**：[`docs/architecture.html`](docs/architecture.html) · [`results/RESULTS.md`](results/RESULTS.md)。

---

## 研究动态跟踪与论文勘误审计

经交叉检索 APS *PRX Intelligence*、arXiv、Crossref、OpenAlex 及作者官方 GitHub（截至 **2026 年 12 月 6 日**）：

- **正式刊出与补充材料大幅扩充（`rev4`）**：本研究已于 **2026 年 11 月 24 日**以开放获取（CC BY 4.0）正式发表于 **PRX Intelligence 1, Issue 2, 023019**，随刊补充材料 **`Manuscript_Supplementary_TSugiura-Final_rev4.pdf`** 从预印本 `arXiv:2602.18054v1` 的 10 张图扩充至 **25 页、24 张补充图（S1–S24）+ 补充表 S1**。
- **11 月 25 日后无新更新**：`arXiv:2602.18054` 仍为 `v1`；作者官方仓库 `nmdl-mizo/decoupled-gnn-transfer-learning` 仍停留在 2026-10-17 首发提交 `b5a0ce6`（仅包含形成能脚本，费米能与消融脚本需向通讯作者索取），暂无后续更新或官方勘误。
- **本仓库同步完成的新增对齐与跨平台修复**：
  - 在 [`dgtl/experiments.py`](dgtl/experiments.py) 与 [`results/RESULTS.md`](results/RESULTS.md) 中补全论文正式版 **Table I**、**Table II**（补齐端到端 CGCNN 范围外 `2.778 eV/atom` 基准）以及 **补充表 S1 / 图 S23** 的完整费米能数字。
  - 新增 `--cv-agg fold_weighted` 复现上游逐折样本加权 RMSE（由 Jensen 不等式，$`\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}}`$），解释了分组场景微弱选参差异的另一数学根源。
  - 新增 `--local-ridge-refit-pool` 严格对齐论文 Sec. IV.D（使用全量非测试池重拟合测试预测），并新增纯 NumPy 实现的 **`mlp_softplus`**（精准复刻 `(512, 128, 128)` Softplus + AdamW 架构）。
  - 修复原仓库 4 个含 `<` 字符的文件名导致的 Windows `git clone` 失败问题（无损重命名为 `[lt0.5]` / `[lt1.0]`，并通过 `_run_stem()` 保持输出跨平台兼容）。

<details>
<summary><strong>论文正式版与补充材料 <code>rev4</code> 精读勘误表（点击展开）</strong></summary>

| 论文位置 | 原文印刷错误 | 核实修正 |
| :--- | :--- | :--- |
| **正文 Sec. IV.D（第 13 页）** | 相似度局部 Ridge 方法误引 `[33]`（作者自身补充材料） | 应引用文献 `[34]`（S. Lee *et al.*, *Mach. Learn. Sci. Technol.* **6**, 035052, 2025） |
| **正文 Table II（第 7 页）** | 基线表头写为 `"Previous study [21]"`（Gibson *et al.*, 2022） | AoI 时间划分对比基线源自文献 `[23]`（K. Li *et al.*, *npj Comput. Mater.* **9**, 55, 2023） |
| **补充材料 `rev4` Fig. S22 图注** | 费米能性质外推 `3GNNs+SVR` 测试 RMSE 写为 `1.270 eV` | 正式版正文 Sec. III.G 与补充表 S1 均报告为 `1.269 eV` |
| **补充材料 Figs. S23–S24 图注** | 图注内部交叉引用保留了旧编号 `Fig. 8`、`Fig. 6`、`Figs. 8-9` | 在 24 图版 `rev4` 中对应 `Fig. S22`、`Fig. S8` 与 `Figs. S22–S23` |

</details>

---

## 数学框架与核心管线

<div align="center">
<img src="docs/assets/architecture-pipeline.zh.svg" width="880" alt="解耦迁移学习与 Rust 加速管线图">
</div>

端到端 GNN 微调会将结构表示 $`\phi_\theta(\mathcal{C})`$ 强绑定至训练标签分布区间 $`[y_{\min}, y_{\max}]`$，一旦预测越界样本即坍缩回均值附近。解耦框架分四步打破这一耦合：

1. **冻结结构特征提取（`2,304` 维）**：利用在 OC20 S2EF 预训练好的三个互补模型（CGCNN 512 维 + SchNet 1024 维 + DimeNet++ 768 维）提取满足 $`SE(3)`$ 与超胞不变性的原子均值池化向量并拼接。
2. **无泄漏划分与仅训练池缩放**：先按部署场景切分测试集（`random` / `group` / `target` / `target_group` / `temporal` / `nelements`），分组场景内部验证折同样按宿主组切分；`MinMaxScaler` 与目标标准化 $`z = (y - \mu_{\mathrm{pool}})/\sigma_{\mathrm{pool}}`$ 严格只在非测试池上拟合。
3. **第二阶段轻量回归器**：
   - **精确 Ridge 路径（201 个 $`\alpha`$）**：单次原问题/对偶特征分解解析求出整条正则路径 $`\hat{\mathbf{w}}(\alpha) = \mathbf{V}\operatorname{diag}(\mathbb{1}_{s_m > \tau}/(s_m + \alpha))\mathbf{c}`$。
   - **核 SVR（`rbf`、`linear`、`poly`）**：以 `gamma = 1 / (d * Var(X_tr))` 构造核矩阵；RBF 核在连续邻域呈现 Taylor 线性外推，而在远场陌生宿主上自动有界收敛至偏置 $`b`$。
   - **局部 Ridge（`LocalRidge`）**：对每条查询的近邻子块构造双中心化 Gram 阵 $`\mathbf{K}_c = \mathbf{H}_n \mathbf{K} \mathbf{H}_n \succeq 0`$，以 Rust Cholesky 分解在 $`O(n^3)`$ 内精确求解。
4. **Sec. IV.E 可靠性诊断**：输出无标签预测不确定度指示器 $`s_{\mathrm{SVR}}(\mathbf{x}) = 1 - \max_i K_{\mathrm{RBF}}(\mathbf{x}, \mathbf{x}_i)`$ 与 $`s_{\mathrm{Ridge}}(\mathbf{x}) = \max_j \lvert \tilde{x}_j w_j \rvert`$。

---

## 论文复现与 79 组实验发现

全量表格见 [`results/RESULTS.md`](results/RESULTS.md)。主要测试集指标如下（形成能单位 `eV/atom`，费米能单位 `eV`）：

### 层状插层化合物（LIC，9,024 个结构 —— 论文 Table I）

| 划分场景 | 测试样本数 | 本库 SVR RMSE | 论文 SVR RMSE | 本库 Ridge RMSE | 论文端到端 CGCNN | 本库 SVR MAE | 本库 SVR $`R^2`$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机内插（`random`） | 1,804 | **0.055** | 0.055 | 0.081 | 0.063 | 0.035 | 0.995 |
| 结构外推（`group` 陌生宿主） | 1,776 | **0.112** | 0.099 | 0.153 | 0.120 | 0.080 | 0.985 |
| 性质外推（`target` 越界目标） | 2,035 | 0.198 | 0.205 | **0.190** | 0.378 | 0.144 | 0.976 |
| 耦合外推（`target_group` 宿主+目标） | 2,688 | **0.216** | 0.199 | 0.624 | 0.308 | 0.166 | 0.960 |

### 合金时间划分基准（MP18 → MP21 —— 论文 Table II）

训练–验证池（MP18，2,261 个）覆盖 `[-1.090, 1.575] eV/atom`；测试集（MP21 新增，5,539 个）上探至 `4.416 eV/atom`。

| 模型 | 全部 RMSE | 范围内 RMSE | 范围外 RMSE | MAE | $`R^2`$ | 论文参考（全部 / 内 / 外） |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`SchNet + DimeNet++` + SVR（本库）** | **0.209** | 0.127 | **0.578** | 0.114 | **0.937** | — *（消融发现）* |
| **3 GNN + Ridge（本库）** | 0.269 | **0.126** | 0.818 | 0.130 | 0.895 | — |
| **3 GNN + SVR（本库）** | 0.296 | 0.151 | 0.881 | 0.143 | 0.873 | `0.296 / 0.151 / 0.881` |
| Matminer + SVR（本库） | 0.702 | 0.240 | 2.262 | 0.297 | 0.284 | `0.702 / 0.240 / 2.262` |
| 端到端 CGCNN*（论文 Table II）* | 0.876 | 0.332 | 2.778 | 0.356 | -0.112 | `0.876 / 0.332 / 2.778` |
| XGBoost / Linear forest / ALIGNN / RF*（论文）* | 0.537–0.879 | — | — | 0.239–0.382 | -0.119–0.582 | 文献 `[23]` 基线 |

<div align="center">
<img src="docs/figures/fig1_extrapolation_scenarios.png" width="900" alt="图 1：LIC 四场景与 AoI MP18→MP21 时间外推对角图与范围外柱状图">
</div>

### 79 组补充实验之外的五项核心发现

1. **AoI 上 CGCNN 反而是拖累**：去掉 CGCNN、仅用 `SchNet+DimeNet++` 时，AoI 整体 RMSE 从 `0.296` 降至 **`0.209`**，范围外 RMSE 从 `0.881` 降至 **`0.578 eV/atom`**，且验证折 RMSE 同步从 `0.076` 降至 `0.059`（无需偷看测试集即可选中）。而在 LIC 耦合外推上仍是三模型全拼最好（`0.216` 对 `0.283`）。
2. **范围外斜率（$`\beta_{\mathrm{OOD}}`$）定量刻画系统性低估**：对真值超出训练边界的 MP21 样本做线性回归，斜率分别为 `SchNet+DimeNet++` **`0.76`**、`3GNN+SVR` **`0.66`**、`3GNN+Ridge` **`0.53`**，而 `Matminer+SVR` 只有 **`0.10`**（近乎趴平）。
3. **跨宿主稳定性 vs 外推激进度的权衡**：三次多项式核（`svr_poly`）在 AoI 上范围外斜率达 `1.44`（范围外 RMSE `0.578`），但在 LIC 耦合换宿主时恶化到 `0.476`，与 `Ridge`（`0.624`）、`svr_linear`（`0.770`）一同失稳；只有有界的 `RBF-SVR`（`0.216`）与 `LocalRidge`（`0.276`）在换宿主时保持稳健。
4. **不同外推类型需要不同的可靠性指示器**：RBF 不相似度 $`1 - K_{\max}`$ 在 AoI 时间外推上与误差强相关（Pearson $`r = 0.822`$），但在 LIC 结构外推上仅 `0.24`；相反，Ridge 的 $`\max_j \lvert x_j w_j \rvert`$ 在耦合外推下相关性达 `0.941`，精准标出陌生宿主下的线性放大失效集群。
5. **第二性质泛化（费米能，补充表 S1）**：在 LIC 费米能四场景上，`3GNN+SVR` 取得 `0.375 / 0.345 / 1.558 / 1.531 eV`（分位数阈值），对应论文表 S1 的 `0.352 / 0.502 / 1.269 / 1.200 eV`（显著优于端到端 CGCNN `0.381 / 0.613 / 1.517 / 1.330 eV`）。

<div align="center">
<img src="docs/figures/fig2_ablations_and_kernels.png" width="900" alt="图 2：7 种 GNN 特征组合消融热图与 6 种回归器稳定性权衡">
<img src="docs/figures/fig3_diagnostics_and_thresholds.png" width="900" alt="图 3：可靠性诊断相关性、阈值宽度扫描与费米能外推对比">
</div>

---

## Rust (PyO3 + Rayon) 热点加速

先对原 Python 代码做全链路耗时剖析后，我们确认最大 CPU 瓶颈是 `LocalRidge` 逐查询 $`n \times n`$ 局部求解（单次 `1,800` 查询耗时 `13.5 s`，完整交叉验证 `232 s`），其次是 Top-K 近邻检索、融合 RBF 核与诊断计算、201 个 $`\alpha`$ 的 Ridge 路径扫描以及 DimeNet++ 三元组构建。`crates/dgtl-core` 与 `crates/dgtl-py`（`dgtl_core`）用零 C/Fortran 依赖的纯 Rust + Rayon 并行加速这些热点，并在未编译或设置 `DGTL_DISABLE_RUST=1` 时自动无感回退纯 NumPy：

| 基准项（`AMD64 32 核`，交错预热中位数） | 纯 Python (ms) | Rust `dgtl_core` (ms) | 实测加速比 | 最大偏差 $`\lvert \mathrm{Rust} - \mathrm{Py} \rvert`$ |
| :--- | ---: | ---: | ---: | ---: |
| `local_ridge_predict` (`1800q, n=120`) | 13,477.1 | 13.0 | **1,034.6×** | `5.27e-16` |
| 端到端 `LocalRidge` 两阶段 CV (`n=1200, d=512`) | 232,089.6 | 562.5 | **412.6×** | `1.24e-12` |
| `topk_neighbors_from_gram` (`5400 × 1800, k=200`) | 74.2 | 4.0 | **18.7×** | `0`（完全一致） |
| `ridge_max_contrib` (`5539 × 2304`) | 33.2 | 2.1 | **16.0×** | `0.00`（逐位一致） |
| `ridge_path_cv_rmse` (`4 折 × 201 α`) | 174.8 | 13.1 | **13.4×** | `8.88e-16` |
| `fused_rbf_from_gram` (`1800 × 5400`) | 88.2 | 8.4 | **10.5×** | `0.00`（逐位一致） |
| `build_triplets` (`64 原子, 2400 边`) | 9.4 | 1.8 | **5.1×** | `0.00`（逐位一致） |
| 端到端 `Ridge` 201-`\alpha` CV (`n=1200, d=512`) | 353.8 | 328.9 | **1.08×** *（OpenBLAS 特征分解占主导）* | `0.00` |
| 端到端 `KernelSVR` RBF (`medium` 网格) | 260.8 | 273.4 | **0.95×** *（libsvm QP 求解占主导）* | `0.00` |

> **实事求是说明**：`KernelSVR` 的端到端耗时由 `scikit-learn` 内部 `libsvm` 二次规划求解主导，因此端到端仍约为 `1.0×`（仅核矩阵与相似度诊断提速 `10.5×`）；而 `LocalRidge` 端到端交叉验证实测提速 **412.6×**。

<div align="center">
<img src="docs/figures/fig4_rust_benchmarks_and_parity.png" width="900" alt="图 4：Rust 实测加速比与机器精度对等残差">
</div>

---

## 安装、运行与自定义数据

### 纯 Python 安装（无需 Rust 工具链）

```bash
pip install -e ".[dev]"             # numpy、pandas、scipy、scikit-learn、matplotlib、pytest
bash scripts/fetch_data.sh          # 下载 LIC / AoI 数据表与作者发布的嵌入（约 190 MB）到 data/

python -m dgtl info                 # 查看当前计算后端（Rust 或纯 NumPy）、回归器与划分方式
pytest -q                           # 运行 23 项核心及 Rust 对等测试（安装 PyTorch 后增测 test_extract.py）
python scripts/verify_math.py       # 运行 24 项独立数学物理及 Rust 对等校验
```

### 编译可选 Rust (`dgtl_core`) 加速扩展

```bash
pip install maturin
maturin develop --release -m crates/dgtl-py/Cargo.toml
python -m dgtl info                 # 确认启用 "rust (dgtl_core 0.2.0)"
python benchmarks/run_benchmarks.py # 复现 benchmarks/results.json 实测数据
```

### 运行实验与复现报表

```bash
# 单组实验（支持 --cv-agg pooled|fold_weighted、--local-ridge-refit-pool、--regressor mlp_softplus）
python -m dgtl run --dataset lic --split target --lower -1.7 --upper 0.1 --regressor svr --plot parity.png
python -m dgtl run --dataset aoi --split temporal --regressor ridge
python -m dgtl run --dataset lic --split target_group --lower -2.6 --upper 0.4 --regressor local_ridge --local-ridge-refit-pool

# 批量复现（支持断点续跑，全程仅需 CPU）
python -m dgtl suite main --jobs 4
python -m dgtl suite full --jobs 4 --svr-grid medium
python -m dgtl report               # 重新生成 results/RESULTS.md 与对角图
```

### 用在自己的晶体数据集或更新的基础模型上

```bash
# 1. 从晶体结构提取冻结嵌入（需 pip install -e ".[gnn]" 及 OC20 检查点）
python -m dgtl.extract.run --csv my.csv --structure-col cif --checkpoint-dir checkpoints --out work/emb

# 2. 运行回归；--embeddings 可传入任意 .npy（如 MACE、CHGNet 等新模型特征）
python -m dgtl run --dataset custom --csv my.csv --target band_gap --group host \
    --embeddings work/emb/cgcnn.npy work/emb/schnet.npy work/emb/dimenetpp.npy \
    --split target_group --lower 0.5 --upper 3.0 --regressor svr
```

---

## 已知局限、引用与许可

- **嵌入提取权重未作真值字节对比**：`dgtl/extract/` 按照 OC20 检查点参数命名，已通过形状、旋转不变性与超胞不变性测试（`tests/test_extract.py`）；拿到 `cgcnn_all.pt`、`schnet_all_large.pt`、`dimenetpp_all.pt` 后运行 `dgtl.extract.run --dataset lic --max-rows 50` 即可核对数值一致性。
- **端到端 GPU 基线**：Table I / II / S1 中的端到端微调 GNN 基线直接引用论文公布数字。
- **随机种子与费米能阈值**：沿用论文单种子设置（`3776`）；论文未给出费米能具体截断值，`suite full` 采用目标分位数（`q05/q95` 与 `q01/q99`）。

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

### 许可与致谢

- 本仓库代码（`dgtl`、`crates/`、`scripts/`）采用 **MIT License**（[`LICENSE`](LICENSE)）。
- 数据集、预计算嵌入及 [`results/`](results/) 派生结果遵循 **CC BY 4.0**，第三方版权详情见 [`NOTICE`](NOTICE)。
