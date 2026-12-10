# decoupled-gtl

[English](README.md) · **简体中文** · [下载 v0.2.0](https://github.com/FelixJiashengFu/decoupled-gtl/releases/tag/v0.2.0) · [实验结果](results/RESULTS.md) · [架构与源码审计](docs/ARCHITECTURE.md) · [数学原理](docs/MATH_AND_PHYSICS.zh-CN.md) · [研究依据](docs/RESEARCH.md)

[快速开始](#安装与快速开始) · [划分设计](#数据来源与划分设计) · [自定义特征](#使用自己的晶体特征) · [批量复现](#批量复现与结果解读) · [Rust 扩展](#可选-rust-加速)

[![CI](https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/decoupled-gtl/actions/workflows/ci.yml)
[![许可证 MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`dgtl` 将冻结的晶体图嵌入与轻量回归模型结合，用于研究数据分布变化时的材料性质预测。可以在 CPU 上用作者发布的特征复跑下游实验，也可以输入自己的特征矩阵，按研究问题设计留出测试集。

## 从预测图看外推

![合金 AoI 数据集的三组历史预测与真实值对照。阴影为 MP18 训练池的形成能范围。](results/figures/aoi_parity.png)

按材料数据库版本划分时，Alloys of Interest（AoI）中 5,539 个 MP21 测试结构有 479 个形成能超出 MP18 训练范围，占约 8.6%。历史实验中，三组 GNN 特征与 RBF SVR 组合的**范围内 RMSE 为 0.151 eV/atom，范围外 RMSE 为 0.881 eV/atom**。全测试集的 **0.296 eV/atom** 会掩盖这个差异。图中每个点均来自归档的预测值。[AoI 运行记录](results/runs/aoi__eform__temporal__svr__all.json) · [预测数组](results/runs/aoi__eform__temporal__svr__all.npz)

| AoI 历史实验的特征与回归器 | 测试行数（范围外） | 全部／范围内／范围外 RMSE（eV/atom） |
| --- | ---: | ---: |
| CGCNN + SchNet + DimeNet++ · RBF SVR | 5,539（479） | 0.296 / 0.151 / 0.881 |
| CGCNN + SchNet + DimeNet++ · Ridge | 5,539（479） | 0.269 / 0.126 / 0.818 |
| SchNet + DimeNet++ · RBF SVR | 5,539（479） | 0.209 / 0.127 / 0.578 |
| Matminer 描述符 · RBF SVR | 5,515（475） | 0.702 / 0.240 / 2.262 |

训练范围约为 −1.090 至 1.575 eV/atom。论文报告的端到端 CGCNN 范围外 RMSE 为 2.778 eV/atom，同一场景下，历史三组 GNN 特征与 SVR 组合的范围外 RMSE 为 0.881 eV/atom。Matminer 数据路径在 MP18 和 MP21 中共删除了 26 行缺失描述符的结构。SchNet + DimeNet++ 是基于该归档的回顾性特征消融。若依据这组测试结果选择特征，还需要独立留出集评估该选择。[AoI 完整实验和消融](results/RESULTS.md) · [机器可读汇总](results/summary.json) · [论文表 II](https://doi.org/10.1103/pbrg-x848)

<details>
<summary>层状插层化合物（LIC）与论文参考值</summary>

下表为形成能测试集 RMSE，单位为 eV/atom。归档实验使用发布的 GNN 嵌入。最右两列引用论文，其中端到端 CGCNN 由论文作者评估。

| 留出方式 | 历史测试行数 | 历史 RBF SVR | 历史 Ridge | 论文 RBF SVR | 论文端到端 CGCNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 随机留出 | 1,804 | 0.055 | 0.081 | 0.055 | 0.063 |
| 按宿主整组留出 | 1,776 | 0.112 | 0.153 | 0.099 | 0.120 |
| 形成能超出 [−1.7, 0.1] | 2,035 | 0.198 | 0.190 | 0.205 | 0.378 |
| 整组留出存在 [−2.6, 0.4] 范围外样本的宿主 | 2,688 | 0.216 | 0.624 | 0.199 | 0.308 |

![LIC 四种留出方式的历史预测与真实值对照，均使用三组冻结 GNN 特征和 RBF SVR。](results/figures/lic_parity_svr.png)

四行对应四套测试数据。比较模型时请横向阅读同一行，并检查测试集构成，特别是按组留出的实验。[LIC 完整结果与运行设置](results/RESULTS.md) · [原论文](https://doi.org/10.1103/pbrg-x848)

</details>

仓库收录 **79 份历史实验记录**，含指标汇总和预测数组，覆盖主要实验、特征和回归器消融、阈值扫描以及费米能实验。归档混用了不同的搜索网格，其中六条 RBF SVR 记录没有明确的网格标签。新实验默认按折拟合预处理参数，所选超参数、交叉验证分数和测试集预测可能与归档不同。[历史归档](results/runs/) · [历史实验协议](#历史实验协议)

## 安装与快速开始

从源码安装 `dgtl` 需要 Python 3.9 或以上版本，使用可选扩展时可优先选择 Python 3.12。核心流程依赖 NumPy、pandas、SciPy、scikit-learn 和 Matplotlib。下载基准数据需要 Bash、Git 与 `sha256sum` 或 `shasum`，落盘约 200 MiB。

```bash
git clone https://github.com/FelixJiashengFu/decoupled-gtl.git
cd decoupled-gtl
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m dgtl info
python -m pytest -q
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境。可在 Git Bash 或 WSL 中运行数据下载脚本。环境内的 `dgtl` 命令等价于 `python -m dgtl`。

### 检查划分并运行真实基准

```bash
bash scripts/fetch_data.sh
python -m dgtl inspect --dataset lic --split target --lower -1.7 --upper 0.1
python -m dgtl run --dataset lic --split target --lower -1.7 --upper 0.1 \
  --regressor ridge --output work/lic-target --plot work/lic-target.png
```

`inspect` 在拟合前给出特征维度、训练和测试行数、各折大小及训练池目标范围。有分组元数据时，也会显示分组重叠。`run` 输出 JSON 汇总，指定 `--output` 时同时保存 JSON 运行记录和压缩 NumPy 数组。`--plot` 输出预测值与真实值的对照图。可以先用 Ridge 建立线性基线，再保持划分固定，用 `--regressor svr --svr-grid fast` 比较 RBF SVR。

```bash
# 在同一时间划分规则下切换特征。
python -m dgtl run --dataset aoi --split temporal --gnns schnet,dimenetpp \
  --regressor ridge --output work/aoi-pair
python -m dgtl run --dataset aoi --split temporal --features matminer \
  --regressor ridge --output work/aoi-descriptors
```

## 数据来源与划分设计

| 数据与目标 | 可用特征 | 行数 | 目标单位 |
| --- | --- | ---: | --- |
| LIC 形成能（`eform`） | 三组发布的 GNN 嵌入 | 9,024 | eV/atom |
| LIC 费米能（`efermi`） | 三组发布的 GNN 嵌入 | 9,004 | eV |
| AoI 形成能（`eform`） | 三组发布的 GNN 嵌入 | 7,800 | eV/atom |
| AoI 形成能（`eform`） | 原始表中的 273 维 Matminer 描述符 | 7,774 | eV/atom |
| 自定义 CSV 与 `.npy` | 行序与 CSV 一致的有限数值特征块 | 由输入决定 | 用 `--unit` 指定 |

LIC 使用每化学式单位的形成能，除以宿主原子数与一个插层原子之和，得到每原子形成能。费米能沿用源数据的 eV 单位，删除 20 行缺失目标。发布的嵌入分别为 512 维（CGCNN）、1,024 维（SchNet）和 768 维（DimeNet++），内置加载器通过上游排序键把各块与表格对齐。AoI 的 `temporal` 保留 MP18 和 MP21 的原始归属，采用 GNN 特征的数据中，两个版本的材料 ID 互不重复，其中有 371 种化学式在两个版本均出现。[LIC 数据论文](https://doi.org/10.1038/s41597-024-04008-2) · [AoI 数据论文](https://doi.org/10.1038/s41524-023-01012-9) · [固定版本的上游数据声明](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning/blob/b5a0ce65774c1a41918ea764f5f01bd8fbde0834/NOTICE)

用 `bash scripts/fetch_data.sh work/data` 可将数据下载到其他位置，运行时传 `--data-dir work/data`。脚本固定上游版本，并按清单校验 14 个数据文件。再次运行可离线校验本地数据。[SHA-256 校验清单](scripts/benchmark-data.sha256)

| `--split` | 哪些行进入测试集 | 用途和输入要求 |
| --- | --- | --- |
| `random` | 有固定随机种子的随机行划分中，取一个折 | 作为插值参考，检查相似或重复结构是否跨集合。 |
| `group` | 以完整分组为单位，取一个测试折 | 按宿主、元素体系、化学族或重复测量分组。自定义数据需设置 `--group COLUMN`。 |
| `target` | 目标严格低于 `--lower` 或高于 `--upper` 的行 | 评估已知性质尾部，至少提供一个边界，等于边界的行留在训练池。 |
| `target_group` | 任一样本超界时，将其所在组全部留出 | 结合性质变化与分组留出，需提供边界及分组元数据。测试集中仍可能有范围内样本。 |
| `temporal` | MP21 行进入测试集，MP18 行组成训练池 | 采用 AoI 的版本划分，或提供兼容的 `dataset` 列。 |
| `nelements` | 元素种类数高于设定上限的行 | 用成分较简单的材料训练。使用 `nelements` 列与 `--max-train-elements`，默认上限为 2。 |

训练池默认切分为四个验证折。可以用 `--n-folds` 调整验证折数，用 `--test-frac-folds` 调整 `random` 或 `group` 划分时用于选择测试折的总折数。按组留出时，交叉验证也按组划分。开始长实验前先检查训练池、测试集和不同分组的数量。对随机行划分用 `--seed` 指定种子，并随结果一起记录。目标值划分适合回顾性验证。若要评估未来无标签样本，宜用部署时可获得的信息设计留出集，例如数据库发布日期或化学族。

## 使用自己的晶体特征

准备 CSV，每行包含一个有限数值目标。分组列可选，使用稳定标识符标记需要一起留出的晶体。为每种特征准备一个形状为 `(CSV 行数, 特征数)` 的数值 `.npy` 文件，每行与 CSV 严格对齐。建议在表中保留稳定的材料 ID，并在导出特征时核对行序。下游 CLI 可接收由不同模型导出的数组。[可选的晶体图嵌入提取指南](docs/EXTRACTION.md)

以下合成示例可在未下载真实数据时测试命令、划分和输出。示例数据与误差用于检查工作流。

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

使用外部冻结模型时，记录权重版本或哈希、提取设置、池化规则和特征顺序。比较特征族时使用相同的测试材料 ID。用材料基础模型做实验时，还应说明预训练阶段是否可能见过评估材料。下游留出集约束的是回归拟合和超参数选择。

## 批量复现与结果解读

```bash
python -m dgtl suite main --list
python -m dgtl suite main --data-dir data --out-dir work/runs --svr-grid fast
python -m dgtl report --runs work/runs --out work/report
```

`main` 覆盖 12 种主要下游实验配置，`full` 共 79 种配置，加入特征组合、其他回归器、阈值扫描与 LIC 费米能实验。用 `--only aoi/eform/temporal` 可筛选实验键。建议逐步增加 `--jobs`，每个进程可能持有较大的 Gram 矩阵或核矩阵，数值库本身也可多线程运行。`--svr-grid fast` 用于检查工作流，`paper` 启用更大的预设 RBF 网格。配置匹配且输入和预测摘要校验一致的完整运行记录可续用。若更换同一个实验键的配置，可切换到新目录或用 `--force` 重算覆盖。并排比较不同协议时请使用不同的输出目录。

| 输出 | 怎样读 |
| --- | --- |
| `PREFIX.json` | 查看目标、划分、特征设置、所选超参数、指标、输入与预测摘要和运行时依赖版本。 |
| `PREFIX.npz` | 读取测试集及折外（OOF）标签和预测。新运行带有 `test_index`、`oof_index` 位置索引以及 `fold`，其中测试行的折编号为 `-1`。位置索引对应加载后的数据，两种 AoI 特征的结果可用 `material_id` 对齐。 |
| 预测对照图 | 对照 $`y = x`$ 线查看真值与预测值，阴影显示训练池的目标范围。 |
| `RESULTS.md`、`summary.json`、`figures/` | 横向比较实验，或在脚本中读取汇总数据。 |

同时查看总体误差、`test_inside`、`test_outside` 及其样本数。范围内外依据整个训练池目标的实际最小值、最大值判断，可能与设定的划分阈值不同。常量目标的 $`R^2`$、目标变化不足时的范围外斜率等统计量没有可解释的数值。RBF SVR 和 Ridge 的可靠性诊断各有定义，与误差的相关性通过测试标签事后计算。若要用分数设定预测接受阈值，需在独立数据上校准。

### 对照当前与历史协议

以下是两次新运行，使用相同的 AoI 时间划分、三组 GNN 特征和 Ridge，运行环境为 Python 3.12.14 与 `dgtl_core` 0.2.0。两次均选出 `alpha=0.05`，共评估 5,539 个测试结构，其中 479 个超出训练范围。

| 预处理 | OOF RMSE | 测试集 RMSE | 范围外 RMSE |
| --- | ---: | ---: | ---: |
| `fold`（默认） | 0.086744 | 0.271025 | 0.825988 |
| `pool`（历史） | 0.086496 | 0.269015 | 0.818238 |

误差单位均为 eV/atom。`pool` 模式的全测试集和范围外 RMSE 在表中精度下与历史 Ridge 记录一致。[历史 Ridge 记录](results/runs/aoi__eform__temporal__ridge__all.json)

```bash
for mode in fold pool; do
  python -m dgtl run --dataset aoi --split temporal --regressor ridge \
    --preprocessing "$mode" --output "work/aoi-ridge-$mode"
done
```

### 历史实验协议

新运行默认使用 `--preprocessing fold`，每折的特征缩放和目标标准化仅从该折的拟合行估计。交叉验证比较与报告指标使用目标的原始单位。选定超参数后，默认将各折模型对留出测试集的预测取平均。`--local-ridge-refit-pool` 则使用完整训练池拟合 Local Ridge，再输出最终测试预测。

历史归档早于逐折预处理。用 `--preprocessing pool` 可以采用历史实现，即用全部非测试训练池估计预处理参数，其中包含下游验证折。这些预处理统计量排除了最终的测试行。历史分数也会受划分成员、交叉验证汇总方式和 SVR 网格影响。`--cv-agg pooled` 计算合并全部 OOF 误差后的 RMSE。`--cv-agg fold_weighted` 先按折算 RMSE，再按样本数平均。归档中的费米能阈值采用本仓库选取的分位数，形成能与费米能实验使用的单位也不同。[归档指标和实验设置](results/RESULTS.md) · [数学与交叉验证细节](docs/MATH_AND_PHYSICS.zh-CN.md) · [论文与实现审计](docs/ARCHITECTURE.md)

## 实现结构

```mermaid
flowchart LR
    A["基准表格及发布的嵌入<br/>或自定义 CSV 与 NumPy 数组"] --> B["读取数据<br/>校验并对齐特征与目标"]
    B --> C["确定留出集<br/>对训练池分配验证折"]
    C --> D["拟合预处理参数并选择回归器<br/>Ridge、SVR、Local Ridge、MLP"]
    D --> E["对留出集预测并合并各折输出"]
    E --> F["指标、预测数组与图表"]
    G["可选 Rust 数值内核"] -.-> D
    G -.-> E
```

| 模块 | 源码与说明 |
| --- | --- |
| 读取目标和嵌入、定义划分 | [`dgtl/data.py`](dgtl/data.py) · [`dgtl/splits.py`](dgtl/splits.py) |
| 预处理、调参、预测与评估 | [`dgtl/pipeline.py`](dgtl/pipeline.py) · [`dgtl/regressors.py`](dgtl/regressors.py) |
| 命令行、批量实验和报告 | [`dgtl/cli.py`](dgtl/cli.py) · [`dgtl/experiments.py`](dgtl/experiments.py) · [`dgtl/report.py`](dgtl/report.py) |
| 可选晶体图提取和 Rust 后端 | [`dgtl/extract/`](dgtl/extract/) · [`crates/`](crates/) · [`dgtl/_backend.py`](dgtl/_backend.py) |
| 数学推导、源码审计和交互图 | [数学原理](docs/MATH_AND_PHYSICS.zh-CN.md) · [架构与论文审计](docs/ARCHITECTURE.md) · [交互式 HTML 源文件](docs/architecture.html) |

核心回归器包括 Ridge、RBF／线性／多项式 SVR 和 Local Ridge。`mlp` 使用 scikit-learn 的 ReLU 模型，`mlp_softplus` 使用 NumPy 实现 Softplus、AdamW 和内部早停划分。公开数据的回归流程直接读取发布的数组。2026 年 12 月 10 日的检查中，可选 CPU 提取器成功加载三组旧版 OC20 权重。在抽取的十个结构上，新提取的 SchNet 和 DimeNet++ 相对已发布数组的最大 L2 相对误差约为 $`7 \times 10^{-6}`$ 和 $`3 \times 10^{-5}`$。CGCNN 的最大误差为 0.51，因此复现发布特征的实验时应使用原始数组。[嵌入提取指南](docs/EXTRACTION.md)

## 可选 Rust 加速

扩展需要 Python 3.10 或以上和兼容的 Rust 工具链，工作区声明最低 Rust 版本为 1.85。在当前 Python 环境构建后，可检查实际启用的后端。

```bash
python -m pip install "maturin>=1.7,<2"
maturin develop --release --locked -m crates/dgtl-py/Cargo.toml
python -m dgtl info
cargo test --locked -p dgtl-core --release
python -m pytest -q
python scripts/verify_math.py
python benchmarks/run_benchmarks.py --out work/benchmarks.json
```

设置 `DGTL_DISABLE_RUST=1` 可切回 NumPy 路径做对照。扩展用 PyO3 和 Rayon 加速 Local Ridge、核函数、Ridge 正则化路径的评分以及构图中的三元组计算。scikit-learn 的 SVR 优化仍由 libsvm 执行。

| 合成基准负载 | 历史 Windows 耗时（NumPy → Rust） | 本次 Linux 耗时（NumPy → Rust） |
| --- | ---: | ---: |
| Local Ridge 预测，1,800 个查询点、120 个近邻 | 13.48 s → 13.0 ms | 858 ms → 310 ms |
| Local Ridge 交叉验证，1,200 行、512 维特征 | 232.09 s → 562 ms | 9.91 s → 10.50 s |
| Ridge 交叉验证，201 个正则化系数 | 354 ms → 329 ms | 201 ms → 202 ms |
| RBF SVR 端到端，`medium` 网格 | 261 ms → 273 ms | 433 ms → 443 ms |

两列为各自环境中交替计时的中位数。历史运行来自报告有 32 个逻辑处理器的 Windows AMD64 机器。本次 Linux 运行使用配额为四个 vCPU 的 AMD EPYC 环境，OpenBLAS 和 Rayon 各用两个线程，采用当前的逐折预处理。Linux 上，单独的 Local Ridge 内核加速 2.77 倍，完整交叉验证反而略慢。本次记录的数值一致性检查中，最大差异为 $`9.59 \times 10^{-14}`$。耗时取决于负载、数值库、编译器与线程数。[历史 Windows 记录](benchmarks/results.json) · [本次 Linux 记录](benchmarks/results-linux-fold.json) · [性能测试脚本](benchmarks/run_benchmarks.py)

### 常见问题

| 现象 | 检查项 |
| --- | --- |
| 找不到数据或嵌入 | 运行下载脚本，再确认 `--data-dir` 指向包含 `lic/` 和 `aoi/` 的目录。 |
| CSV 和特征行数不同 | 从同一个有序材料列表导出两者，确认过滤、缺失值处理和排序同时应用于两者。 |
| 测试集为空或分组过少 | 先运行 `inspect`，核对单位、阈值与当前折数所需的独立分组数。 |
| `info` 仍显示 NumPy | 在当前 `python` 对应的环境安装 `dgtl_core`，并检查 `DGTL_DISABLE_RUST`。 |
| 批量实验内存不足 | 降低 `--jobs`，先运行单个配置。多进程并发时可限制 BLAS 和 Rayon 的线程数。 |
| 新实验指标与已发布的结果不同 | 核对预处理模式、数据版本、测试集成员、特征块、搜索网格及交叉验证汇总方式，并确认对照对象来自历史归档还是论文。 |

## 研究来源、引用与许可

本仓库独立实现并审计了 Sugiura 和 Mizoguchi 在 *Achieving Robust Extrapolation in Materials Property Prediction via Decoupled Transfer Learning* 中描述的下游方法，论文于 **2026 年 11 月 24 日**发表于 **PRX Intelligence 1(2), 023019**。架构审计记录了上游与本仓库的评估协议差异，并将主要方程对应到具体实现。[期刊论文](https://doi.org/10.1103/pbrg-x848) · [第 4 版补充材料](https://journals.aps.org/prxintelligence/supplemental/10.1103/pbrg-x848/Manuscript_Supplementary_TSugiura-Final_rev4.pdf) · [arXiv v1](https://arxiv.org/abs/2602.18054v1) · [作者实现](https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning) · [本仓库审计](docs/ARCHITECTURE.md)

研究指南记录了 2026 年 12 月 10 日核对的来源，并链接相关评估协议。MatUQ 提供了结构分布变化时的不确定性评估案例，Matbench Discovery 则提供了晶体稳定性筛选基准。[研究指南与相关工作](docs/RESEARCH.md)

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

使用实验结果时，请引用论文、所用数据集和仓库版本。仓库代码采用 MIT 许可证。按作者的数据声明，原始表格与发布的嵌入采用 CC BY 4.0。分享派生结果时请保留数据署名。[MIT 许可证](LICENSE) · [数据与第三方材料署名](NOTICE) · [LIC 数据记录](https://doi.org/10.6084/m9.figshare.26885734.v1) · [AoI 数据记录](https://zenodo.org/records/7659267)
