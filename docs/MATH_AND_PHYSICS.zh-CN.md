# 数学与物理原理专著（`decoupled-gtl`）

> **摘要**：本专著从第一性原理出发，系统推导 `dgtl` 及其 Rust 加速引擎（`dgtl_core`）中的晶体图几何表示、无泄漏交叉验证划分、Jensen 不等式、精确 Ridge 谱正则路径、RBF/线性/多项式核 SVR 的外推渐近性、双中心化局部 Ridge 的 Cholesky 正定性定理、数值稳定 Softplus 神经网络以及 Sec. IV E 可靠性诊断。全文结论对照 Sugiura & Mizoguchi（*PRX Intelligence* **1**, 023019, 2026），并由 [`scripts/verify_math.py`](../scripts/verify_math.py) 逐项完成 24 项独立数值核验。

**阅读导航**: [English README](../README.md) · [简体中文 README](../README.zh-CN.md) · [English Math Monograph](MATH_AND_PHYSICS.md) · [系统架构与源码审计](ARCHITECTURE.md)

---

## 目录

1. [为什么端到端 GNN 在外推时会崩塌，而解耦迁移学习能够外推？](#1-为什么端到端-gnn-在外推时会崩塌而解耦迁移学习能够外推)
2. [冻结的 OC20 预训练晶体图表示与等变不变量](#2-冻结的-oc20-预训练晶体图表示与等变不变量)
3. [无泄漏评测几何与交叉验证中的 Jensen 不等式](#3-无泄漏评测几何与交叉验证中的-jensen-不等式)
4. [基于原问题/对偶特征分解的精确 Ridge 正则化路径](#4-基于原问题对偶特征分解的精确-ridge-正则化路径)
5. [核 SVR 与 RKHS 外推渐近行为分析](#5-核-svr-与-rkhs-外推渐近行为分析)
6. [相似度局部 Ridge 与双中心化 Gram 矩阵 Cholesky 定理](#6-相似度局部-ridge-与双中心化-gram-矩阵-cholesky-定理)
7. [Softplus 神经网络回归头与范围外量化指标](#7-softplus-神经网络回归头与范围外量化指标)
8. [适用域可靠性诊断（论文第 IV.E 节）](#8-适用域可靠性诊断论文第-ive-节)
9. [定理 ↔ 代码 ↔ 数值验证对照矩阵](#9-定理--代码--数值验证对照矩阵)

---

## 1. 为什么端到端 GNN 在外推时会崩塌，而解耦迁移学习能够外推？

考虑从周期性晶体结构 $`\mathcal{C} = (\mathbf{A}, \mathbf{R}, \mathbf{Z})`$ 预测标量 DFT 材料性质 $`y(\mathcal{C}) \in \mathbb{R}`$（例如每原子形成能 $`E_{\mathrm{form}}`$ 或费米能 $`E_{\mathrm{F}}`$），其中 $`\mathbf{A} \in \mathbb{R}^{3\times 3}`$ 为晶格矩阵，$`\mathbf{R} \in \mathbb{R}^{N\times 3}`$ 为原子笛卡尔坐标，$`\mathbf{Z} \in \mathbb{N}^N`$ 为原子序数。

在**端到端 GNN 微调**中，网络由消息传递编码器 $`\phi_\theta(\mathcal{C}) \in \mathbb{R}^d`$ 与预测头 $`f_\psi: \mathbb{R}^d \to \mathbb{R}`$ 联合构成，并在下游训练池 $`\mathcal{D}_{\mathrm{pool}}`$（目标值范围 $`[y_{\min}, y_{\max}]`$）上共同最小化经验损失：

```math
\min_{\theta, \psi} \frac{1}{\lvert \mathcal{D}_{\mathrm{pool}} \rvert}
\sum_{(\mathcal{C}_i, y_i) \in \mathcal{D}_{\mathrm{pool}}}
\mathcal{L}\big(f_\psi(\phi_\theta(\mathcal{C}_i)),\, y_i\big).
```

由于 $`\theta`$ 与 $`\psi`$ 同步更新，编码器学到的原子几何特征会紧密耦合到下游目标值分布区间 $`[y_{\min}, y_{\max}]`$。当遇到越界样本 $`y(\mathcal{C}^*) > y_{\max}`$ 或未见过的新宿主结构时，端到端微调后的表示流形发生收缩，预测值整体塌缩回训练集区间内部（论文表 II 显示端到端 CGCNN 在 AoI 时间外推区域的 RMSE 高达 $`2.778\text{ eV/atom}`$）。

**解耦式迁移学习（Decoupled Transfer Learning）** 彻底切断“结构表示学习”与“目标值分布拟合”之间的梯度耦合：先用冻结的 OC20 预训练 GNN 提取通用结构向量 $`\mathbf{x}(\mathcal{C}) = [\phi_1(\mathcal{C});\, \phi_2(\mathcal{C});\, \phi_3(\mathcal{C})] \in \mathbb{R}^{2304}`$，再在其上训练轻量级第二阶段回归器 $`g_{\hat{\beta}}`$：

```math
\hat{y}(\mathcal{C}) = \mu_{\mathrm{pool}} + \sigma_{\mathrm{pool}}\, g_{\hat{\beta}}\!\big(\mathcal{S}_{\mathrm{pool}}(\mathbf{x}(\mathcal{C}))\big),
```

其中归一化器 $`\mathcal{S}_{\mathrm{pool}}`$ 与标准化统计量 $`(\mu_{\mathrm{pool}}, \sigma_{\mathrm{pool}})`$ **严格只从非测试集训练池估计**。

---

## 2. 冻结的 OC20 预训练晶体图表示与等变不变量

在 `dgtl/extract/graph.py` 与 `dgtl/extract/models.py` 中，每个周期性晶体在截断半径 $`r_c = 6.0\,\text{\AA}`$、单原子最大近邻数 $`k_{\max} = 50`$ 的周期边界条件（PBC）下构造有向图 $`\mathcal{G} = (\mathcal{V}, \mathcal{E})`$：

```math
\mathbf{v}_{j\to i} = \mathbf{r}_j + \mathbf{n}_{ji}\mathbf{A} - \mathbf{r}_i,
\qquad
d_{ji} = \lVert \mathbf{v}_{j\to i} \rVert_2 \in (10^{-8},\, 6.0\,\text{\AA}].
```

针对 DimeNet++ 的三体角度消息传递，模块构造无回溯边三元组 $`(k \to j \to i)`$（剔除同一周期镜像的反向边 $`k = i \wedge \mathbf{n}_{kj} = -\mathbf{n}_{ji}`$），利用数值稳定的叉乘–点乘反正切精确计算键角 $`\theta_{kji} \in [0, \pi]`$：

```math
\theta_{kji} = \operatorname{atan2}\!\big(\lVert \mathbf{v}_{ji} \times \mathbf{v}_{kj} \rVert_2,\; \mathbf{v}_{ji} \cdot \mathbf{v}_{kj}\big).
```

三个 OC20 S2EF 预训练编码器分别在各自能量回归头之前截断并按原子平均池化：

| 编码器 | 归纳偏置 | 几何基元 | 提取层深度 | 嵌入维度 |
| :--- | :--- | :--- | :--- | :--- |
| **CGCNN** | 局域门控配位卷积 | 原子序数 $`Z_i`$ + 100 维高斯基 $`d_{ji}`$ | 3 层门控图卷积 | $`512`$ |
| **SchNet** | 连续滤波径向相互作用 | 原子 $`Z_i`$ + 200 维连续径向滤波 | 5 个相互作用块 | $`1024`$ |
| **DimeNet++** | 方向角球贝塞尔消息传递 | 有向边 $`\mathbf{e}_{ji}`$ + 无回溯三元组角 $`\theta_{kji}`$ | 嵌入块 + 3 交互块（$`4\times 192`$） | $`768`$ |
| **三模型拼接** | 配位 + 径向 + 角度互补空间 | 原子均值池化后拼接 | 冻结预训练特征 | $`2304`$ |

**命题 2.1（欧氏刚体不变性与超胞不变性）**：由于距离 $`d_{ji}`$、角度 $`\theta_{kji}`$ 以及全晶体原子平均池化 $`\frac{1}{N}\sum_{i=1}^N \mathbf{h}_i`$ 仅依赖于相对几何与化学种类，任一冻结特征 $`\phi_m(\mathcal{C})`$ 均严格满足 $`SE(3)`$ 刚体旋转平移不变性以及 $`m\times n\times p`$ 周期超胞扩展不变性（已在 `tests/test_extract.py` 及 `verify_math.py` 第 `[17]` 项通过数值验证）。

---

## 3. 无泄漏评测几何与交叉验证中的 Jensen 不等式

### 3.1 六种部署划分协议与仅训练池缩放

`dgtl/splits.py` 严格按照部署场景先行划出测试集，再切分内部验证折：

1. **随机内插（`random`）**：五折随机划分（随机种子 `3776`），取末折作测试集。
2. **结构外推（`group`）**：按 `Host_composition` 执行 `GroupKFold(5)`（LIC 共 `139` 个宿主组，将 `C8Xabc` 与 `C8Xabcd` 等堆垛同分异构体合并同组以防结构泄漏）；内部验证折同样强制 `GroupKFold(4)`。
3. **性质外推（`target`）**：严格越界划分 $`y < y_{\mathrm{lo}}`$ 或 $`y > y_{\mathrm{hi}}`$ 进测试集。
4. **耦合外推（`target_group`）**：只要某个宿主组内任一结构越界，该宿主组**整体**进入测试集，剩余宿主组继续按组做 4 折交叉验证。
5. **时间外推（`temporal`）**：MP18（`2,261` 个合金，$`E_{\mathrm{form}} \in [-1.090, 1.575]`$）作训练–验证池，MP21 新增结构（`5,539` 个，上探至 $`4.416\text{ eV/atom}`$）作测试集。
6. **组成复杂度外推（`nelements`）**：用一元/二元体系（`3,684` 个）预测三元/四元体系（`4,116` 个）。

特征缩放在训练–验证池内完成，测试集不参与任何统计量计算，也不对越界后的特征做截断：

```math
\tilde{x}_j = \frac{x_j - \min_{i \in \mathrm{pool}} x_{ij}}{\max_{i \in \mathrm{pool}} x_{ij} - \min_{i \in \mathrm{pool}} x_{ij}},
\qquad
z_i = \frac{y_i - \mu_{\mathrm{pool}}}{\sigma_{\mathrm{pool}}}.
```

### 3.2 总体 OOF RMSE vs 上游逐折加权 RMSE（Jensen 不等式）

在审计作者官方仓库 `nmdl-mizo/decoupled-gnn-transfer-learning/src/dtl/training.py` 时，我们发现一处微妙的交叉验证汇总公式差异：

- **总体合并 OOF RMSE**（`dgtl` 默认 `cv_agg="pooled"`）：

```math
\mathcal{L}_{\mathrm{pooled}} = \sqrt{\frac{1}{N_{\mathrm{pool}}} \sum_{k=1}^K \mathrm{SSE}_k}
= \sqrt{\sum_{k=1}^K w_k\, \mathrm{RMSE}_k^2},
\qquad w_k = \frac{n_k}{N_{\mathrm{pool}}}.
```

- **按样本数加权的逐折平均 RMSE**（作者上游代码，`dgtl` 提供 `cv_agg="fold_weighted"`）：

```math
\mathcal{L}_{\mathrm{fold}} = \sum_{k=1}^K w_k\, \mathrm{RMSE}_k.
```

**定理 3.1（交叉验证选参中的 Jensen 差距）**：由平方映射 $`t \mapsto t^2`$ 的严格凸性与 Cauchy–Schwarz 不等式可知：

```math
\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}},
\qquad
\mathcal{L}_{\mathrm{pooled}}^2 - \mathcal{L}_{\mathrm{fold}}^2
= \sum_{k=1}^K w_k \big(\mathrm{RMSE}_k - \mathcal{L}_{\mathrm{fold}}\big)^2 \ge 0.
```

当且仅当各验证折误差完全相等时取等号。在 LIC 分组外推（`group`、`target_group`）下各折难易度差异显著，$`\mathcal{L}_{\mathrm{pooled}}`$ 对高误差离群宿主施加二次方惩罚，因而可能选出与上游 `fold_weighted` 略有不同的正则化超参数（已在 `verify_math.py` 第 `[12]` 项验证）。

---

## 4. 基于原问题/对偶特征分解的精确 Ridge 正则化路径

设某训练折中心化后的特征矩阵为 $`\mathbf{X}_c = \mathbf{X}_{\mathrm{tr}} - \mathbf{1}\bar{\mathbf{x}}^\top \in \mathbb{R}^{n\times d}`$，目标向量中心化为 $`\mathbf{z}_c = \mathbf{z}_{\mathrm{tr}} - \bar{z}\mathbf{1}`$。无截距惩罚项的岭回归目标为：

```math
\hat{\mathbf{w}}(\alpha) = \arg\min_{\mathbf{w} \in \mathbb{R}^d}
\Big\{\lVert \mathbf{X}_c \mathbf{w} - \mathbf{z}_c \rVert_2^2 + \alpha \lVert \mathbf{w} \rVert_2^2\Big\},
\qquad
\hat{b}(\alpha) = \bar{z} - \bar{\mathbf{x}}^\top \hat{\mathbf{w}}(\alpha).
```

对 $`\mathbf{X}_c`$ 作紧 SVD $`\mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top`$（特征值 $`s_m = \sigma_m^2 \ge 0`$），令投影系数 $`\mathbf{c} = \mathbf{V}^\top \mathbf{X}_c^\top \mathbf{z}_c`$ 与查询投影 $`\mathbf{Q} = (\mathbf{X}_q - \mathbf{1}\bar{\mathbf{x}}^\top)\mathbf{V}`$，即可由**单次特征分解**并行求得所有 201 个 $`\alpha \in [0, 10]`$ 的精确解析解：

```math
\hat{\mathbf{w}}(\alpha) = \mathbf{V}\operatorname{diag}\!\left(\frac{\mathbb{1}_{s_m > \tau}}{s_m + \alpha}\right)\mathbf{c},
\qquad
\hat{\mathbf{z}}_q(\alpha) = \mathbf{Q}\!\left[\frac{\mathbb{1}_{s_m > \tau}}{s_m + \alpha} \odot \mathbf{c}\right] + \bar{z}\mathbf{1},
```

其中截断阈值为 $`\tau = s_{\max}\max(n, d)\varepsilon_{\mathrm{mach}}`$。当 $`n \ge d`$ 时分解 $`d \times d`$ 协方差阵，当 $`n < d`$ 时分解 $`n \times n`$ 对偶 Gram 阵并用 $`\mathbf{V} = \mathbf{X}_c^\top \mathbf{U}\mathbf{S}^{-1/2}`$ 还原特征向量；当 $`\alpha = 0`$ 时自动退化为 Moore–Penrose 最小范数广义逆解。有效自由度满足 $`\mathrm{df}(\alpha) = \sum_{s_m > \tau} \frac{s_m}{s_m + \alpha}`$，且 $`\lVert \hat{\mathbf{w}}(\alpha) \rVert_2`$ 严格单调递减（`verify_math.py` 第 `[01]`–`[05]` 项）。

---

## 5. 核 SVR 与 RKHS 外推渐近行为分析

$`\varepsilon`$-不敏感支持向量回归的对偶凸二次规划为：

```math
\max_{\mathbf{\alpha}, \mathbf{\alpha}^* \in [0, C]^n}
-\frac{1}{2}(\mathbf{\alpha} - \mathbf{\alpha}^*)^\top \mathbf{K} (\mathbf{\alpha} - \mathbf{\alpha}^*)
- \varepsilon \sum_{i=1}^n (\alpha_i + \alpha_i^*)
+ \sum_{i=1}^n z_i(\alpha_i - \alpha_i^*)
\quad \text{s.t. } \mathbf{1}^\top(\mathbf{\alpha} - \mathbf{\alpha}^*) = 0,
```

预测函数为 $`\hat{z}(\mathbf{x}) = \sum_{i=1}^n \beta_i K(\mathbf{x}, \mathbf{x}_i) + b`$（其中 $`\beta_i = \alpha_i - \alpha_i^*`$），核尺度遵循 `sklearn`/`cuML` 的 `gamma="scale"` 定义 $`\gamma = \big(d \cdot \operatorname{Var}(\mathbf{X}_{\mathrm{tr}})\big)^{-1}`$：

| 核函数 | 表达式 $`K(\mathbf{x}, \mathbf{x}_i)`$ | 近邻外推表现 | 远距离 / 跨宿主行为 |
| :--- | :--- | :--- | :--- |
| **RBF**（论文默认） | $`\exp(-\gamma \lVert \mathbf{x} - \mathbf{x}_i \rVert_2^2)`$ | Taylor 一阶线性外推保持趋势 | **天然有界**：$`K \to 0`$ 使预测安全收缩至偏置 $`b`$ |
| **Linear** | $`\mathbf{x}^\top \mathbf{x}_i`$ | 全局超平面 | 跨宿主方向特征放大引发爆炸（LIC 耦合 RMSE `0.770`） |
| **Poly（3 次）** | $`(\gamma\,\mathbf{x}^\top \mathbf{x}_i)^3`$ | AoI 范围外斜率 `1.44`（RMSE `0.578`） | 跨宿主三次方失稳（LIC 耦合 RMSE 恶化至 `0.476`） |

**定理 5.1（RBF 近场线性延拓与远场安全性）**：在支持向量邻域 $`\mathbf{x}_0`$ 处对微小外推位移 $`\delta = \mathbf{x} - \mathbf{x}_0`$ 作 Taylor 展开：

```math
\hat{z}(\mathbf{x}_0 + \delta)
\approx \hat{z}(\mathbf{x}_0) - 2\gamma \sum_{i=1}^n \beta_i K(\mathbf{x}_0, \mathbf{x}_i)\,(\mathbf{x}_0 - \mathbf{x}_i)^\top \delta,
```

可见只要 $`\mathbf{x}`$ 处于连续化学邻域内，RBF 即可平滑外推；而一旦遇到不连续的陌生宿主，$`\lim_{\lVert \mathbf{x}-\mathbf{x}_i\rVert\to\infty}\hat{z}(\mathbf{x})=b`$ 自动防止无界预测发散（`verify_math.py` 第 `[06]`–`[08]` 项）。

---

## 6. 相似度局部 Ridge 与双中心化 Gram 矩阵 Cholesky 定理

依据论文第 IV.D 节（沿用 Lee 等人 2025 思路），对每个查询样本 $`\mathbf{x}_q`$ 选取距其最近的 $`n`$ 个训练样本 $`\mathcal{N}_n(\mathbf{x}_q)`$，在该局部邻域均值 $`\bar{\mathbf{x}}_{\mathrm{nb}}`$ 中心化后求解岭回归。设全局 Gram 矩阵切片为 $`\mathbf{K} = \mathbf{X}_{\mathrm{nb}}\mathbf{X}_{\mathrm{nb}}^\top \in \mathbb{R}^{n\times n}`$，中心化投影阵为 $`\mathbf{H}_n = \mathbf{I}_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top`$。

**定理 6.1（双中心化局部 Gram 正定性与对偶等价定理）**：定义双中心化 Gram 阵与中心化查询向量：

```math
\mathbf{K}_c = \mathbf{H}_n \mathbf{K} \mathbf{H}_n
= \big(\mathbf{X}_{\mathrm{nb}} - \mathbf{1}\bar{\mathbf{x}}_{\mathrm{nb}}^\top\big)\big(\mathbf{X}_{\mathrm{nb}} - \mathbf{1}\bar{\mathbf{x}}_{\mathrm{nb}}^\top\big)^\top \succeq 0,
\qquad
\mathbf{k}_c = \mathbf{H}_n \big(\mathbf{k}_q - \tfrac{1}{n}\mathbf{K}\mathbf{1}\big).
```

对任意 $`\alpha_{\mathrm{eff}} = \max(\alpha, 10^{-10}) > 0`$，正则化矩阵 $`\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}_n`$ **严格对称正定（SPD）**，具有唯一 Cholesky 分解 $`\mathbf{L}\mathbf{L}^\top`$，且对偶解

```math
\hat{z}_{\mathrm{local}}(\mathbf{x}_q) = \mathbf{k}_c^\top (\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}_n)^{-1}(\mathbf{z}_{\mathrm{nb}} - \bar{z}_{\mathrm{nb}}\mathbf{1}) + \bar{z}_{\mathrm{nb}}
```

与在 $`2304`$ 维空间直接拟合局部原问题 `Ridge(alpha)` 逐位等价，计算复杂度从每次查询 $`O(n^2 d)`$ 降为 $`O(n^3)`$（$`n \le 200`$），配合 Rust `dgtl_core::local_ridge_predict` 多线程原地 Cholesky 实现 **1,034.6× 实测加速**（`verify_math.py` 第 `[09]`–`[11]`、`[18]`–`[19]` 项）。

---

## 7. Softplus 神经网络回归头与范围外量化指标

论文第 IV.A/C 节对比的神经网络第二阶段头采用三层隐藏层 `(512, 128, 128)` 与 **Softplus** 激活函数 $`\phi_{\mathrm{sp}}(u) = \ln(1 + e^u)`$（AdamW 优化器，`lr=1e-4`，批大小 `32`，连续 2 轮验证 RMSE 不下降则学习率减半，连续 5 轮早停）。`dgtl` 在保留 scikit-learn ReLU `mlp` 的同时新增纯 NumPy 实现的 `mlp_softplus`：

```math
\phi_{\mathrm{sp}}(u) = \operatorname{logaddexp}(0, u),
\qquad
\phi_{\mathrm{sp}}'(u) = \sigma(u) = \frac{1}{1 + e^{-u}}
\quad (\text{中心有限差分验证精度 } < 4\times 10^{-11}).
```

为避免总 RMSE 掩盖外推崩塌，`dgtl/pipeline.py` 在越界测试集 $`\mathcal{T}_{\mathrm{out}} = \{i \in \mathrm{test} : y_i \notin [y_{\min}^{\mathrm{pool}}, y_{\max}^{\mathrm{pool}}]\}`$ 上额外计算**范围外回归斜率**：

```math
\beta_{\mathrm{OOD}} = \frac{\sum_{i \in \mathcal{T}_{\mathrm{out}}} (y_i - \bar{y}_{\mathrm{out}})(\hat{y}_i - \bar{\hat{y}}_{\mathrm{out}})}{\sum_{i \in \mathcal{T}_{\mathrm{out}}} (y_i - \bar{y}_{\mathrm{out}})^2}.
```

$`\beta_{\mathrm{OOD}} = 1.0`$ 代表预测趋势毫无衰减地延续至未知区域，$`0.0`$ 代表预测在边界附近趴平（AoI 实测斜率：`SchNet+DimeNet++` `0.76`、`3GNN+SVR` `0.66`、`3GNN+Ridge` `0.53`、`Matminer+SVR` 仅 `0.10`）。

---

## 8. 适用域可靠性诊断（论文第 IV.E 节）

依据论文第 IV.E 节，`dgtl` 在不依赖测试集真值的前提下为每个测试预测输出两类无标签可靠性诊断分数：

1. **RBF-SVR 不相似度分数**（由 `dgtl_core::fused_rbf_from_gram` 融合核计算直接给出）：

```math
s_{\mathrm{SVR}}(\mathbf{x}) = 1 - \max_{i \in \mathrm{train}} K_{\mathrm{RBF}}(\mathbf{x}, \mathbf{x}_i) \in [0, 1].
```

2. **Ridge 最大单特征贡献分数**（由 `dgtl_core::ridge_max_contrib` 并行计算）：

```math
s_{\mathrm{Ridge}}(\mathbf{x}) = \max_{1 \le j \le d} \lvert \tilde{x}_j\, w_j \rvert.
```

79 组实测实验表明：在**性质与时间外推**（如 AoI MP18→MP21）中 $`s_{\mathrm{SVR}}`$ 与绝对预测误差的 Pearson 相关高达 $`r = 0.822`$，可提前标记高风险极端相；而在**跨宿主结构外推**（LIC `group`）中 $`s_{\mathrm{SVR}}`$ 相关性降为 $`0.24`$，但 Ridge 在耦合外推下的诊断分数 $`s_{\mathrm{Ridge}}`$ 与误差相关性高达 $`r = 0.941`$，精准暴露线性模型在陌生宿主上的权重放大失效集群。

---

## 9. 定理 ↔ 代码 ↔ 数值验证对照矩阵

| 数学结论 | Python 模块实现 | Rust 核心实现 (`dgtl_core`) | `verify_math.py` 检查项 |
| :--- | :--- | :--- | :--- |
| 原问题/对偶 Ridge 谱路径与平移不变性 | `dgtl/regressors.py:RidgeSession` | `ridge_path.rs::ridge_path_cv_rmse` | `[01]`–`[05]`, `[21]` |
| Mercer 正定性、`gamma='scale'`、RBF 近场/远场渐近 | `dgtl/regressors.py:SVRSession` | `kernels.rs::fused_rbf_from_gram` | `[06]`–`[08]`, `[20]` |
| 双中心化 Gram 正定性与局部 Ridge 对偶等价 | `dgtl/regressors.py:LocalRidgeSession` | `local_ridge.rs::local_ridge_predict` | `[09]`–`[11]`, `[18]`–`[19]` |
| CV Jensen 差距（$`\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}}`$）与无泄漏缩放 | `dgtl/pipeline.py:run`, `dgtl/splits.py` | `ridge_path.rs` (`fold_weighted`) | `[12]`–`[14]` |
| 范围外斜率量化指标与 Softplus 溢出稳定性 | `dgtl/pipeline.py`, `MLPSoftplusSession` | — | `[15]`–`[16]` |
| 周期三元组角度与 $`SO(3)`$ 旋转不变性 | `dgtl/extract/graph.py:triplets` | `triplets.rs::build_triplets` | `[17]`, `[23]` |
| Sec. IV.E 诊断与 79 组实测产物溯源审计 | `dgtl/pipeline.py`, `results/summary.json` | `ridge_max_contrib`, `fused_rbf` | `[22]`, `[24]` |
