# Mathematical & Physical Foundations (`decoupled-gtl`)

> **Summary**: This monograph derives every mathematical representation, invariance law, kernel asymptotic, exact regularization path, doubly centered Gram solver, cross-validation Jensen inequality, and reliability diagnostic implemented in `dgtl` and its Rust (`dgtl_core`) acceleration engine, grounded in Sugiura & Mizoguchi (*PRX Intelligence* **1**, 023019, 2026) and verified numerically in [`scripts/verify_math.py`](../scripts/verify_math.py).

**Navigation**: [README (EN)](../README.md) · [简体中文 README](../README.zh-CN.md) · [简体中文数学专著](MATH_AND_PHYSICS.zh-CN.md) · [Architecture & Audit](ARCHITECTURE.md)

---

## Contents

1. [Why End-to-End GNNs Collapse Under Extrapolation vs. Decoupled Transfer Learning](#1-why-end-to-end-gnns-collapse-under-extrapolation-vs-decoupled-transfer-learning)
2. [Frozen Pretrained Crystal Graph Representations (OC20 S2EF)](#2-frozen-pretrained-crystal-graph-representations-oc20-s2ef)
3. [Leakage-Free Evaluation Geometry & Jensen's Inequality in CV](#3-leakage-free-evaluation-geometry--jensens-inequality-in-cv)
4. [Exact Ridge Regularization Path via Primal/Dual Eigendecomposition](#4-exact-ridge-regularization-path-via-primaldual-eigendecomposition)
5. [Kernel SVR & RKHS Extrapolation Asymptotics](#5-kernel-svr--rkhs-extrapolation-asymptotics)
6. [Similarity-Based Local Ridge & Doubly-Centered Gram Cholesky Theorem](#6-similarity-based-local-ridge--doubly-centered-gram-cholesky-theorem)
7. [Softplus Neural Head & Extrapolation Quantifiers](#7-softplus-neural-head--extrapolation-quantifiers)
8. [Applicability-Domain Reliability Diagnostics (Paper Sec. IV E)](#8-applicability-domain-reliability-diagnostics-paper-sec-iv-e)
9. [Theorem ↔ Code ↔ Numerical Verification Matrix](#9-theorem--code--numerical-verification-matrix)

---

## 1. Why End-to-End GNNs Collapse Under Extrapolation vs. Decoupled Transfer Learning

Consider predicting a scalar DFT crystalline property $`y(\mathcal{C}) \in \mathbb{R}`$ (formation energy per atom $`E_{\mathrm{form}}`$ or Fermi energy $`E_{\mathrm{F}}`$) from a periodic crystal structure $`\mathcal{C} = (\mathbf{A}, \mathbf{R}, \mathbf{Z})`$, where $`\mathbf{A} \in \mathbb{R}^{3\times 3}`$ is the Bravais lattice matrix, $`\mathbf{R} \in \mathbb{R}^{N\times 3}`$ are atomic coordinates, and $`\mathbf{Z} \in \mathbb{N}^N`$ are atomic numbers.

In **end-to-end graph neural network (GNN) fine-tuning**, parameters split into a message-passing encoder $`\phi_\theta(\mathcal{C}) \in \mathbb{R}^d`$ and a prediction head $`f_\psi: \mathbb{R}^d \to \mathbb{R}`$, jointly minimizing empirical risk over a downstream training pool $`\mathcal{D}_{\mathrm{pool}}`$ with target range $`[y_{\min}, y_{\max}]`$:

```math
\min_{\theta, \psi} \frac{1}{\lvert \mathcal{D}_{\mathrm{pool}} \rvert}
\sum_{(\mathcal{C}_i, y_i) \in \mathcal{D}_{\mathrm{pool}}}
\mathcal{L}\big(f_\psi(\phi_\theta(\mathcal{C}_i)),\, y_i\big).
```

When $`\theta`$ adapts jointly to $`\mathcal{D}_{\mathrm{pool}}`$, gradient updates contract representation manifolds toward training-distribution variance and reshape hidden weights to match the observed label range $`[y_{\min}, y_{\max}]`$. For an out-of-distribution (OOD) test crystal $`\mathcal{C}^*`$ with $`y(\mathcal{C}^*) > y_{\max}`$ or unseen host coordination, end-to-end CGCNN predictions collapse back toward $`[y_{\min}, y_{\max}]`$ (yielding AoI temporal extrapolation RMSE $`2.778\text{ eV/atom}`$ on MP21).

**Decoupled Transfer Learning** breaks this representation–target coupling by freezing pretrained OC20 S2EF encoders $`\phi_1, \phi_2, \phi_3`$ and learning only a low-complexity second-stage map $`g_\beta`$ on the concatenated fixed representation $`\mathbf{x}(\mathcal{C}) = [\phi_1(\mathcal{C});\, \phi_2(\mathcal{C});\, \phi_3(\mathcal{C})] \in \mathbb{R}^{2304}`$:

```math
\hat{y}(\mathcal{C}) = \mu_{\mathrm{pool}} + \sigma_{\mathrm{pool}}\, g_{\hat{\beta}}\!\big(\mathcal{S}_{\mathrm{pool}}(\mathbf{x}(\mathcal{C}))\big),
```

where $`\mathcal{S}_{\mathrm{pool}}`$ and $`(\mu_{\mathrm{pool}}, \sigma_{\mathrm{pool}})`$ depend **strictly on non-test data**.

---

## 2. Frozen Pretrained Crystal Graph Representations (OC20 S2EF)

In `dgtl/extract/graph.py` and `dgtl/extract/models.py`, every periodic crystal $`\mathcal{C}`$ is converted into a directed neighbor graph $`\mathcal{G} = (\mathcal{V}, \mathcal{E})`$ under periodic boundary conditions (PBC) with cutoff $`r_c = 6.0\,\text{\AA}`$ and per-center neighbor cap $`k_{\max} = 50`$:

```math
\mathbf{v}_{j\to i} = \mathbf{r}_j + \mathbf{n}_{ji}\mathbf{A} - \mathbf{r}_i,
\qquad
d_{ji} = \lVert \mathbf{v}_{j\to i} \rVert_2 \in (10^{-8},\, 6.0\,\text{\AA}].
```

For DimeNet++ angular message passing, non-backtracking edge triplets $`(k \to j \to i)`$ discard self-reversing periodic images $`k = i \wedge \mathbf{n}_{kj} = -\mathbf{n}_{ji}`$ and compute the bond angle $`\theta_{kji} \in [0, \pi]`$ via the numerically well-conditioned cross–dot arctangent:

```math
\theta_{kji} = \operatorname{atan2}\!\big(\lVert \mathbf{v}_{ji} \times \mathbf{v}_{kj} \rVert_2,\; \mathbf{v}_{ji} \cdot \mathbf{v}_{kj}\big).
```

Three OC20 S2EF encoders extract complementary atom-pooled invariants prior to their energy heads:

| Encoder | Inductive Bias | Graph Primitives | Readout Depth | Pooled Dimension |
| :--- | :--- | :--- | :--- | :--- |
| **CGCNN** | Local gated coordination | Atom $`Z_i`$ + Gaussian $`d_{ji}`$ (`100` RBF) | 3 gated conv layers | $`512`$ |
| **SchNet** | Continuous-filter radial interaction | Atom $`Z_i`$ + $`200`$ Gaussian radial filters | 5 interaction blocks | $`1024`$ |
| **DimeNet++** | Directional spherical-Bessel angles | Edge $`\mathbf{e}_{ji}`$ + non-backtracking triplets $`\theta_{kji}`$ | Embed + 3 blocks ($`4 \times 192`$) | $`768`$ |
| **3GNN Concat** | Multi-scale coordination + radial + angular | Concatenated atom-mean pooled vector | Fixed pre-head features | $`2304`$ |

**Proposition 2.1 (Euclidean & Supercell Invariance)**: Because $`d_{ji}`$, $`\theta_{kji}`$, and atom-mean pooling $`\frac{1}{N}\sum_{i=1}^N \mathbf{h}_i`$ depend solely on interatomic distances, angles, and atomic numbers invariant under lattice translations and $`m \times n \times p`$ periodic supercell replication, every extracted embedding $`\phi_m(\mathcal{C})`$ is $`SE(3)`$-invariant and unit-cell-replication invariant (verified in `tests/test_extract.py` and `verify_math.py` check `[17]`).

---

## 3. Leakage-Free Evaluation Geometry & Jensen's Inequality in CV

### 3.1 Six Deployment Splits and Pool-Only Scaling

`dgtl/splits.py` isolates test deployment regimes **before** any normalization or hyperparameter tuning:

1. **Interpolation (`random`)**: 5-fold random split (seed `3776`), holding out 1/5 as test.
2. **Structural Extrapolation (`group`)**: `GroupKFold(5)` on `Host_composition` (139 distinct host compositions on LIC, merging stacking polymorphs such as `C8Xabc` and `C8Xabcd` to eliminate structural leakage); validation folds also enforce `GroupKFold(4)`.
3. **Property Extrapolation (`target`)**: Strict threshold holdout $`y < y_{\mathrm{lo}}`$ or $`y > y_{\mathrm{hi}}`$.
4. **Coupled Extrapolation (`target_group`)**: Any host composition containing at least one structure with $`y < y_{\mathrm{lo}}`$ or $`y > y_{\mathrm{hi}}`$ is placed *entirely* in the test set, with grouped 4-fold CV on the remaining hosts.
5. **Temporal Extrapolation (`temporal`)**: Materials Project MP18 (`2,261` alloys, $`E_{\mathrm{form}} \in [-1.090, 1.575]`$) as non-test pool; MP21 additions (`5,539` alloys, extending up to $`4.416\text{ eV/atom}`$) as test set.
6. **Compositional Complexity (`nelements`)**: Train on unary/binary (`nelements <= 2`, `3,684` structures), test on ternary/quaternary (`4,116` structures).

Features undergo min–max scaling fit strictly on $`\mathcal{D}_{\mathrm{pool}}`$:

```math
\tilde{x}_j = \frac{x_j - \min_{i \in \mathrm{pool}} x_{ij}}{\max_{i \in \mathrm{pool}} x_{ij} - \min_{i \in \mathrm{pool}} x_{ij}},
\qquad
z_i = \frac{y_i - \mu_{\mathrm{pool}}}{\sigma_{\mathrm{pool}}}.
```

Importantly, OOD test features may exit $`[0, 1]^d`$ without clipping, preserving unbounded linear/extrapolative geometry.

### 3.2 Pooled OOF RMSE vs. Upstream Fold-Weighted RMSE (Jensen's Inequality)

Our audit of the authors' official code (`nmdl-mizo/decoupled-gnn-transfer-learning/src/dtl/training.py`) revealed a subtle difference in 4-fold cross-validation aggregation:

- **Pooled OOF RMSE** (`dgtl` default `cv_agg="pooled"`):

```math
\mathcal{L}_{\mathrm{pooled}} = \sqrt{\frac{1}{N_{\mathrm{pool}}} \sum_{k=1}^K \mathrm{SSE}_k}
= \sqrt{\sum_{k=1}^K w_k\, \mathrm{RMSE}_k^2},
\qquad w_k = \frac{n_k}{N_{\mathrm{pool}}}.
```

- **Fold-weighted RMSE** (upstream `src/dtl/training.py`, `dgtl` option `cv_agg="fold_weighted"`):

```math
\mathcal{L}_{\mathrm{fold}} = \sum_{k=1}^K w_k\, \mathrm{RMSE}_k.
```

**Theorem 3.1 (Jensen Gap in CV Model Selection)**: By strict convexity of $`t \mapsto t^2`$ and Cauchy–Schwarz,

```math
\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}},
\qquad
\mathcal{L}_{\mathrm{pooled}}^2 - \mathcal{L}_{\mathrm{fold}}^2
= \sum_{k=1}^K w_k \big(\mathrm{RMSE}_k - \mathcal{L}_{\mathrm{fold}}\big)^2 \ge 0.
```

Equality holds if and only if all validation folds have identical RMSE. Under heterogeneous grouped host splits (`group`, `target_group`), $`\mathcal{L}_{\mathrm{pooled}}`$ penalizes catastrophic-outlier hosts more heavily than $`\mathcal{L}_{\mathrm{fold}}`$, shifting selected regularization when validation losses vary sharply across host folds (verified in `verify_math.py` check `[12]`).

---

## 4. Exact Ridge Regularization Path via Primal/Dual Eigendecomposition

Let $`\mathbf{X}_{\mathrm{tr}} \in \mathbb{R}^{n \times d}`$ and $`\mathbf{z}_{\mathrm{tr}} \in \mathbb{R}^n`$ be training fold features and standardized targets, with centered design matrix $`\mathbf{X}_c = \mathbf{X}_{\mathrm{tr}} - \mathbf{1}\bar{\mathbf{x}}^\top`$ and $`\mathbf{z}_c = \mathbf{z}_{\mathrm{tr}} - \bar{z}\mathbf{1}`$. Unpenalized-intercept Ridge solves:

```math
\hat{\mathbf{w}}(\alpha) = \arg\min_{\mathbf{w} \in \mathbb{R}^d}
\Big\{\lVert \mathbf{X}_c \mathbf{w} - \mathbf{z}_c \rVert_2^2 + \alpha \lVert \mathbf{w} \rVert_2^2\Big\},
\qquad
\hat{b}(\alpha) = \bar{z} - \bar{\mathbf{x}}^\top \hat{\mathbf{w}}(\alpha).
```

Let $`\mathbf{X}_c = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top`$ be the thin SVD with singular values $`\sigma_m`$ and eigenvalues $`s_m = \sigma_m^2 \ge 0`$ of $`\mathbf{X}_c^\top \mathbf{X}_c`$. Writing $`\mathbf{c} = \mathbf{V}^\top \mathbf{X}_c^\top \mathbf{z}_c`$ and query projections $`\mathbf{Q} = (\mathbf{X}_q - \mathbf{1}\bar{\mathbf{x}}^\top)\mathbf{V}`$, the exact solution for any $`\alpha \ge 0`$ is obtained in $`O(n_{\mathrm{q}} r)`$ time without solving any linear system per $`\alpha`$:

```math
\hat{\mathbf{w}}(\alpha) = \mathbf{V}\operatorname{diag}\!\left(\frac{\mathbb{1}_{s_m > \tau}}{s_m + \alpha}\right)\mathbf{c},
\qquad
\hat{\mathbf{z}}_q(\alpha) = \mathbf{Q}\!\left[\frac{\mathbb{1}_{s_m > \tau}}{s_m + \alpha} \odot \mathbf{c}\right] + \bar{z}\mathbf{1},
```

where $`\tau = s_{\max}\max(n, d)\varepsilon_{\mathrm{mach}}`$.

- **Primal branch ($`n \ge d`$)**: diagonalizes $`d \times d`$ covariance $`\mathbf{X}_c^\top\mathbf{X}_c = \mathbf{V}\mathbf{S}\mathbf{V}^\top`$.
- **Dual branch ($`n < d`$)**: diagonalizes smaller $`n \times n`$ Gram matrix $`\mathbf{X}_c\mathbf{X}_c^\top = \mathbf{U}\mathbf{S}\mathbf{U}^\top`$ and recovers $`\mathbf{V} = \mathbf{X}_c^\top \mathbf{U}\mathbf{S}^{-1/2}`$.
- **Moore–Penrose limit ($`\alpha = 0`$)**: setting $`\alpha = 0`$ directly yields the minimum-$`\ell_2`$-norm least-squares solution $`\mathbf{X}_c^+\mathbf{z}_c`$.
- **Spectral shrinkage & degrees of freedom**: $`\lVert \hat{\mathbf{w}}(\alpha) \rVert_2`$ decreases strictly with $`\alpha`$ and the effective degrees of freedom equals $`\mathrm{df}(\alpha) = \sum_{s_m > \tau} \frac{s_m}{s_m + \alpha}`$ (verified in `verify_math.py` checks `[01]`–`[05]`).

---

## 5. Kernel SVR & RKHS Extrapolation Asymptotics

The $`\varepsilon`$-insensitive Support Vector Regression dual solves the convex QP over $`\mathbf{\alpha}, \mathbf{\alpha}^* \in [0, C]^n`$:

```math
\max_{\mathbf{\alpha}, \mathbf{\alpha}^* \in [0, C]^n}
-\frac{1}{2}(\mathbf{\alpha} - \mathbf{\alpha}^*)^\top \mathbf{K} (\mathbf{\alpha} - \mathbf{\alpha}^*)
- \varepsilon \sum_{i=1}^n (\alpha_i + \alpha_i^*)
+ \sum_{i=1}^n z_i(\alpha_i - \alpha_i^*)
\quad \text{s.t. } \mathbf{1}^\top(\mathbf{\alpha} - \mathbf{\alpha}^*) = 0,
```

giving predictor $`\hat{z}(\mathbf{x}) = \sum_{i=1}^n \beta_i K(\mathbf{x}, \mathbf{x}_i) + b`$ with $`\beta_i = \alpha_i - \alpha_i^*`$ and kernel scale $`\gamma = \big(d \cdot \operatorname{Var}(\mathbf{X}_{\mathrm{tr}})\big)^{-1}`$ (`gamma="scale"` in `scikit-learn` and `cuML`):

| Kernel | Formula $`K(\mathbf{x}, \mathbf{x}_i)`$ | Near-OOD Behavior | Far-OOD / Unseen Host Behavior |
| :--- | :--- | :--- | :--- |
| **RBF** (Paper default) | $`\exp(-\gamma \lVert \mathbf{x} - \mathbf{x}_i \rVert_2^2)`$ | Smooth local Taylor linear continuation | **Bounded**: decays smoothly toward $`b`$ as $`K \to 0`$ |
| **Linear** | $`\mathbf{x}^\top \mathbf{x}_i`$ | Exact global hyperplane | Unbounded along sparse feature directions (LIC coupled `0.770`) |
| **Polynomial (deg 3)** | $`(\gamma\,\mathbf{x}^\top \mathbf{x}_i)^3`$ | Aggressive AoI slope (`1.44`, OOD RMSE `0.578`) | Cubic amplification on shifted hosts (LIC coupled `0.476`) |

**Theorem 5.1 (RBF Near-Field Extrapolation vs. Far-Field Safety)**: Expanding $`\exp(-\gamma \lVert \mathbf{x} - \mathbf{x}_i \rVert_2^2)`$ around the support vector centroid $`\mathbf{x}_0`$ for small OOD displacements $`\delta = \mathbf{x} - \mathbf{x}_0`$ gives the first-order affine surrogate

```math
\hat{z}(\mathbf{x}_0 + \delta)
\approx \hat{z}(\mathbf{x}_0) - 2\gamma \sum_{i=1}^n \beta_i K(\mathbf{x}_0, \mathbf{x}_i)\,(\mathbf{x}_0 - \mathbf{x}_i)^\top \delta,
```

which faithfully extrapolates trends in **continuous** chemical/property neighborhoods while ensuring $`\lim_{\lVert \mathbf{x} - \mathbf{x}_i \rVert \to \infty} \hat{z}(\mathbf{x}) = b`$ prevents runaway spikes on discontinuous host jumps (verified in `verify_math.py` checks `[06]`–`[08]`).

---

## 6. Similarity-Based Local Ridge & Doubly-Centered Gram Cholesky Theorem

Following Lee *et al.* (*Mach. Learn. Sci. Technol.* 2025) as adapted in *PRX Intelligence* Sec. IV D, for each query $`\mathbf{x}_q`$ we select the $`n`$ nearest training neighbors $`\mathcal{N}_n(\mathbf{x}_q)`$ in Euclidean feature distance and solve a local Ridge problem centered on the neighborhood mean $`\bar{\mathbf{x}}_{\mathrm{nb}}`$.

Let $`\mathbf{K} = \mathbf{X}_{\mathrm{nb}}\mathbf{X}_{\mathrm{nb}}^\top \in \mathbb{R}^{n \times n}`$ be the sub-Gram slice extracted from the precomputed global Gram matrix $`\mathbf{G}_{\mathrm{tt}} = \mathbf{X}_{\mathrm{tr}}\mathbf{X}_{\mathrm{tr}}^\top`$, and let $`\mathbf{H}_n = \mathbf{I}_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top`$ be the centering projector ($`\mathbf{H}_n^2 = \mathbf{H}_n^\top = \mathbf{H}_n`$).

**Theorem 6.1 (Doubly-Centered Dual Gram Equivalence & SPD Guarantee)**: Define the doubly centered local Gram matrix and centered query vector:

```math
\mathbf{K}_c = \mathbf{H}_n \mathbf{K} \mathbf{H}_n
= \big(\mathbf{X}_{\mathrm{nb}} - \mathbf{1}\bar{\mathbf{x}}_{\mathrm{nb}}^\top\big)\big(\mathbf{X}_{\mathrm{nb}} - \mathbf{1}\bar{\mathbf{x}}_{\mathrm{nb}}^\top\big)^\top \succeq 0,
\qquad
\mathbf{k}_c = \mathbf{H}_n \big(\mathbf{k}_q - \tfrac{1}{n}\mathbf{K}\mathbf{1}\big).
```

For any $`\alpha_{\mathrm{eff}} = \max(\alpha, 10^{-10}) > 0`$, the regularized matrix $`\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}_n`$ is **strictly symmetric positive definite (SPD)**, admits a unique Cholesky factorization $`\mathbf{L}\mathbf{L}^\top`$, and the dual prediction

```math
\hat{z}_{\mathrm{local}}(\mathbf{x}_q) = \mathbf{k}_c^\top (\mathbf{K}_c + \alpha_{\mathrm{eff}}\mathbf{I}_n)^{-1}(\mathbf{z}_{\mathrm{nb}} - \bar{z}_{\mathrm{nb}}\mathbf{1}) + \bar{z}_{\mathrm{nb}}
```

is algebraically identical to fitting an explicit primal `Ridge(alpha)` on $`\mathbf{X}_{\mathrm{nb}} \in \mathbb{R}^{n \times 2304}`$ — reducing per-query cost from $`O(n^2 d)`$ ($`d=2304`$) to $`O(n^3)`$ ($`n \le 200`$) and enabling a **1,034.6× Rust speedup** in `dgtl_core::local_ridge_predict` (verified in `verify_math.py` checks `[09]`–`[11]`, `[18]`–`[19]`).

---

## 7. Softplus Neural Head & Extrapolation Quantifiers

In *PRX Intelligence* Sec. IV A & IV C, the second-stage MLP baseline applies three hidden layers `(512, 128, 128)` with smooth **Softplus** activations $`\phi_{\mathrm{sp}}(u) = \ln(1 + e^u)`$ trained via AdamW (`lr=1e-4`, batch size `32`, halving LR after 2 non-improving validation epochs, early stopping after 5). `dgtl` provides both the scikit-learn ReLU `mlp` and the pure-NumPy `mlp_softplus` using overflow-safe evaluation:

```math
\phi_{\mathrm{sp}}(u) = \operatorname{logaddexp}(0, u),
\qquad
\phi_{\mathrm{sp}}'(u) = \sigma(u) = \frac{1}{1 + e^{-u}}
\quad (\text{verified to } < 4\times 10^{-11}).
```

To diagnose **trend collapse vs. genuine extrapolation** hidden by aggregate RMSE, `dgtl/pipeline.py` introduces three out-of-range quantifiers over $`\mathcal{T}_{\mathrm{out}} = \{i \in \mathrm{test} : y_i \notin [y_{\min}^{\mathrm{pool}}, y_{\max}^{\mathrm{pool}}]\}`$:

```math
\beta_{\mathrm{OOD}} = \frac{\sum_{i \in \mathcal{T}_{\mathrm{out}}} (y_i - \bar{y}_{\mathrm{out}})(\hat{y}_i - \bar{\hat{y}}_{\mathrm{out}})}{\sum_{i \in \mathcal{T}_{\mathrm{out}}} (y_i - \bar{y}_{\mathrm{out}})^2},
```

where $`\beta_{\mathrm{OOD}} = 1.0`$ means undamped slope continuation and $`\beta_{\mathrm{OOD}} = 0.0`$ means flat clamping (AoI empirical slopes: `0.76` for `SchNet+DimeNet++`, `0.66` for `3GNN+SVR`, `0.53` for `3GNN+Ridge`, `0.10` for `Matminer+SVR`).

---

## 8. Applicability-Domain Reliability Diagnostics (Paper Sec. IV E)

Following *PRX Intelligence* Sec. IV E, post-hoc reliability scores without test labels are computed in `dgtl/pipeline.py` and accelerated in Rust:

1. **RBF-SVR Dissimilarity Score** (`dgtl_core::fused_rbf_from_gram`):

```math
s_{\mathrm{SVR}}(\mathbf{x}) = 1 - \max_{i \in \mathrm{train}} K_{\mathrm{RBF}}(\mathbf{x}, \mathbf{x}_i) \in [0, 1].
```

2. **Ridge Max Feature-Contribution Score** (`dgtl_core::ridge_max_contrib`):

```math
s_{\mathrm{Ridge}}(\mathbf{x}) = \max_{1 \le j \le d} \lvert \tilde{x}_j\, w_j \rvert.
```

Empirically across the 79 runs: $`s_{\mathrm{SVR}}`$ strongly correlates with absolute error on **property/temporal extrapolation** (AoI Pearson $`r = 0.822`$, `target[<0.5]` $`r = 0.821`$), whereas under **host-structure shifts** (`lic/eform/group`) $`s_{\mathrm{SVR}}`$ drops to $`r = 0.24`$. Conversely, on `lic/eform/target_group/ridge`, $`s_{\mathrm{Ridge}}`$ flags exploding linear weights on unseen hosts with Pearson $`r = 0.941`$ (`mean error > 1.5 eV/atom` when $`s_{\mathrm{Ridge}} > 1.7`$).

---

## 9. Theorem ↔ Code ↔ Numerical Verification Matrix

| Mathematical Statement | Python Implementation | Rust Kernel (`dgtl_core`) | `verify_math.py` Check |
| :--- | :--- | :--- | :--- |
| Primal/dual Ridge spectral path & shift invariance | `dgtl/regressors.py:RidgeSession` | `ridge_path.rs::ridge_path_cv_rmse` | `[01]`–`[05]`, `[21]` |
| Mercer PSD, `gamma='scale'`, RBF $`SE(d)`$ & Taylor/far-field asymptotics | `dgtl/regressors.py:SVRSession` | `kernels.rs::fused_rbf_from_gram` | `[06]`–`[08]`, `[20]` |
| Doubly-centered Gram PSD & dual-to-primal Local Ridge | `dgtl/regressors.py:LocalRidgeSession` | `local_ridge.rs::local_ridge_predict` | `[09]`–`[11]`, `[18]`–`[19]` |
| CV Jensen gap ($`\mathcal{L}_{\mathrm{fold}} \le \mathcal{L}_{\mathrm{pooled}}`$) & pool-only scaling | `dgtl/pipeline.py:run`, `dgtl/splits.py` | `ridge_path.rs` (`fold_weighted`) | `[12]`–`[14]` |
| OOD slope quantifier & Softplus stability | `dgtl/pipeline.py`, `MLPSoftplusSession` | — | `[15]`–`[16]` |
| Periodic triplets & $`SO(3)`$ bond-angle invariance | `dgtl/extract/graph.py:triplets` | `triplets.rs::build_triplets` | `[17]`, `[23]` |
| Sec. IV E diagnostics & 79-run published-vs-reproduced audit | `dgtl/pipeline.py`, `results/summary.json` | `ridge_max_contrib`, `fused_rbf` | `[22]`, `[24]` |
