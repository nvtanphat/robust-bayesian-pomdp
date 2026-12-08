# Pre-Registered CPU Pilot Protocol: `M4_decision_aware`

**Status:** EXECUTED -> **`NO-GO` (Stop & Retain `M2_asg_nis_dz` as Final Method; Do Not Run GPU)**  
**Date:** 2026-12-08  
**Results Artifact:** [`results/m4_cpu_pilot_results.json`](../../results/m4_cpu_pilot_results.json)  
**Preservation Rule:** `M2_asg_nis_dz` and all `G0–G12` artifacts remain unchanged. One-shot pilot only (no M5/M6).

## 1. Hypotheses
- **H_M4_pos:** Modulating `M2`'s acceptance thresholds with causal expected information gain $I_t^{\text{EIG}}$ and downstream action sensitivity $\Delta a_t(y_t)$ (`M4_decision_aware`) reduces clean light-strip false rejections (`frr_strip`), increases active information gain ($\Delta H$), and improves task return over `M2_asg_nis_dz` without losing robustness under outliers/scale mismatch.
- **H_M4_neg (Non-Identifiability Falsification):** Because moderate outliers also induce large $\Delta a_t(y_t)$ when state dispersion is high, `M4_decision_aware` either fails to outperform `M4_eig_only` (ablation without $\Delta a_t$) or degrades robustness under moderate corruption (`outlier_20pct`, `scale_2.5x`, `skewed_burst`) relative to `M2`.

## 2. Independent Closed-Loop Active-Perception Benchmark (CPU, `30` Independent Seeds `200..229`)
- **Environment:** Closed-loop 2D Heteroscedastic Light-Dark POMDP ($T=30$ steps, $M=64$ particles, initial state $s_0 \sim \mathcal{N}([1.5, 2.0], 0.8^2 I)$, light strip at $x=5.0$ with $\sigma(s) = 0.08 + 0.35|s_x - 5.0|^2$, goal at $(0, 0)$).
- **Closed-Loop Belief-Dependent Policy $\pi(b_t)$:** Information-seeking dual-control policy: when posterior std $\sqrt{\operatorname{tr}(\operatorname{Cov}(b_t))} > \sigma_{\text{thresh}} = 0.45$ and $t < 16$, steers toward the light strip $(5.0, \hat{y}_t)$ to acquire high-precision measurements; once localized ($\le 0.45$ or $t \ge 16$), steers directly to goal $(0, 0)$ with clipped step $\|a_t\| \le 0.50$. Reward: $-\|s_t\|_2^2 - 0.1\|a_t\|_2^2$ (terminal goal success: $\|s_T\|_2 < 0.8$).
- **Conditions (`5` Regimes):** `clean`, `outlier_20pct` ($\sigma_{\text{out}}=4.0$), `scale_mismatch_2.5x`, `student_t_df3`, `skewed_burst_t5_12` ($\text{bias}=2.0, \text{mult}=3.5$).
- **Comparators (`6` Filters):** `B0_standard_bayes`, `B2_student_t`, `B8_nis_iae_simple`, `M2_asg_nis_dz`, `M4_eig_only` ($\Delta a_t \equiv 1$, isolates EIG from action sensitivity), `M4_decision_aware` ($\lambda_{\text{dec}}=1.0, \kappa_{\text{fast}}=0.50, \kappa_{\text{slow}}=0.25$).
- **Metrics:** Expected cumulative return, `mean_euclidean_error`, cumulative `information_gain` ($\Delta H$ across episode), `light_strip_visit_rate` ($|s_x - 5.0| < 0.8$), `frr_strip` ($\alpha_t < 1$ at strip on `clean`), `cov90`, `success_rate`, and wall-clock overhead.

## 3. Pre-Registered GO / NO-GO Gate
- **GO to Kaggle T4:** `M4_decision_aware` (1) preserves `5%` clean non-inferiority vs `B0` on return & Euclidean error ($p < 0.05$), (2) achieves statistically significant improvement over `M2_asg_nis_dz` on **both** `information_gain` (or `frr_strip`) **and** cumulative `return` across $\ge 2$ conditions ($p < 0.05$ paired), AND (3) outperforms `M4_eig_only` (proving the gain comes from decision sensitivity $\Delta a_t$, not merely threshold relaxation).
- **NO-GO (Stop & Keep `M2` Final):** Otherwise, stop after this single pilot round and retain `M2_asg_nis_dz` as the final method.

## 4. Observed CPU Pilot Results (`30` Seeds `200..229`) & Final Verdict
- **`clean` (`5%` NI margin `= 8.27`):** `B0 = -165.39`, `M2 = -174.81` (`frr=0.047`), `M4_eig_only = -173.32`, `M4_decision_aware = -175.44` (`frr=0.014`, `M4 - B0 = -10.05`, **`p_ni = 0.586` FAIL**).
- **Paired `M4_decision_aware` vs `M2_asg_nis_dz` across all 5 regimes:**
  - `clean`: `ret diff = -0.63 (p=0.306)`, `ig diff = +0.01 (p=0.741)`
  - `outlier_20pct`: `ret diff = -3.61 (p=0.310)`, `ig diff = +0.07 (p=0.383)`
  - `scale_mismatch_2.5x`: `ret diff = +3.18 (p=0.233)`, `ig diff = +0.02 (p=0.474)`
  - `student_t_df3`: `ret diff = +1.17 (p=0.322)`, `ig diff = -0.06 (p=0.157)`
  - `skewed_burst_t5_12`: `ret diff = +0.17 (p=0.970)`, `ig diff = -0.07 (p=0.456)`
- **Paired `M4_decision_aware` vs `M4_eig_only`:** Zero statistically significant gain in any regime (`p >= 0.183`).
- **Verdict:** **`NO-GO`** — confirms **H_M4_neg** (non-identifiability between high-VoI clean observations and action-perturbing outliers). No GPU run triggered; `M2_asg_nis_dz` retained as final method.
