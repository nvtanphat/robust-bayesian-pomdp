# G5 — Failure Mechanism Analysis

Last updated: 2026-12-08  
Artifacts:
- [p3o_g1_g3_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g1_g3_screen/p3o_g1_g3_results.json)
- [p3o_g4_asg_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g4_asg_pilot/p3o_g4_asg_results.json)
- [g5_g6_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g5_g6_diagnostics/g5_g6_results.json)
- [g5_g6_diagnostics.py](file:///d:/Hoc-Bayesian/DOAN/src/g5_g6_diagnostics.py)
- Figures: [g5_ess_blindness_scatter.png](file:///d:/Hoc-Bayesian/DOAN/research/figures/g5_ess_blindness_scatter.png), [g5_trajectory_failure.png](file:///d:/Hoc-Bayesian/DOAN/research/figures/g5_trajectory_failure.png)

## 1. H1 Verification — ESS Blindness Under Misspecification

### 1.1 P3O G3/G4 Artifact Correlation Analysis (`1024` trajs × `2` seeds per condition)
Across all `standard_bayes` runs in `p3o_g1_g3_results.json` and `p3o_g4_asg_results.json`:

| Scope | $n$ | ESS/N Range | Belief RMSE Range | Pearson $r(\text{ESS}, \text{RMSE})$ | $p$-value | Spearman $\rho(\text{ESS}, \text{RMSE})$ | Pearson $r(\text{ESS}, \text{Collapse})$ |
|---|---|---|---|---|---|---|---|
| `LightDark2D` | 20 | `0.824 – 0.856` | `1.128 – 2.795` | `+0.378` | `0.100` | `+0.540` (`p=0.014`) | `+0.363` (`p=0.116`) |
| `Triangulation` | 20 | `0.766 – 0.842` | `10.119 – 15.890` | `-0.829` | `6.2e-6` | `-0.871` (`p=6.0e-7`) | `-0.071` (`p=0.766`) |
| **Overall** | **40** | **`0.766 – 0.856`** | **`1.128 – 15.890`** | **`-0.772`** | **`5.4e-9`** | **`-0.709`** | **`-0.072` (`p=0.660`)** |

**Key Finding:**
- On `LightDark2D`, ESS/N remains tightly clustered in `[0.824, 0.856]` across *all* corruption regimes, even as `scale_mismatch_3x` drives collapse rate from `0.195–0.203` to **`0.968–0.985`** and belief RMSE from `1.128` to `2.795`. The correlation between ESS and RMSE is even *positive* (`+0.378`), meaning higher ESS gives a false sense of health.
- Overall across both environments, ESS has **zero correlation with collapse rate** (`r = -0.072, p = 0.660`).

### 1.2 Per-Timestep `LightDark2D` Mechanism (`150` paired episodes × `30` steps, $M=64$ particles)
Using a fixed active-sensing PD benchmark trajectory (`g5_g6_diagnostics.py`) with `standard_bayes`:

| Regime | Return | Success | ESS/N | State RMSE | State MAE | Pred NLL | Post Std | 90% Cov | Step $r(\text{ESS}, \text{RMSE})$ |
|---|---|---|---|---|---|---|---|---|---|
| `clean` | `-28.37` | `0.067` | `0.788` | `0.974` | `0.409` | `5.78` | `0.356` | `0.607` | `+0.068` |
| `outlier_10pct` | `-30.03` | `0.080` | `0.791` | `1.121` | `0.473` | `5.56` | `0.361` | `0.541` | `+0.142` |
| `outlier_20pct` | `-30.91` | `0.093` | `0.794` | `1.208` | `0.506` | `6.36` | `0.368` | `0.508` | `+0.149` |
| `student_t_df2.5` | `-79.03` | `0.033` | `0.756` | `1.780` | `0.768` | `22.89` | `0.326` | `0.324` | `+0.063` |
| `scale_mismatch_3x` | `-184.89` | `0.000` | `0.731` | `3.165` | `1.391` | `64.16` | `0.246` | `0.148` | `+0.003` |

**Why ESS Fails While Predictive NLL Explodes:**
Under `scale_mismatch_3x`, `pred_nll` jumps $11\times$ (`5.78 -> 64.16`) and 90% credible coverage collapses (`0.607 -> 0.148`) with overconfident `post_std` shrinking (`0.356 -> 0.246`), yet `ess` barely moves (`0.788 -> 0.731`) and step-level correlation `r(ESS, RMSE)` is `+0.003`. Because softmax normalization cancels any common additive shift in log-likelihoods across particles, when all particles are similarly shocked by misspecified scale, ESS stays high while the filter locks onto whichever random particle happened to sit closest to the noisy observation.

## 2. H2 Nuance — Static Robustifiers on Trained `P3O` vs Fixed Policy
- On trained **`P3O (attention)`** (`p3o_g4_asg_results.json`), `standard_bayes` is well-matched on `LightDark2D` (`-11.17` clean, `-11.89` `outlier_10pct`, `-12.74` `outlier_20pct`), whereas static `student_t_nu2.5` (`-13.16 / -14.36 / -15.78`) and `tempered_a0.25` (`-13.20 / -13.19 / -13.15`) **degrade** performance.
- On the fixed suboptimal PD trajectory (`ld2d_g5_trajectories`), `standard_bayes` with $M=64$ already suffers mild particle impoverishment (`cov90=0.607`), so `student_t_nu2.5` (`cov90=0.702`) happens to help there. This confirms that **H2 (the robustness–information trade-off) must be evaluated specifically on trained active-perception policies (`Protocol A` & `Protocol B` in G9)** rather than only on open-loop trajectories.
