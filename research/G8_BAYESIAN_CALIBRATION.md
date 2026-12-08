# G8 — Bayesian Posterior Quality and Calibration (Synthetic Benchmark)

Last updated: 2026-12-08  
Artifacts:
- [g8_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/g8_calibration.py)
- [g8_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g8_calibration/g8_results.json)
- Figure: [g8_calibration_energy.png](file:///d:/Hoc-Bayesian/DOAN/research/figures/g8_calibration_energy.png)

## 1. Benchmark Design & Reference Posterior
- **Model:** 2D nonlinear heteroscedastic state-space model ($T=20$ steps, `15` episodes × `5` independent seeds = `1,500` posterior steps per regime, $M=128$ particles).
- **Reference Posterior:** `Oracle_M2048` ($M_{\text{ref}} = 2048$ particles using the true generative observation model per regime). *Limitation:* Because the nonlinear transition has no closed-form analytic posterior, `Oracle_M2048` has finite Monte Carlo error $O(M_{\text{ref}}^{-1/2})$; `Oracle_M128` is also reported at matched $M=128$.
- **Credible-Region Definition:** Weighted empirical marginal quantiles $[q_{(1-c)/2}, q_{(1+c)/2}]$ at levels $c \in \{0.50, 0.80, 0.90, 0.95\}$ averaged over both state dimensions. *Limitation:* Equal-tailed marginal intervals can over-cover or misrepresent multimodal posteriors; unimodal-to-mildly-skewed synthetic trajectories are verified here, while multimodal bearing-only trajectories (`Triangulation`) are evaluated separately.

## 2. Quantitative Results (Mean across 5 independent seeds)

| Regime | Filter | RMSE $\downarrow$ | CRPS $\downarrow$ | Energy Score $\downarrow$ | $W_1$ to Ref $\downarrow$ | 90% Cov (target 0.90) | Width90 (Sharpness) | Cal Error $\downarrow$ |
|---|---|---|---|---|---|---|---|---|
| **clean** | `B0_standard_bayes` | **`0.386`** | **`0.178`** | **`0.276`** | **`0.049`** | `0.881` | `0.993` | `0.026` |
| `clean` | `B2_student_t` | `0.427` | `0.200` | `0.307` | `0.114` | `0.873` | `1.041` | `0.032` |
| `clean` | `B3_beta_div` | `0.413` | `0.190` | `0.294` | `0.106` | `0.910` | `1.180` | `0.032` |
| `clean` | `B4_iae_scale` | `0.518` | `0.251` | `0.381` | `0.209` | `0.769` | `0.986` | `0.129` |
| `clean` | `B5_ess_tempering` | `0.389` | `0.179` | `0.278` | `0.059` | `0.887` | `1.004` | **`0.022`** |
| `clean` | `B7_wolf_imq` | `0.396` | `0.183` | `0.283` | `0.065` | `0.879` | `0.992` | `0.025` |
| `clean` | `M1_asg_v2` | `0.390` | `0.180` | `0.279` | `0.052` | **`0.889`** | `1.004` | `0.023` |
| **outlier_15pct** | `B0_standard_bayes` | `0.535` | `0.260` | `0.397` | `0.075` | `0.737` | `1.029` | `0.139` |
| `outlier_15pct` | `B2_student_t` | **`0.418`** | **`0.193`** | **`0.301`** | `0.247` | **`0.889`** | `1.098` | **`0.020`** |
| `outlier_15pct` | `B3_beta_div` | `0.443` | `0.201` | `0.311` | `0.195` | `0.904` | `1.251` | `0.027` |
| `outlier_15pct` | `B5_ess_tempering` | `0.429` | `0.197` | `0.306` | `0.139` | `0.842` | `1.046` | `0.052` |
| `outlier_15pct` | `M1_asg_v2` | `0.453` | `0.212` | `0.327` | `0.115` | `0.822` | `1.046` | `0.067` |
| **student_t_df2.5** | `B0_standard_bayes` | `0.668` | `0.335` | `0.506` | `0.340` | `0.642` | `1.036` | `0.233` |
| `student_t_df2.5` | `B2_student_t` | **`0.434`** | **`0.198`** | **`0.307`** | **`0.056`** | **`0.887`** | `1.116` | **`0.029`** |
| `student_t_df2.5` | `B3_beta_div` | `0.488` | `0.220` | `0.338` | `0.153` | `0.872` | `1.255` | `0.042` |
| `student_t_df2.5` | `M1_asg_v2` | `0.535` | `0.252` | `0.385` | `0.206` | `0.748` | `1.056` | `0.145` |
| **scale_mismatch_3x** | `B0_standard_bayes` | `1.487` | `0.846` | `1.248` | `1.005` | `0.215` | `1.063` | `0.605` |
| `scale_mismatch_3x` | `B2_student_t` | `0.821` | `0.405` | `0.605` | `0.488` | `0.597` | `1.276` | `0.286` |
| `scale_mismatch_3x` | `B3_beta_div` | `1.019` | `0.516` | `0.760` | `0.632` | `0.519` | `1.437` | `0.349` |
| `scale_mismatch_3x` | `B4_iae_scale` | **`0.588`** | **`0.276`** | **`0.420`** | **`0.254`** | **`0.747`** | `1.179` | **`0.149`** |
| `scale_mismatch_3x` | `M1_asg_v2` | `1.223` | `0.665` | `0.981` | `0.817` | `0.294` | `1.149` | `0.536` |
| `scale_mismatch_3x` | `Oracle_M128` | `0.461` | `0.214` | `0.330` | `0.054` | `0.866` | `1.139` | `0.038` |

## 3. Critical Scientific Diagnosis from G8 (Refutation of `r_fast = min_i r_i`)
1. **Why `M1_asg_v2` failed on `scale_mismatch_3x` (`RMSE=1.223`, `cov90=0.294`):** Using `r_fast = min_i r_i` across $M=128$ particles is **non-invariant to particle count $M$**: in a 128-particle cloud, at least one particle lands near the noisy $3\times$ observation by chance, keeping `min_i r_i` small and preventing `ASG v2` from tempering!
2. **Why `B4_iae_scale` failed on `clean` (`RMSE=0.518`, `calErr=0.129`) yet dominated `scale_mismatch_3x` (`RMSE=0.588`, `calErr=0.149`):** `r_mean` averages over all spread-out prior particles, so it inflates variance unnecessarily on diffuse clean priors, whereas under `scale_mismatch_3x` it reliably detects the persistent $3\times$ variance inflation.
3. **Principled Fix (Law-of-Total-Variance Normalized Predictive Innovation, NIS):**  
   Replacing `min_i r_i` and `mean_i r_i` with the exact **total-variance-normalized predictive innovation**:
   $$z_t^2 = \frac{1}{D} \sum_{d=1}^D \frac{(y_{t,d} - \hat{\mu}_{t,d})^2}{\sum_i w_{t-1}^{(i)} \sigma_d(\tilde{s}_t^{(i)})^2 + \sum_i w_{t-1}^{(i)} (\mu_{i,d} - \hat{\mu}_{t,d})^2}$$
   satisfies $\mathbb{E}[z_t^2] = 1$ on *all* clean regimes (invariant to both $M$ and prior spread!), while detecting both instantaneous outliers and persistent `scale_mismatch_3x`!

---
## 4. G11 Calibration Re-Run (Exact `M2_asg_nis_dz`, `10` Seeds, Shared GT + Separate Filter RNGs)
Artifact: [g11_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/g11_calibration.py), [g11_calibration_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g11_calibration/g11_calibration_results.json) (`252.31s`, `10` seeds × `15` eps × `20` steps).

| Regime | Filter | RMSE $\pm$ 95% CI | CRPS | Energy Score | 90% Cov | Width90 | Cal Error |
|---|---|---|---|---|---|---|---|
| **clean** | `B0_standard_bayes` | `0.378 ± 0.027` | `0.173` | `0.270` | `0.883` | `0.986` | `0.025` |
| `clean` | `B4_iae_scale` | `0.481 ± 0.051` | `0.231` | `0.354` | `0.800` | `0.994` | `0.094` |
| `clean` | `B8_nis_iae_simple` | `0.399 ± 0.035` | `0.185` | `0.287` | `0.879` | `0.995` | `0.034` |
| `clean` | **`M2_asg_nis_dz`** | **`0.383 ± 0.029`** | **`0.177`** | **`0.274`** | **`0.880`** | `0.983` | **`0.026`** |
| **outlier_20pct** | `B0_standard_bayes` | `0.616 ± 0.050` | `0.308` | `0.467` | `0.716` | `1.063` | `0.165` |
| `outlier_20pct` | `B2_student_t` | **`0.438 ± 0.037`** | **`0.203`** | **`0.313`** | **`0.870`** | `1.116` | `0.040` |
| `outlier_20pct` | `B8_nis_iae_simple` | `0.490 ± 0.037` | `0.233` | `0.356` | `0.815` | `1.075` | `0.080` |
| `outlier_20pct` | `M2_asg_nis_dz` | `0.461 ± 0.039` | `0.215` | `0.331` | `0.825` | `1.055` | `0.072` |
| **scale_mismatch_3x** | `B0_standard_bayes` | `1.486 ± 0.069` | `0.846` | `1.245` | `0.207` | `1.074` | `0.616` |
| `scale_mismatch_3x` | `B4_iae_scale` | **`0.548 ± 0.040`** | **`0.254`** | **`0.389`** | **`0.778`** | `1.175` | **`0.119`** |
| `scale_mismatch_3x` | `B8_nis_iae_simple` | `0.696 ± 0.038` | `0.332` | `0.501` | `0.640` | `1.190` | `0.248` |
| `scale_mismatch_3x` | `M2_asg_nis_dz` | `0.760 ± 0.045` | `0.373` | `0.560` | `0.578` | `1.174` | `0.297` |
| **unseen_scale_mismatch_4x** | `B0_standard_bayes` | `1.920 ± 0.056` | `1.150` | `1.685` | `0.122` | `0.997` | `0.685` |
| `unseen_scale_mismatch_4x` | `B8_nis_iae_simple` | `0.874 ± 0.050` | `0.435` | `0.648` | `0.500` | `1.211` | `0.370` |
| `unseen_scale_mismatch_4x` | `M2_asg_nis_dz` | `0.885 ± 0.044` | `0.445` | `0.663` | `0.504` | `1.207` | `0.364` |
| **unseen_burst_4x_t6_12** | `B0_standard_bayes` | `0.959 ± 0.042` | `0.515` | `0.768` | `0.447` | `1.041` | `0.402` |
| `unseen_burst_4x_t6_12` | `B8_nis_iae_simple` | `0.546 ± 0.029` | `0.257` | `0.393` | `0.760` | `1.129` | `0.131` |
| `unseen_burst_4x_t6_12` | `M2_asg_nis_dz` | `0.538 ± 0.033` | `0.254` | `0.388` | `0.749` | `1.098` | `0.136` |
