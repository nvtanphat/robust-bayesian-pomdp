# G9 — Active Perception Preservation (`LightDark2D`)

Last updated: 2026-12-08  
Artifacts:
- [run.py](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g9_active_perception/run.py)
- [p3o_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g9_active_perception/p3o_g9_results.json)
- [p3o-g9-active-perception.log](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g9_active_perception/p3o-g9-active-perception.log)

## 1. Experimental Protocols (3 Independent Training Seeds × 1024 Trajectories)
- **Protocol A (Frozen Policy):** Train `P3O (attention)` for `500,000` steps under clean `standard_bayes`, then freeze policy parameters and evaluate across filters (`standard_bayes`, `student_t_nu2.5`, `tempered_a0.25`, `beta_div_0.2`, `asg_nis`).
- **Protocol B (Retrained Policy):** Train `P3O (attention)` from scratch (`500,000` steps, matched budget) *with each filter inside `smc`* (`standard_bayes`, `student_t_nu2.5`, `tempered_a0.25`, `asg_nis_inst`), then evaluate on `clean`, `outlier_20pct`, and `scale_mismatch_3x`.
- **Active-Perception Metrics:** Light-strip visit rate (`|x_t - 5.0| < 0.8`), mean time to light strip (`mean_time_to_strip`), false rejection rate inside light strip (`alpha_t < 0.8`), posterior error reduction (`RMSE_1 - RMSE_30`), belief uncertainty reduction (`std_1 - std_30`), success rate (`final_dist < 1.0`), and episodic return.

## 2. Protocol A Results (Frozen Clean Policy)

| Regime | Filter | Return $\uparrow$ | Success $\uparrow$ | Belief RMSE $\downarrow$ | Strip Visit | Time to Strip | FRR (Strip) | Mean $\alpha_t$ |
|---|---|---|---|---|---|---|---|---|
| **clean** | `standard_bayes` | **`-11.31`** | **`0.395`** | **`1.137`** | `0.187` | `5.85` | `0.000` | `1.000` |
| `clean` | `student_t_nu2.5` | `-12.28` | `0.363` | `1.199` | `0.186` | `5.88` | `0.000` | `1.000` |
| `clean` | `tempered_a0.25` | `-13.05` | `0.337` | `1.194` | `0.231` | `6.13` | `1.000` | `0.250` |
| `clean` | `beta_div_0.2` | `-13.04` | `0.339` | `1.200` | `0.231` | `6.14` | `0.000` | `1.000` |
| `clean` | `asg_nis` | `-12.31` | `0.357` | `1.195` | `0.182` | `5.80` | `0.167` | `0.819` |
| **outlier_20pct** | `standard_bayes` | **`-12.32`** | **`0.366`** | **`1.196`** | `0.185` | `5.81` | `0.000` | `1.000` |
| `outlier_20pct` | `student_t_nu2.5` | `-14.65` | `0.309` | `1.308` | `0.183` | `5.75` | `0.000` | `1.000` |
| `outlier_20pct` | `tempered_a0.25` | `-14.03` | `0.314` | `1.236` | `0.235` | `6.20` | `1.000` | `0.250` |
| `outlier_20pct` | `beta_div_0.2` | `-13.50` | `0.330` | `1.227` | `0.231` | `6.15` | `0.000` | `1.000` |
| `outlier_20pct` | `asg_nis` | `-14.50` | `0.313` | `1.294` | `0.181` | `5.76` | `0.282` | `0.818` |
| **scale_mismatch_3x** | `standard_bayes` | `-53.90` | `0.014` | `2.548` | `0.324` | `13.84` | `0.000` | `1.000` |
| `scale_mismatch_3x` | `student_t_nu2.5` | `-30.62` | `0.087` | `1.923` | `0.265` | `9.82` | `0.000` | `1.000` |
| `scale_mismatch_3x` | `tempered_a0.25` | `-42.60` | `0.027` | `2.279` | `0.285` | `11.12` | `1.000` | `0.250` |
| `scale_mismatch_3x` | `beta_div_0.2` | `-30.35` | `0.100` | `1.897` | `0.256` | `9.41` | `0.000` | `1.000` |
| `scale_mismatch_3x` | **`asg_nis`** | **`-24.67`** | **`0.119`** | **`1.744`** | `0.255` | **`6.57`** | `0.216` | `0.445` |

## 3. Protocol B Results (Retrained Policy with Each Filter)

| Regime | Train Filter | Return $\uparrow$ | Success $\uparrow$ | Belief RMSE $\downarrow$ | Strip Visit | Time to Strip | FRR (Strip) | Mean $\alpha_t$ |
|---|---|---|---|---|---|---|---|---|
| **clean** | `standard_bayes` | **`-11.31`** | **`0.395`** | **`1.137`** | **`0.187`** | `5.85` | `0.000` | `1.000` |
| `clean` | `student_t_nu2.5` | `-16.07` | `0.267` | `1.297` | **`0.022`** | `1.61` | `0.000` | `1.000` |
| `clean` | `tempered_a0.25` | `-14.04` | `0.302` | `1.229` | `0.122` | `3.59` | `1.000` | `0.250` |
| `clean` | `asg_nis_inst` | `-13.80` | `0.321` | `1.252` | `0.039` | `2.88` | `0.053` | `0.827` |
| **outlier_20pct** | `standard_bayes` | **`-12.32`** | **`0.366`** | **`1.196`** | `0.185` | `5.81` | `0.000` | `1.000` |
| `outlier_20pct` | `student_t_nu2.5` | `-20.55` | `0.188` | `1.458` | **`0.024`** | `1.74` | `0.000` | `1.000` |
| `outlier_20pct` | `tempered_a0.25` | `-14.48` | `0.302` | `1.259` | `0.119` | `3.55` | `1.000` | `0.250` |
| `outlier_20pct` | `asg_nis_inst` | `-16.47` | `0.256` | `1.368` | `0.039` | `2.99` | `0.128` | `0.834` |
| **scale_mismatch_3x** | `standard_bayes` | `-53.90` | `0.014` | `2.548` | `0.324` | `13.84` | `0.000` | `1.000` |
| `scale_mismatch_3x` | `student_t_nu2.5` | `-31.90` | `0.086` | `2.115` | `0.039` | `5.65` | `0.000` | `1.000` |
| `scale_mismatch_3x` | `tempered_a0.25` | `-45.65` | `0.023` | `2.344` | `0.196` | `14.32` | `1.000` | `0.250` |
| `scale_mismatch_3x` | **`asg_nis_inst`** | **`-26.27`** | **`0.106`** | **`1.827`** | `0.075` | **`5.29`** | `0.134` | `0.420` |

## 4. Scientific Conclusions from G9
1. **Decisive Confirmation of H2 (Robustness–Information Trade-off) in Both Protocols:**
   - In **Protocol A**, *every* static robustifier (`student_t_nu2.5`, `tempered_a0.25`, `beta_div_0.2`) degrades `clean` and `outlier_20pct` returns (`-12.28` to `-13.05` vs `-11.31` clean; `-13.50` to `-14.65` vs `-12.32` `outlier_20pct`).
   - In **Protocol B**, retraining `P3O` directly with `student_t_nu2.5` **collapses active information-seeking (`strip_visit: 0.187 -> 0.022`, an 8.5× reduction!)**, causing clean return to drop from `-11.31` to `-16.07` and `outlier_20pct` to `-20.55`!
2. **Strength & Remaining Limitation of `asg_nis`:**
   - Under **`scale_mismatch_3x`**, `asg_nis` achieves the **best return (`-24.67` Protocol A, `-26.27` Protocol B), highest success (`0.119`), lowest RMSE (`1.744`), and fastest localization (`6.57` steps)** across all tested filters including `student_t_nu2.5` and `beta_div_0.2`.
   - However, because `alpha_slow = 1 / max(trk, 1.0)` triggers even for mild clean fluctuations (`mean_alpha = 0.819`, `FRR_strip = 0.167`), `asg_nis` still loses `-1.00` on `clean` (`-12.31` vs `-11.31`, an `8.8%` degradation — above our `5%` clean target!) and `-2.18` on `outlier_20pct`.

---
## 5. G11 Re-Run with Exact Locked `M2_asg_nis_dz` (`3` Seeds × `1024` Trajs)
Artifact: [p3o_g11_tri_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g11_tri_g9/p3o_g11_tri_g9_results.json)

### Protocol A (Frozen Clean Policy)
- **`clean`:** `M2_asg_nis_dz` achieves **`-10.66`** (`succ=0.409`, `rmse=1.131`, `strip=0.174`, `frr=0.063`, `a=0.963`) vs `B0` `-10.63` (`succ=0.418`, `strip=0.176`), outperforming `B8_nis_iae_simple` (`-12.71`, `frr=0.229`), `B1` (`-12.22`, `frr=1.000`), `B2` (`-11.56`), and `B3` (`-12.07`).
- **`outlier_20pct`:** `M2_asg_nis_dz` achieves `-11.81` (`succ=0.369`, `frr=0.143`) vs `B0` `-11.49`, outperforming `B2` (`-13.50`), `B3` (`-12.48`), `B1` (`-12.74`), and `B8` (`-14.79`).
- **`scale_mismatch_3x`:** `M2_asg_nis_dz` achieves `-27.23` (`succ=0.118`, `rmse=1.831`, `t_str=10.26`) vs `B0` `-53.64`, `B1` `-41.16`, `B2` `-30.09`, `B3` `-28.97` (while `B8` reaches `-19.30` at the cost of `-12.71` clean and `53.9%` strip FRR).

### Protocol B (Retrained Policy)
- **`clean`:** `M2_asg_nis_dz` (`-11.44`, `succ=0.384`, `frr=0.016`) vs `B0` `-10.63`, `B1` `-13.16`, `B2` `-15.47` (`strip=0.017`).
- **`scale_mismatch_3x`:** `M2_asg_nis_dz` achieves **`-29.33`** (`succ=0.107`, `rmse=1.922`), outperforming `B2` (`-31.05`), `B1` (`-44.41`), and `B0` (`-53.64`).
- *Caveat:* Even with `M2_asg_nis_dz`, retraining inside `smc` still lowers clean `strip_visit` from `0.176` (`B0`) to `0.035` (`M2`), though less severely than `B2_student_t` (`0.017`).
