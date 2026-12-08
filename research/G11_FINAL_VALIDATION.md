# G11 — Final Scientific Validation (`10` Independent Seeds)

Last updated: 2026-12-08  
Protocol: [G11_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/G11_PROTOCOL.md) | Unit tests: `pytest -v tests/test_asg_filter.py` (`4 passed in 1.38s`)  
Artifacts:
- [p3o_g11_ld2d_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g11_ld2d/p3o_g11_ld2d_results.json) (`3296.77s`, `880` evals + `108` particle sensitivity)
- [p3o_g11_tri_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g11_tri_g9/p3o_g11_tri_g9_results.json) (`4778.73s`, `880` Tri evals + `108` particle sensitivity + `90` G9 evals)
- [g11_calibration_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g11_calibration/g11_calibration_results.json) (`252.31s`, `10` seeds)

## 1. Non-Inferiority, Overhead & `Triangulation seed=4` Diagnosis
- **Clean Non-Inferiority (`LightDark2D`, 5% margin $\Delta_{\text{NI}} = 0.578$):**  
  `M2_asg_nis_dz` (`-11.83`) vs `B0_standard_bayes` (`-11.57`): paired diff $= -0.261$, 95% CI $[-0.508, -0.013]$ (strictly $> -0.578$), **PASS (`one-sided p = 0.00875`)**. By contrast, `B8_nis_iae_simple` (`-14.43`, `-24.8%`), `B4_iae_scale` (`-17.70`, `-53.0%`), `B3_beta_div` (`-13.79`, `-19.2%`), `B2_student_t` (`-13.51`, `-16.8%`), and `B1_fixed_tempered` (`-13.46`, `-16.3%`) all fail the 5% clean margin.
- **Runtime Overhead (`LightDark2D` seeds 1..9, post-JIT):** `B0 = 1.1649s` vs `M2 = 1.1638s` (**`-0.09%` overhead**).
- **`Triangulation seed=4` Divergence Investigation:** Logging `seed=4` every 15 epochs revealed it was trapped in a high-cost initialization (`ret = -5886` to `-6079` through `357k` steps) before escaping at `416k` steps (`-2663 -> -111.87 -> -86.01` at `503k`), explaining why `G10` (`seed=4`) stopped near the boundary while `G11` converged cleanly (`B0 clean = -97.40`, all 10 seeds converged).

## 2. `LightDark2D` 10-Seed Comparison (`d_B0` = paired diff $\pm$ 95% CI vs `B0`)

| Condition (`Holm p` vs `B0`) | `B0` | `B2_student_t` | `B3_beta_div` | `B4_iae_scale` | `B7_wolf_imq` | `B8_nis_iae` | `Abl_dz_only` | **`M2_asg_nis_dz`** |
|---|---|---|---|---|---|---|---|---|
| **`clean`** (`0.041`) | **`-11.57`** | `-13.51` | `-13.79` | `-17.70` | `-12.40` | `-14.43` | `-11.76` | `-11.83` (`-0.26±0.25`) |
| `outlier_20pct` (`0.007`) | **`-12.36`** | `-16.54` | `-14.11` | `-21.07` | `-14.36` | `-17.25` | `-13.07` | `-13.44` (`-1.09±0.62`) |
| `student_t_df2.5` (`<1e-5`) | `-28.47` | **`-12.91`** | `-15.86` | `-15.58` | `-16.54` | `-14.91` | `-16.58` | `-14.81` (`+13.66±1.61`) |
| `scale_mismatch_3x` (`<1e-5`) | `-60.24` | `-34.13` | `-30.02` | **`-17.58`** | `-42.36` | `-21.83` | `-32.20` | `-30.11` (`+30.12±3.03`) |
| **`unseen_skewed_burst`** (`<1e-5`) | `-29.41` | `-14.29` | `-18.17` | `-16.39` | `-18.93` | `-15.68` | `-14.35` | **`-13.66`** (`+15.75±1.39`) |
| `unseen_student_t_df3` (`<1e-5`) | `-23.82` | **`-12.59`** | `-15.40` | `-15.48` | `-14.74` | `-14.05` | `-14.97` | `-14.03` (`+9.79±1.18`) |
| `unseen_scale_4x` (`<1e-5`) | `-77.24` | `-43.58` | `-34.08` | **`-22.54`** | `-54.87` | `-27.19` | `-37.33` | `-34.13` (`+43.11±3.15`) |
| `unseen_gradual_drift` (`<1e-5`) | `-46.03` | `-23.63` | `-22.91` | **`-15.01`** | `-31.38` | `-17.26` | `-23.78` | `-22.63` (`+23.40±3.86`) |

## 3. `Triangulation` 10-Seed Comparison (All `Holm_t <= 0.00064`, `Wilcoxon = 0.00195` vs `B0`)

| Condition | `B0` | `B1_temp` | `B2_stud_t` | `B3_beta` | `B4_iae` | `B7_wolf` | `B8_nis_iae` | `Abl_dz_only` | **`M2_asg_nis_dz`** |
|---|---|---|---|---|---|---|---|---|---|
| `clean` | `-87.61` | **`-68.93`** | `-78.25` | `-83.90` | `-76.36` | `-79.99` | `-77.26` | `-83.04` | `-82.02` (`+5.59±2.25`) |
| `outlier_20pct` | `-205.59` | `-86.73` | **`-81.00`** | `-85.91` | `-82.54` | `-83.45` | `-84.20` | `-87.20` | `-81.17` (`+124.42±34.91`) |
| `student_t_df2.5` | `-138.95` | **`-75.14`** | `-80.44` | `-87.83` | `-79.81` | `-83.20` | `-81.22` | `-84.98` | `-81.98` (`+56.97±11.98`) |
| `scale_mismatch_3x` | `-211.89` | `-87.52` | `-94.59` | `-112.55` | **`-84.32`** | `-103.89` | `-85.71` | `-88.18` | `-85.17` (`+126.72±28.90`) |
| **`unseen_skewed_burst`** | `-263.80` | `-107.56` | `-81.54` | `-89.29` | `-83.63` | `-88.95` | `-85.50` | `-85.52` | **`-80.32`** (`+183.48±89.59`) |
| `unseen_student_t_df3` | `-125.39` | **`-72.90`** | `-79.65` | `-86.73` | `-78.49` | `-82.92` | `-80.53` | `-84.70` | `-82.14` (`+43.25±9.94`) |
| **`unseen_scale_4x`** | `-261.78` | `-104.33` | `-95.01` | `-114.12` | `-84.99` | `-105.55` | `-87.45` | `-87.66` | **`-81.14`** (`+180.64±40.92`) |
| `unseen_gradual_drift` | `-116.21` | **`-70.34`** | `-84.67` | `-95.67` | `-81.46` | `-88.91` | `-82.08` | `-90.79` | `-88.58` (`+27.63±6.72`) |

## 4. Particle-Count Sensitivity ($M \in \{16, 32, 64, 128\}$, 3 seeds)
- **`LightDark2D` (`clean` / `scale_mismatch_3x` / `unseen_student_t_df3`):** `M2_asg_nis_dz` improves monotonically with $M$ (`-12.20 -> -10.66 -> -9.81 -> -9.23` clean; `-28.47 -> -27.23 -> -26.59 -> -26.26` `3x`; `-14.11 -> -12.52 -> -11.66 -> -11.03` `df3`), matching `B0` on clean while `B8` remains degraded at all $M$ (`-14.03 -> -11.29` clean).
- **`Triangulation` (`scale_mismatch_3x`):** `M2` scales from `-86.23` ($M=16$) to `-65.07` ($M=128$) vs `B0` `-178.03` to `-182.09`.
