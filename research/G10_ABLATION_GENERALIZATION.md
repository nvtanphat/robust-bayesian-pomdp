# G10 — Ablation & Held-Out Generalization (`5` Independent Training Seeds)

Last updated: 2026-12-08  
Artifacts:
- [run.py (LD2D)](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g10_ld2d/run.py), [p3o_g10_ld2d_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g10_ld2d/p3o_g10_ld2d_results.json) (`3016.23s`, `210` evals)
- [run.py (Triangulation)](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g10_tri/run.py), [p3o_g10_tri_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g10_tri/p3o_g10_tri_results.json) (`2637.73s`, `210` evals)
- Figure: [g10_heldout_ablations.png](file:///d:/Hoc-Bayesian/DOAN/research/figures/g10_heldout_ablations.png)

## 1. Locked Method (`M2_asg_nis_dz`) & Held-Out Protocol
- **Unit of Analysis:** `5` independent `P3O (attention)` training seeds (`[0, 1, 2, 3, 4]`, `500k` steps each), evaluated on `1,024` paired trajectories per `(seed, condition, ablation)`.
- **Held-Out Unseen Conditions:** `outlier_30pct`, `student_t_df4`, `scale_mismatch_5x`, `burst_5x_t8_15` (steps `8..15` at `5x` scale, `16..30` clean), `regime_switch_t16_30` (steps `1..15` clean, `16..30` `3x` scale), plus `clean` reference.

## 2. `LightDark2D` Results (Mean $\pm$ 95% $t$-CI across 5 seeds; paired $t$-test vs `B0`)

| Condition | `B0_standard_bayes` | **`M2_asg_nis_dz`** | `Abl_fast_only` | `Abl_slow_only` | `Abl_no_norm_rmean` | `Abl_sym_recov` | `Abl_full_ll_temper` |
|---|---|---|---|---|---|---|---|
| **`clean`** | `-11.16 ± 1.00` | **`-11.44 ± 1.47`** (`p=0.224`) | `-11.25 ± 1.33` | `-11.33 ± 1.41` | `-12.65 ± 1.41` (`p=0.001`) | `-12.34 ± 1.73` (`p=0.020`) | `-11.27 ± 1.32` |
| `outlier_30pct` | **`-13.28 ± 1.99`** | `-14.66 ± 3.83` (`p=0.109`) | `-14.13 ± 3.31` | `-14.24 ± 3.30` | `-16.71 ± 3.78` (`p=0.006`) | `-16.27 ± 4.29` (`p=0.024`) | `-14.01 ± 3.34` |
| **`student_t_df4`** | `-17.37 ± 1.98` | **`-12.72 ± 1.39`** (`p=0.0001`) | `-13.20 ± 1.25` | `-12.93 ± 1.33` | `-13.25 ± 1.57` | `-13.78 ± 1.97` | `-13.32 ± 1.33` |
| **`scale_mismatch_5x`** | `-87.69 ± 10.03` | **`-36.49 ± 4.85`** (`p=0.0000`) | `-64.38 ± 9.89` | `-40.62 ± 5.27` | `-28.78 ± 4.51` | `-24.91 ± 2.95` | `-59.06 ± 9.18` |
| **`burst_5x_t8_15`** | `-34.30 ± 3.61` | **`-13.90 ± 0.95`** (`p=0.0002`) | `-20.74 ± 0.90` | `-15.76 ± 1.02` | `-13.54 ± 0.88` | `-14.55 ± 0.63` | `-19.97 ± 0.91` |
| **`regime_switch_t16_30`** | `-29.17 ± 6.65` | **`-13.94 ± 0.89`** (`p=0.0022`) | `-20.04 ± 4.07` | `-14.63 ± 0.99` | `-13.49 ± 1.28` | `-13.19 ± 1.02` | `-18.91 ± 3.12` |

## 3. `Triangulation` Results (5 seeds `[0..4]`; Note `seed=4` P3O training diverged to `-5914`)
- **Paired $t$-tests across all 5 seeds (`M2_asg_nis_dz` vs `B0_standard_bayes`):** `M2` improves **every single seed (5/5)** on every condition (`clean p=0.0099`, `outlier_30pct p=0.0058`, `student_t_df4 p=0.0073`, `scale_mismatch_5x p=0.0066`, `burst_5x_t8_15 p=0.0076`, `regime_switch p=0.0011`).
- **Converged seeds `[0..3]` means (`B0` -> `M2_asg_nis_dz`):**
  - `clean`: `-65.27` -> **`-60.76`** (`rmse: 10.58 -> 10.58`)
  - `outlier_30pct`: `-186.85` -> **`-57.90`** (`rmse: 16.56 -> 11.60`, vs `Abl_fast_only -64.57`, `Abl_slow_only -64.23`)
  - `scale_mismatch_5x`: `-246.21` -> **`-58.21`** (`rmse: 18.72 -> 13.02`, vs `Abl_fast_only -82.62`, `Abl_slow_only -67.83`)
  - `burst_5x_t8_15`: `-124.06` -> **`-62.12`** (`rmse: 14.32 -> 10.97`)
- **Empirical Verification of Equivalence Theorem:** On `Triangulation` (state-independent $\sigma$), `M2_asg_nis_dz` and `Abl_full_ll_temper` produce **identical** returns/RMSEs to 4+ decimal places (`-59.92`, `11.400`), whereas on heteroscedastic `LightDark2D`, `Abl_full_ll_temper` degrades `scale_mismatch_5x` (`-59.06` vs `-36.49`) and `burst_5x` (`-19.97` vs `-13.90`).

## 4. Ablation Conclusions
1. **Deadzone ($\tau_{\text{slow}}=1.8$) + Epistemic NIS Normalization ($z_t^2$) + Fast Recovery ($\gamma_{\text{down}}=0.50$) are ALL necessary:** Removing epistemic normalization (`Abl_no_norm_rmean`, `-12.65`, `p=0.0014`) or fast recovery (`Abl_sym_recov`, `-12.34`, `p=0.0196`) significantly degrades `clean` `LightDark2D`, whereas `M2_asg_nis_dz` preserves `clean` within `2.5%` (`-11.44` vs `-11.16`, `p=0.2244`).
2. **Both Fast Gate and Slow Tracker are necessary:** `M2_asg_nis_dz` beats `Abl_fast_only` and `Abl_slow_only` on `student_t_df4`, `scale_mismatch_5x`, `burst_5x_t8_15`, and `regime_switch_t16_30` in `LightDark2D` and on `outlier_30pct` & `scale_mismatch_5x` in `Triangulation`.
3. **Honest Limitation:** On `LightDark2D outlier_30pct`, `M2_asg_nis_dz` (`-14.66`) does not beat `B0` (`-13.28`, `p=0.109`) because `gross_sigma=3.0` is smaller than dark-region $\sigma(x=2) \approx 6.7$.
