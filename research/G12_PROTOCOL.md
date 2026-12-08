# G12 Minimal Confirmation Protocol (Locked — Execution Held)

Last updated: 2026-12-08  
Status: **LOCKED FOR EXECUTION (D1–D8)**

## 1. Scope & Non-Expansion Rule
- **Locked Method:** `M2_asg_nis_dz` (`tau_fast=3.0`, `tau_slow=1.8`, `gamma_up=0.20`, `gamma_down=0.50`, `c_cap=25.0`, `alpha_min=0.05`, unscaled `log_det`).
- **Strictly Prohibited in G12:** No new neural/Bayesian modules, no hyperparameter tuning on G10/G11 results, no new environments, and no scope expansion.
- **Objective:** Resolve only the `8` registered G11 defects (`D1–D8` in [FINAL_SCIENTIFIC_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/FINAL_SCIENTIFIC_AUDIT.md)) cleanly across the existing `10` seeds (`0..9`).

## 2. Exact Defect Fixes (`D1–D7`)

| Defect | Exact Change in G12 Code | Verification Criterion |
|---|---|---|
| **D1 (Protocol B `M2` training mismatch)** | Replace fast-gate-only `m2_reweight` (`kaggle/p3o_g11_tri_g9/run.py` lines 384–398) with stateful `smc_with_tracker` threading `(trk, alpha_t)` during Protocol B `P3O` training on both `LightDark2D` and `Triangulation` (10 seeds). | Assert `M2` training step and evaluation step invoke the identical stateful `asg_nis_dz_step` function; report `strip_visits`, `info_gain`, `clean` return, and corrupted returns. |
| **D2 (Deadzone ablation)** | Run `Abl_no_deadzone` (`tau_slow=1.0`, `tau_fast=3.0`, `gamma_up=0.20`, `gamma_down=0.50`) alongside `Abl_deadzone_only` (`tau_fast=inf`, `tau_slow=1.8`) and `M2_asg_nis_dz` in the same 10-seed evaluation table. | Paired 95% CI & Wilcoxon/t-test comparing `M2_asg_nis_dz` vs `Abl_no_deadzone` on `clean` return and `clean` RMSE. |
| **D3 (`Oracle` likelihood)** | Implement exact 2-component Gaussian mixture log-prob for `outlier_20pct`, time-varying `(mult(t), bias(t))` for `unseen_skewed_burst_t5_12`, and `mult(t)` for `unseen_gradual_drift_1_to_4x`. | `Oracle` matches generative distribution `sample_true_obs` on all 8 conditions. |
| **D4 (`Student-t` `B2` & `Oracle` dim match)** | On `LightDark2D` ($D=2$), replace isotropic multivariate-$t$ log-likelihood with product-of-1D-$t$: `-0.5*(nu+1)*sum_d log1p(((z_d-mu_d)/sig_d)^2/nu) - sum_d log(sig_d)`. | Unit test verifies exact log-density match to `sample_true_obs` independent per-dim $t_\nu$. |
| **D5 (`Triangulation seed=4` RNG decoupling)** | Split a dedicated `eval_log_key` outside the `P3O` training `key` chain before calling periodic `policy_evaluation`. | Verify identical `B0` training trajectories with logging frequency `15` vs `off`. |
| **D6 (Full Holm-Bonferroni correction)** | Compute Holm-Bonferroni adjusted $p$-values across all pre-registered pairwise tests: `M2` vs `B0` AND `M2` vs strongest baseline (`B2`/`B4`/`B7`/`B8`) per regime. | Report raw and Holm-adjusted $p$-values for every comparison in the main table. |
| **D7 (Scoped non-inferiority & RMSE)** | Pre-register 5% non-inferiority strictly for `clean` return AND `clean` RMSE (`LD2D` + `Tri`), and report `LD2D outlier_20pct` (vs `B0`), `student_t` (vs `B2`), and persistent `3x/4x` (vs `B4`/`B8`) as explicit regime trade-offs. | Zero overclaiming; both positive and negative outcomes reported verbatim. |
| **D8 (`WoLF` predictive innovation comparator)** | Keep `B7_wolf_imq` (`min_i r_i`) for G11 backward comparison AND add **`B7_wolf_pred`** (`alpha_t = clip(1 / (1 + z2 / 4.0), 0.05, 1.0)`) using the exact same predictive NIS $z_t^2$ as `M2_asg_nis_dz`. | Isolates `M2`'s deadzone + asymmetric slow tracker from predictive-innovation IMQ gating alone across all 8 conditions (10 seeds). |

## 3. Pre-Registered Execution Budget
- **Unit tests:** Local CPU (`python -m pytest tests/test_asg_filter.py` expanded with D1/D3/D4/D5/D8 checks).
- **Kaggle T4 runs:** 2 private kernels (`g12_ld2d_eval` ~15 min, `g12_tri_g9_retrain` ~25 min) within Kaggle GPU quota.
