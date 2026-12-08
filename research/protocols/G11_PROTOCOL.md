# G11 — Final Scientific Validation Protocol (LOCKED BEFORE EXECUTION)

Status: **LOCKED** (2026-12-08, prior to all G11 runs)

## 1. Pinned Environment & Commits
- `Sahel13/particle-pomdp`: commit `f700fc759eb805f7dacefe5363a804ef1d2d4df3`
- Local CPU: Python `3.12.3`, `numpy 1.26.4`, `scipy 1.17.1`, `sklearn 1.8.0`
- Kaggle GPU: `NvidiaTeslaT4`, `jax_enable_x64 = True`
- Locked Method (`M2_asg_nis_dz`): `tau_fast=3.0`, `tau_slow=1.8`, `gamma_up=0.20`, `gamma_down=0.50`, `c_cap=25.0`, `alpha_min=0.05`, unscaled `log_det`. **Zero hyperparameter changes allowed based on G10 or G11 results.**

## 2. G11 Experiments & Pre-Specified Hypotheses

### Part A — Local CPU G11 Calibration (`src/g11_calibration.py`)
- Exact `M2_asg_nis_dz` vs `B0..B5`, `B7_wolf_imq`, **`B8_nis_iae_simple`**, and `Oracle_M128` across `10` independent seeds (`[0..9]`), `15` episodes/seed, `20` steps/episode (`M=128`, reference `Oracle_M2048`).
- Shared ground-truth trajectories `(s_t, y_t)` generated once per `(seed, ep, t)` with **separate per-filter RNG streams** for particle resampling/propagation.
- Regimes: `clean`, `outlier_20pct`, `student_t_df2.5`, `scale_mismatch_3x`, plus **unseen** `unseen_scale_mismatch_4x`, `unseen_burst_4x_t6_12`.

### Part B — Kaggle T4 `LightDark2D` (`qucthai/p3o-g11-ld2d`) & `Triangulation` (`khnhduyhua/p3o-g11-tri-g9`)
- **10 Independent Training Seeds (`[0..9]`):** Keep seeds `0..4` and add seeds `5..9` (`500,000` P3O training steps each, `1,024` paired eval trajectories per seed). Log per-epoch training curves for `Triangulation` `seed=4` vs `seed=0` to diagnose divergence.
- **All Robust Baselines on Identical Seeds & Protocol (11 filters):**
  `B0_standard_bayes`, `B1_fixed_tempered`, `B2_student_t`, `B3_beta_div`, `B4_iae_scale`, `B5_ess_tempering`, `B7_wolf_imq`, **`B8_nis_iae_simple`**, **`M2_asg_nis_dz`**, **`Abl_deadzone_only`** (slow tracker with `tau_slow=1.8`, no fast gate), `Oracle`.
- **Conditions (4 standard + 4 BRAND-NEW pre-specified unseen conditions):**
  - Standard: `clean`, `outlier_20pct`, `student_t_df2.5`, `scale_mismatch_3x`
  - **New Unseen Independent:** `unseen_skewed_burst_t5_12` (steps `5..12` `4x` scale + `+2.5` bias shift), `unseen_student_t_df3`, `unseen_scale_mismatch_4x`, `unseen_gradual_drift_1_to_4x` (linear `1x -> 4x` ramp).
- **Particle-Count Sensitivity:** Evaluate `M in {16, 32, 64, 128}` on `seeds [0, 1, 2]` across `clean`, `scale_mismatch_3x`, `unseen_student_t_df3`.
- **G9 Active Perception Re-Run (`khnhduyhua/p3o-g11-tri-g9`):**
  - Re-run `LightDark2D` **Protocol A (Frozen Policy)** and **Protocol B (Retrained Policy)** on `seeds [0, 1, 2]` using **exact `M2_asg_nis_dz`** (stateless `tau_slow` / fast-gate matched or stateful `smc` tracker — wait: exact stateful `M2_asg_nis_dz` via `trk` in `BeliefInfo` / `Protocol B` wrapper!) consistently in both training and evaluation.

## 3. Pre-Specified Statistical Analysis Rules
- **Paired 95% $t$-CI** across `n=10` independent training seeds (`df=9`, $t_{0.975,9}=2.262$).
- **Non-Inferiority Test on `clean`:** Margin $\Delta_{\text{NI}} = 0.05 \times |\bar{R}_{B0,\text{clean}}|$ (5% relative return margin). Non-inferiority passes iff the lower 95% CI bound of $(\bar{R}_{M2,\text{clean}} - \bar{R}_{B0,\text{clean}})$ is $> -\Delta_{\text{NI}}$ (one-sided $\alpha = 0.025$).
- **Multiple-Comparison Correction:** Holm–Bonferroni step-down adjustment across all pairwise comparisons against `B0` and against strongest baselines (`B2`, `B3`, `B4`, `B7`, `B8`).
- **Runtime Overhead:** Report exact mean evaluation wall-time ratio `T(M2) / T(B0) - 1`.
