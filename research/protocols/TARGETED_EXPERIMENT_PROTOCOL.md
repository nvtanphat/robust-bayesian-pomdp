# Targeted Experiment Protocol (Optional Future Extension — Not Executed)

Last updated: 2026-12-08  
Status: **SPECIFIED FOR FUTURE METHOD-NOVELTY EXTENSION ONLY (NOT REQUIRED FOR COURSEWORK OR CURRENT SCOPED PAPER)**

> **Preservation Rule:** Locked `M2_asg_nis_dz` and all `G0–G12` artifacts remain unchanged. This protocol is triggered **only** if targeting a top-tier ML main-track submission requiring stronger methodological novelty beyond `M2_asg_nis_dz`.

## 1. Hypothesis & Motivation (Grounded in Propositions 3 & 6)
- **H_ext1 (Epistemic-Dilution Compensation):** Replacing $z_t^2$ in `M2`'s slow tracker with $\hat{c}_t^2 = 1 + (z_t^2 - 1)/\max(\bar{\rho}_t, 0.1)$ (Prop. 6) eliminates under-estimation under persistent scale mismatch (`LD2D scale_mismatch_3x/4x`) while retaining the $\tau_{\text{slow}}=1.8$ clean deadzone (`5%` clean NI).
- **H_ext2 (Per-Particle Outlier Gate):** Applying a per-particle Huber/Student-$t$ cap only when $z_t^2 > \tau_{\text{fast}}$ closes the gap to `B0` on `LD2D outlier_20pct` (`-13.44` vs `-12.36`) and `B2` on `student_t` (`-14.81` vs `-12.64`).

## 2. Pre-Registered Protocol (If Triggered)
- **Environments:** `LightDark2D` and `Triangulation` (no new environments).
- **Baselines:** `B0_standard_bayes`, `M2_asg_nis_dz` (locked), `B4_iae_scale`, `B8_nis_iae_simple`, `B2_student_t`, plus faithful `RAUKF`-inspired (`Zheng2018`) and `EMU-AMCPF`-inspired (`Wang2026`) SMC comparators.
- **Seeds & Rollouts:** `10` training seeds (`0..9`), `1024` rollouts/seed, `32` belief particles.
- **Metrics & Correction:** Task return, `mean_euclidean_error`, `light_strip_visit_rate`, `5%` clean non-inferiority, and full Holm-Bonferroni across all pre-specified pairs.
- **Compute Budget:** $\le 1.5$ Kaggle T4 GPU-hours.
- **GO/NO-GO Gate:** `M2_ext` advances over `M2` only if it preserves `5%` clean NI (`p < 0.05`) AND improves `LD2D scale_mismatch_3x` by $\ge 20\%$ relative to `M2` (`-30.11`) without dropping `outlier_20pct`.
