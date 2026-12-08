# Scientific Audit — Active Bayesian POMDP Research (`G0–G10`)

Last updated: 2026-12-08

## 1. Evidence & Artifact Traceability
Every empirical claim in this project maps directly to saved artifacts:
- **G1–G2 Baselines:**
  - `P3O (attention)` & `G3`: [p3o_g1_g3_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g1_g3_screen/p3o_g1_g3_results.json)
  - `DVRL` / `SLAC`: [p3o_baselines_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_baselines_g2/p3o_baselines_results.json)
  - `PF-MCTQ` (`pf_control`): [pfcontrol_smoke_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/pfcontrol_smoke_v2/pfcontrol_smoke_results.json) (`129 passed, 9 skipped, 0 failed`)
  - `COPEx` (`NO-GO` compute): [copex_g1_g3_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/copex_g1_g3_screen_v3/copex_g1_g3_results.json)
- **G4–G10 Diagnostics, Calibration, Active Perception & Held-Out Validation:**
  - `G4 Pilot`: [p3o_g4_asg_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g4_asg_pilot/p3o_g4_asg_results.json)
  - `G5 & G6`: [g5_g6_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g5_g6_diagnostics/g5_g6_results.json)
  - `G7 (11 filters × 3 seeds)`: [p3o_g7_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g7_screening_v2/p3o_g7_results.json)
  - `G8 Calibration (5 seeds)`: [g8_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g8_calibration/g8_results.json), [g8_nis_check.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g8_calibration/g8_nis_check.json)
  - `G9 Active Perception (Protocol A & B, 3 seeds)`: [p3o_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g9_active_perception/p3o_g9_results.json)
  - `G10 Ablation & Held-Out (5 seeds)`: [p3o_g10_ld2d_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g10_ld2d/p3o_g10_ld2d_results.json), [p3o_g10_tri_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g10_tri/p3o_g10_tri_results.json)

## 2. Integrity & Counter-Evidence Checks
- **Refuted Intermediate Hypotheses Reported Openly:**
  - `M1_asg_v2` (`min_i r_i`) was **refuted** in `G8` (`scale_mismatch_3x RMSE=1.223`, `cov90=0.294`) and `G7` (`LightDark2D scale_mismatch_3x ret=-41.90`) because particle-minimum shrinks as particle count $M$ increases.
  - `M2_asg_nis` without deadzone failed the `<=5%` clean target in `G7` (`-12.01` vs `-11.02`, `-8.9%`) and `G9` (`-12.31` vs `-11.31`, `-8.8%`); adding the $\tau_{\text{slow}}=1.8$ deadzone resolved this in `G10` (`-11.44` vs `-11.16`, `-2.5%`, `p=0.224`).
  - `Triangulation` `seed=4` diverged during `P3O` training (`-5914.36`) and was **kept** in all 5-seed statistics (`G10`).
  - `LightDark2D outlier_30pct` did not improve over `B0` (`-14.66` vs `-13.28`, `p=0.109`) and is documented as a limitation.
- **Mathematical Equivalence Disclosed:** As derived in [MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/MATHEMATICAL_DERIVATION.md), `M2_asg_nis_dz` (unscaled $\ell_{\text{det}}$) is algebraically equivalent to adaptive scalar covariance inflation $\Sigma_t(s) = \Sigma(s)/\alpha_t$; novelty lies in **epistemic-variance-normalized NIS gating + asymmetric recovery** paired with **unscaled $\ell_{\text{det}}$** to preserve heteroscedastic active perception, NOT in inventing a new divergence outside covariance scaling.
- **No Test-Set Leakage:** `G10` held-out conditions (`outlier_30pct`, `student_t_df4`, `scale_mismatch_5x`, `burst_5x_t8_15`, `regime_switch_t16_30`) were evaluated once on the locked `M2_asg_nis_dz` formula after G7/G9.

- **G11 Final Audit (2026-12-08):** Pinned `particle-pomdp` at `f700fc759eb805f7dacefe5363a804ef1d2d4df3`; added `src/asg_filter.py` & `tests/test_asg_filter.py` (`4/4` passed); re-ran G8 calibration (`10` seeds, shared GT + separate filter RNGs), `LightDark2D` (`10` seeds × `11` filters × `8` conditions + `M`-sensitivity), `Triangulation` (`10` seeds × `11` filters × `8` conditions + `seed=4` training-curve diagnosis + `M`-sensitivity), and `G9` (`M2_asg_nis_dz` Protocol A & B). All claims in `FINAL_CONTRIBUTIONS.md` and `GO_NO_GO_REPORT.md` synchronized with exact 10-seed statistics and explicit limitations.
