# Research Gap Verification (Updated Post-54-Paper Literature Audit)

Last updated: 2026-12-08

## 1. Verified Gaps Grounded in 54-Paper Literature & G1–G11 Evidence

1. **Gap 1 — Absence of Misspecification-Robust Filtering in Continuous Active-Perception RL-POMDPs:**
   - Continuous belief-space RL & SMC solvers (`P3O` `Abdulsamad2025`, `PF-MCTQ` `Tan2026`, `DVRL` `Igl2018`, `SLAC` `Lee2020`, `DualSMC` `Wang2020`, `POMCPOW` `Sunberg2018`) assume exact nominal observation likelihoods. While `Tan2026` (App. F) notes silent PF collapse in discrete item search, and `Kalif2026` (`arXiv:2612.05173`) recently introduced online **minimax tree-search** planning for continuous Robust POMDPs, none evaluate causal adaptive filtering inside **differentiable RL policy optimization (`P3O`)** under outliers, heavy-tailed noise, skewed bursts, and scale mismatch.
   - *Empirical verification:* `G5` (`r(ESS, Collapse) = -0.072, p = 0.660` across 40 `P3O` runs) and `G6` (`ess_drop` `25.4%` false rejection at `LightDark2D` light strip $x \approx 5$ vs `1.8%` for `pred_nll`).

2. **Gap 2 — Unstudied Heteroscedastic Clean-vs-Robustness Trade-off in Active Perception:**
   - Generalized-Bayes SMC (`Boustati2020`), `WoLF` (`DuranMartin2024`), `MAPF` (`Ozkan2013_MAPF`), `RPF` (`Li2021_RPF`), `VBISPF` (`Zhang2026_VBISPF`), Student-$t$ filters (`Piche2012`, `Roth2017`), and dual adaptive-robust KF/VB frameworks (`Mehra1970`, `Sarkka2009`, `Yang2024_VBGM`, `Wang2024_PT7`, `Yu2024_RAFS`, `Qiao2026_STVIARKF`) were evaluated on passive state-estimation/tracking benchmarks. None analyze how static robustification or naive adaptive covariance scaling interacts with **state-dependent observation noise $\sigma(s)$** in dual-effect active perception.
   - *Empirical verification (subject to G12 D1/D4/D6/D7 checks):* In `G11` (`10` seeds), `B1_fixed_tempered` (`-16.3%`), `B2_student_t` (`-16.8%`), `B3_beta_div` (`-19.2%`), `B4_iae_scale` (`-53.0%`), `B7_wolf_imq` (`-7.2%`), and `B8_nis_iae_simple` (`-24.8%`) all violate the $5\%$ clean non-inferiority margin on `LightDark2D`, and retraining `P3O` with `Student-t` (`G9 Protocol B`) collapses light-strip visits (`0.176 -> 0.017`).

3. **Gap 3 — Counter-Evidence, Equivalence & Limits of `M2_asg_nis_dz`:**
   - In accordance with strict scientific integrity, literature + G11 data show `M2_asg_nis_dz` is **not** a new Bayesian paradigm and does **not** dominate all regimes:
     - **Algebraic Equivalence:** `M2` is algebraically identical to causal scalar observation covariance inflation $R_t(s) = R(s)/\alpha_t$ (`Mehra1970`, `Akhlaghi2017`, `DuranMartin2024`), rather than a new generalized-Bayes divergence.
     - **Persistent scale mismatch (`3x/4x/drift`):** `B4_iae_scale` and `B8_nis_iae_simple` achieve lower RMSE/higher return than `M2_asg_nis_dz` on `LightDark2D` persistent scale mismatch and `G11` calibration (at the cost of failing clean non-inferiority).
     - **Pure `Student-t` noise:** `B2_student_t` outperforms `M2` on `LightDark2D` `student_t_df4` and `G11` calibration (because its heavy-tailed kernel matches the generative tail without tempering inliers).
     - **`LightDark2D outlier_20pct/30pct`:** `B0_standard_bayes` outperforms `M2` because `gross_sigma=3.0` is smaller than dark-region $\sigma(x=2) \approx 6.7$.
     - **Pending G12 Fixes:** Claims regarding Protocol B retrained `M2` (`D1`), deadzone necessity (`D2`), `Oracle` (`D3`), `LightDark2D` `B2_student_t` (`D4`), `Triangulation seed=4` (`D5`), pairwise Holm vs `B2–B8` (`D6`), RMSE/non-inferiority scope (`D7`), and predictive-innovation `B7_wolf_pred` (`D8`) remain provisional until `G12` completes.
