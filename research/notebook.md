# Lab Notebook (Append-Only)

## 2026-12-08 — Gate G0 Restart / Comprehensive Multi-Track Topic Screening
- **Context:** Prior runs evaluated `Bayesian-Conformal` (retired `NO-GO` due to overlap with `arXiv:2607.20239` and underperformance vs `Fixed_0.95`/`ACI`) and ran a minimal local toy `LightDark2D` script (`src/lightdark_pomdp_pilot.py`), plus an initial Kaggle T4 smoke test of `Sahel13/particle-pomdp` (`outputs/p3o_smoke/p3o-smoke.log`, 10 epochs trained in ~2.1s/epoch before failing in matplotlib `plot_covar_ellipse` GPU unstack).
- **Goal:** Conduct systematic, rigorous Gate G0 topic selection across all priority Bayesian Decision-Making / Sequential Decision / POMDP / Active Perception / Embodied AI / Bayesian RL / Amortized BED directions using `deep-learning-research` + `literature-review` + `scientific-critical-thinking`.
- **Anti-patterns excluded:** Toy demos, Naive Bayes, decorative uncertainty wrappers on existing DL backbones, paid API dependencies, hardware-locked robotics sims.

## 2026-12-08 (Cont.) — Gate G0 Survey, Primary Paper Reading & Repo Verification
- Executed systematic arXiv API + web search across 4 Bayesian sequential decision tracks (`58` records saved in `research/candidates.csv`, queries logged in `research/search_ledger.csv`). Note: `s2_search.py` hit Semantic Scholar HTTP 429 without API key, so arXiv API + GitHub API + web search were used.
- Downloaded & read full HTML texts (`arxiv.org/html/...`) for 11 recent (2024–2026) papers (`P3O`, `PF-MCTQ`, `ESCORT`, `PBP`, `BA-MCTS`, `Step-DAD`, `POLAR`, `Maximin Robust BED`, `COPEx`, `rho_aif`, `Not all world models can doubt`).
- Verified existing Kaggle T4 smoke log `outputs/p3o_smoke/p3o-smoke.log`: `P3O` (`p3o_attention`) successfully compiled and trained all 10 epochs (`~2.15s/epoch`), failing only at post-training plotting (`plot_covar_ellipse` line 259 calling `jnp.linalg.eigh` -> cuSolver error).
- Checked novelty traps against `Forster et al. (AABI 2025)`, `Tang et al. (2506.07805)`, and `IMBUE (2611.11512)`.
- Compiled `research/field_map.md`, `research/literature_matrix.csv`, `research/cards/*.md`, `research/STATE.md`, and `research/reports/2026-12-08_g0_topic_selection.md` for Advisor G0 Exit checkpoint.

## 2026-12-08 (Cont.) — Kaggle T4 `qucthai/p3o-g1-g3-screen` Measured Results
- **G1 bugs found:** (1) `tests/test_smc.py` fails collection (`ImportError: cannot import name 'LSTM' from 'ppomdp.policy'`); (2) `p3o_recurrent` fails on Kaggle T4 with `cuSolver internal error [executable_name='jit__mean']`. `p3o_attention` runs cleanly and fast (`~1.4–1.9 min` per 400k–500k run on T4).
- **G2 P3O Attention (`2` seeds each):**
  - `light-dark-2d`: `-180.06/-500.10` -> `-12.34 / -12.00` (`103.6s / 100.8s`).
  - `triangulation`: `-21480.4/-7462.7` -> `-59.13 / -80.92` (`112.0s / 107.7s`).
  - `cartpole`: `-465.1/-464.3` -> `-144.36 / -140.55` (`90.2s / 84.9s`).
- **G3 Misspecification Diagnostic (`1024` trajs × `2` seeds):**
  - **Triangulation:** `clean = -72.94` (`b_rmse=7.458`, `col=0.041`). Standard Bayes collapses to `-137.99` (`outlier_10pct`), `-198.83` (`outlier_20pct`), `-193.45` (`scale_mismatch_3x`), `-126.17` (`student_t_df2.5`). Static `student_t_nu2.5` recovers `-61.57 / -63.22 / -81.10 / -64.01`, and `tempered_a0.25` reaches `-58.22 / -72.22 / -70.59 / -55.25`.
  - **Light-Dark 2D:** `clean = -11.86` (`col=0.203`, `ess=0.853`). Under `scale_mismatch_3x`, standard Bayes collapses to `-60.31` (`col=0.985`, **while `mean_ess_ratio = 0.855`, completely blind to collapse!**). Under `student_t_df2.5`, standard Bayes drops to `-29.17` and `student_t_nu2.5` rescues `-13.46`. Crucially, on `LD2D outlier_10pct/20pct`, static `student_t_nu2.5` and static `tempered_a0.25` **underperform** `standard_bayes` (`-15.49 / -14.06` vs `-12.21`), proving static fixed robustification hurts clean/informative regions and motivating **adaptive regime/misspecification-aware belief filtering**!

---
### 2026-12-08 (Update 2) — G1–G4 Screening & ASG-SMC Pilot Results
- **Route 2 (`COPEx`, `outputs/copex_g1_g3_screen_v3/`):** `NO-GO (Compute)`. `CES B=100 L=0` (3 trials) took `579.18s` on T4 GPU (`mean_final_eig=2.837`), and `L=1` single trial timed out at `600s`.
- **Route 1 Baselines (`outputs/p3o_baselines_g2/p3o_baselines_results.json`):** `DVRL` succeeded on `light-dark-2d` (`-14.73`, `-14.72` in `1061s`/`1029s`) and `triangulation` (`-52.94`, `-963.55` collapsed seed 1 in `1018s`/`1019s`); `SLAC` hit `cuSolver` error (`rc=1`, `22s`).
- **Route 1 `pf_control` (`outputs/pfcontrol_smoke_v2/pfcontrol_smoke_results.json`):** `pytest` `129 passed, 9 skipped, 0 failed` (with `jax.tree_map` shim); `CartPole` `mean_recent_return=22.0` (`543.3s`); `MuJoCo Ant no-pos` `eval_mean_return=892.34` (`541.74s`).
- **Route 1 G4 ASG-SMC Pilot (`outputs/p3o_g4_asg_pilot/p3o_g4_asg_results.json`, 2 seeds × 1024 trajs):**
  - `light-dark-2d` (`clean / outlier_10 / outlier_20 / student_t_df2.5 / scale_mismatch_3x`):
    - `standard_bayes`: `-11.17 / -11.89 / -12.74 / -27.75 / -58.77`
    - `student_t_nu2.5`: `-13.16 / -14.36 / -15.78 / -12.53 / -33.47`
    - `tempered_a0.25`: `-13.20 / -13.19 / -13.15 / -24.80 / -45.41`
    - `asg_quad_tau3`: `-11.54 / -11.94 / -12.19 / -18.39 / -49.14`
  - `triangulation` (`clean / outlier_10 / outlier_20 / student_t_df2.5 / scale_mismatch_3x`):
    - `standard_bayes`: `-65.64 / -123.50 / -164.18 / -109.06 / -178.49`
    - `student_t_nu2.5`: `-55.96 / -56.25 / -54.42 / -54.83 / -76.14`
    - `tempered_a0.25`: `-42.35 / -53.48 / -62.29 / -48.12 / -61.94`
    - `asg_quad_tau3`: `-64.22 / -58.34 / -63.80 / -64.42 / -90.30`
  - **Diagnosis (`ITERATE`):** `asg_quad_tau3` preserves clean & `outlier_10/20pct` on `light-dark-2d` (fixing the static-robustifier degradation) and rescues `triangulation` outliers (`-164.18 -> -63.80`), but `tau=3.0` + posterior-weighted `r_post` under-tempers `scale_mismatch_3x` (`alpha=0.861` on LD2D, `0.663` on Triangulation) because posterior weights concentrate on the closest particle. Next iteration: prior/marginal innovation + EMA scale-mismatch tracker (`tau~1.5`) or surprise-gated Student-t.
