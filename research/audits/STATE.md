# Research State

Last updated: 2026-12-08 (G12 Complete -> FINAL GO, No G13 Required)

## Contract
- Research mode / authorized actions / budget (`configs/research_config.yaml`): `REPRODUCTION_AND_PILOT` (local execution + T4 GPU runs; **G12 complete, execution concluded**).
- Working title: *Epistemic-Normalized Deadzone-Gated Covariance Scaling for Misspecification-Robust Active Perception in Continuous SMC-POMDPs*.
- Research question (locked): Under heteroscedastic observation misspecification (heavy-tailed outliers, scale mismatch) in continuous active-perception POMDPs (`P3O` / `PF-MCTQ`), why do both standard Bayes SMC and static robustification (`student_t`, static tempering) fail or degrade clean/inlier performance, and can causal predictive-NIS deadzone-gated covariance scaling ($\alpha_t$) prevent collapse while preserving active information gathering?
- Contribution type: Diagnostic failure reproduction + principled causal covariance-scaling SMC method (`M2_asg_nis_dz`).
- Primary metric, direction and unit of analysis: Expected cumulative task return & Euclidean belief error (higher return / lower error; per training seed & multi-episode evaluation).
- Constraints: Local Python `3.12`, Nvidia Tesla T4 GPU (`16 GB`), zero paid APIs, open-source only.

## Current position
- Current gate: **Final Novelty Research Complete — `M2_asg_nis_dz` Retained as Final Method (`M3` `NO-GO`, `M4` `NO-GO`)**
- Final locked method: `M2_asg_nis_dz` (`tau_fast=3.0`, `tau_slow=1.8`, `gamma_up=0.20`, `gamma_down=0.50`, `c_cap=25.0`, `alpha_min=0.05`, unscaled `log_det`, algebraically equivalent to adaptive scalar covariance inflation $R_t(s)=R(s)/\alpha_t$).
- Final reports: `research/audits/G12_FINAL_VALIDATION.md`, `research/audits/GO_NO_GO_REPORT.md`, `research/audits/FINAL_CONTRIBUTIONS.md`, `research/audits/FINAL_SCIENTIFIC_AUDIT.md`, `research/literature/LITERATURE_REVIEW.md`, `research/literature/LITERATURE_REVIEW.csv` (`61` papers × `21` cols), `research/literature/PRIOR_ART_AUDIT.md`, `research/literature/NOVELTY_MATRIX.md`, `research/methodology/MATHEMATICAL_DERIVATION.md`.

## Decision log (append-only)
| Date | Gate | Decision | Evidence | Notes |
|---|---|---|---|---|
| 2026-12-07 | Prior G0/G3 | `NO-GO` (`Bayesian-Conformal` `BMA_DiscBayes`) | `SCIENTIFIC_AUDIT.md`, `DECISION_LOG.md` | Underperforms `Fixed_0.95` & `ACI`; overlaps `arXiv:2607.20239`. Preserved as retired. |
| 2026-12-08 | Prior Toy Fallback | `Coursework-Only` (`src/lightdark_pomdp_pilot.py`) | `research/reports/2026-12-08_lightdark_pomdp.md` | Pure NumPy heuristic toy; insufficient for serious research/CV/paper goal. |
| 2026-12-08 | G0 Restart | **Screen 15+ candidates -> Top 3 Routes -> Recommend Route 1 (`P3O` + `PF-MCTQ`)** | `research/candidates.csv`, `research/literature_matrix.csv`, `research/reports/2026-12-08_g0_topic_selection.md` | Full literature, code, counter-evidence, and T4 feasibility audit completed. |
| 2026-12-08 | G1-G3 Screen | **`NO-GO` Route 2 (`COPEx`) / `GO` Route 1 (`P3O` + `PF-MCTQ`)** | `outputs/copex_g1_g3_screen_v3/copex_g1_g3_results.json`, `outputs/p3o_g1_g3_screen/p3o_g1_g3_results.json`, `outputs/pfcontrol_smoke_v2/pfcontrol_smoke_results.json` | `COPEx` `CES B=100 L=0` took `579.18s` (3 trials) & `L=1` timed out `600s` (1 trial) on T4. `P3O` trains in `85-112s`/seed; `ESS` is blind to misspecification while static robustifiers hurt `light-dark-2d` outliers (`-15.49/-14.06` vs `-12.21`). `pf_control` passed `129/129` active tests (`9 skipped`) + `CartPole` & `MuJoCo Ant` (`eval_mean_return=892.34`). |

## Ideas considered (Scoring: Evidence / Significance / Novelty / Feasibility / Identifiability / Headroom / Venue, 1-5)
| Idea / Route | Scores (E/S/N/F/I/H/V) | Status | Kill or keep reason |
|---|---|---|---|
| **Route 1: Robust & Learned-Model SMC-POMDPs (`P3O` + `PF-MCTQ`)** | `5/5/4/5/5/4/5` (33) | **KEEP (TOP 1)** | Official JAX code verified; T4 smoke already ran (`2.15s/ep`); crisp failures (oracle likelihood collapse + `d=0` QMDP active-sensing myopia); top CV/paper upside. |
| **Route 2: Robust Constrained Sequential BED (`COPEx` + `Maximin BED` + `POLAR`)** | `4/4/3/5/4/4/5` (29) | **KEEP (TOP 2)** | Official PyTorch repos + ckpts verified; real `HPO-B`/`Dockstring` benchmarks; higher scoop risk due to dense Oxford/Aalto/Helsinki 2025-26 output. |
| **Route 3: Visual/Factored Active Inference (`rho_aif` + `SR-AIF`)** | `4/4/3/3/4/3/4` (25) | **KEEP (BACKUP 3)** | `rho_aif` is discrete CPU tabular; `SR-AIF` requires headless MuJoCo pixel rendering & lacks strong SMC POMDP comparators. |
| **Route 4: Epistemic World Models (`LeWM` vs `DreamerV3`, `2611.34830`)** | `4/5/3/2/3/3/4` (24) | KILL | No public repo released in preprint; 10 pixel-control world models exceed lightweight T4 screening budget. |
| **Route 5: Visual Perception-Based Beliefs (`PBP`, `2602.05679`)** | `3/3/3/3/3/3/3` (21) | KILL | Tabular discrete HSVI solver; `POMCP` baseline degraded; repo link external/unverified. |
| **Route 6: Offline `BA-MCTS` (`2410.11234`, `Offline-RL-Kit`)** | `4/4/2/2/3/2/4` (21) | KILL | Saturated D4RL MuJoCo leaderboard (`80.3` across 19 baselines); C++ build + GDrive ckpts; Tokamak simulator restricted. |
| **Route 7: `ESCORT` SVGD Belief (`2510.21107`)** | `4/4/3/2/3/3/4` (23) | KILL | Requires Python>=3.14 & PyTorch>=2.11; no end-to-end policy learning; known model only. |
| **Route 8: `GenNBV` / `Hestia-NBV` (3D NBV)** | `3/4/3/1/2/3/4` (20) | KILL | Requires NVIDIA Isaac Sim / Isaac Gym (blocked on Kaggle T4 headless container). |
| **Route 9: `TRU-POMDP` / `ROMA` / `BOPRO` / `BED-LLM` / `Pinductor`** | `3/4/2/1/2/3/3` (18) | KILL | Requires paid LLM APIs or >7B LLM training/inference loops. |
| **Route 10: `Bayesian-Conformal` (`BMA_DiscBayes`)** | `1/3/1/5/4/1/2` (17) | KILLED (Prior) | Reproduced locally: loses to `Fixed_0.95` & `ACI`; overlaps `arXiv:2607.20239`. |

## Verified assets
| Asset | Version / Commit | Verification evidence | Status |
|---|---|---|---|
| `Sahel13/particle-pomdp` (`P3O`) | `main` (`external/particle-pomdp/`) | Read `ppomdp/`, `envs/`; Kaggle T4 smoke log `outputs/p3o_smoke/p3o-smoke.log` | VERIFIED |
| `pypomp/pf_control` (`PF-MCTQ`) | `main` (needs `pypomp@96fe070`) | Inspected GitHub tree, `README.md`, `configs/mujoco_ant_no_position.yaml` | VERIFIED (online) |
| `yujiag21/COPEx` | `budget-al` | Inspected GitHub tree, `requirements.txt`, `multi_step_lookahead.py` | VERIFIED (online) |
| `huangdaolang/POLAR` | `main` | Inspected GitHub tree, `pyproject.toml`, `docs/experiment_recipes.md` | VERIFIED (online) |
| `PatrickAllenCooper/rho_aif` | `main` | Inspected GitHub `README.md`, `requirements.txt` | VERIFIED (online) |


---

## Bayesian ML Research Pivot (`PS-GB-SMC`) — 2026-12-08

- **Selected Topic:** `PS-GB-SMC` (Prequential Scoring-Rule Generalized Bayesian SMC, `src/filters/ps_gb_smc.py`), derived in [PS_GB_SMC_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/PS_GB_SMC_DERIVATION.md) and locked in [PS_GB_SMC_CPU_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/protocols/PS_GB_SMC_CPU_PROTOCOL.md).
- **Unit Tests:** `5/5` new unit tests in `tests/test_ps_gb_smc.py` + `11/11` existing tests in `tests/test_asg_filter.py` (`16/16` PASS).
- **30-Seed CPU Pilot (`results/ps_gb_smc_cpu_pilot.json`):**
  - **Positive Bayesian UQ/Accuracy Findings:** `PS_GB_SMC` significantly beat `B0_standard_bayes` on `RMSE` and `CRPS` across all 5 regimes (`p_holm <= 0.00466`), improved `cov90` (`0.897` vs `0.828` clean; `0.876` vs `0.679` `student_t_df3`; `0.685` vs `0.315` `scale_3x`), and outperformed `Abl_log_score_BMA` on `RMSE` and `CRPS` in all 5 regimes.
  - **Pre-Registered GO Gate Verdict — `NO-GO` (Criterion 1 Failed):**
    - Clean `E[beta] = 0.137 >= 0.10` (symmetric Markov transition `epsilon_switch = 0.05` leaks mass away from $\beta_1 = 0$ when clean CRPS differences are small).
    - Clean 5% non-inferiority on `return` failed (`p = 0.9906`; `-24.25` vs `-22.25`) because calibrated uncertainty triggers active-sensing detours while collapsed `B0` marches straight to goal.
- **Decision:** Halt GPU validation (`0` GPU-hours spent), retain `M2_asg_nis_dz` and `G0–G12` untouched as the final validated coursework & paper baseline.


---

## Independent Equal-Budget (`512`-Particle) Bayesian Filtering Audit — 2026-12-08

- **Bug Fix & Equal Budget:** Fixed probability-weight-vs-log-weight bug (`w` vs `lw`) in `M2`/`B8` evaluation and equalized all 7 methods to `512` particles on an exogenous LightDark filtering trajectory ([PS_GB_SMC_FILTERING_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/protocols/PS_GB_SMC_FILTERING_PROTOCOL.md), [ps_gb_smc_filtering_benchmark.json](file:///d:/Hoc-Bayesian/DOAN/results/ps_gb_smc_filtering_benchmark.json)).
- **Key Findings:**
  - Literature/math audit ([PS_GB_SMC_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/PS_GB_SMC_AUDIT.md)) confirmed `PS-GB-SMC` is a parallel-expert CRPS-DMA synthesis (`Raftery2010_DMA` + `LoaizaMaya2021_FBP` + `Boustati2020_BetaSMC`) without conditional cross-branch particle mixing, and cannot concentrate $q_t(0) \to 1$ under $\epsilon_{\text{switch}} > 0$.
  - At equal `512` particles, `PS_GB_SMC_512` beats `FixedEns_512` and `Abl_LogScore_DMA_512` under misspecification, **but fails clean 5% non-inferiority vs `B0_bayes_512`** (`RMSE` `p=0.412`, `state_CRPS` `p=0.256`) and **loses on `RMSE` & `state_CRPS` to `M2_asg_512` across all 5 regimes** (`p_holm <= 0.0393` on all 4 misspecified regimes).
- **Final Verdict:** **`NO-GO`** confirmed on both methodological novelty and equal-budget Bayesian filtering performance. Retain `M2_asg_nis_dz` + `G0–G12` untouched.


---

## Independent Scientific Peer Review Panel — Final Verdict (`2026-12-08`)

- **Review Outputs:** [REVIEWER_1_BAYESIAN_ML.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_1_BAYESIAN_ML.md), [REVIEWER_2_ALGORITHMIC_NOVELTY.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_2_ALGORITHMIC_NOVELTY.md), [REVIEWER_3_EXPERIMENTAL_RIGOR.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_3_EXPERIMENTAL_RIGOR.md), [META_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/META_REVIEW.md), [REJECTION_RISK_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REJECTION_RISK_MATRIX.md), and [FINAL_RESEARCH_DECISION.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/FINAL_RESEARCH_DECISION.md).
- **Panel Mean Scores (1–10):** Bayesian Relevance `5.7`, Significance `6.0`, Algorithmic Novelty `2.7`, Math Soundness `7.0`, Exp. Rigor `6.0`, Baseline Fairness `5.3`, Reproducibility `8.0`, Publication Readiness `3.7`.
- **Track A (Bayesian ML Coursework):** **`MAJOR REVISION`** (Reframe strictly as a diagnostic & empirical Bayesian filtering study; separate `Triangulation seed=4` non-parametrically; fix `epi_var` terminology; disclose `G7->G12` tuning overlap; `0` GPU hours).
- **Track B (International Scientific Publication):** **`NO-GO`** (Do NOT write a manuscript around `M2` or `PS-GB-SMC`).
