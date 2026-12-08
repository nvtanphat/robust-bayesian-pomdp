# Research Decision Log (`research/`)

| Date | Gate | Decision | Evidence |
|---|---|---|---|
| 2026-12-08 | G0 | Screen 15+ candidates -> Top 2 (`Route 1: P3O+PF-MCTQ`, `Route 2: COPEx`) | `research/reports/2026-12-08_g0_topic_selection.md` |
| 2026-12-08 | G1–G3 | **`NO-GO` Route 2 (`COPEx`)** / **`GO` Route 1 (`P3O` + `PF-MCTQ`)** | `COPEx` `L=1` timed out at `600s`/trial on T4; `P3O` trained in `85–112s`/seed; `pf_control` passed `129/129` tests + `CartPole`/`MuJoCo Ant`. |
| 2026-12-08 | G4 Pilot | `ITERATE` (`ASG v1` -> `ASG v2`) | `ASG v1` (`r_post`) preserved `clean` but under-tempered `scale_mismatch_3x` (`-49.14` vs `-33.47`). |
| 2026-12-08 | G5 & G6 | **`GO` to `ASG v2`** | `ESS` blind (`r(ESS,Collapse)=-0.072, p=0.660`) and `25.4%` false rejection at light strip (`x≈5`); `pred_nll` `FRR_inf=1.8%`. |
| 2026-12-08 | G8 & G7 | **Refute `min_i r_i`, Adopt `NIS` ($z_t^2$) + Deadzone ($\tau_{\text{slow}}=1.8$)** | `min_i r_i` failed `scale_mismatch_3x`; `r_mean` (`B4`) collapsed `clean`; `M2_asg_nis` dominated `Triangulation` and beat `B2/B3/B7` on `LD2D scale_mismatch_3x`; deadzone `1.8` added to meet `<=5%` clean target. |
| 2026-12-08 | G9 | **Confirm H2 in Protocol A & B** | Retraining `P3O` with `student_t_nu2.5` collapsed light-strip visits (`0.187 -> 0.022`); `asg_nis` led `scale_mismatch_3x` in both protocols. |
| 2026-12-08 | G10 & Final | **`GO — Methodological & Empirical Contribution`** `[SUPERSEDED in part by 2026-12-08 Lit+Audit: ablation/novelty framing refined]` | `M2_asg_nis_dz` met `<=5%` clean target (`-2.5%`, `p=0.224`), beat `B0` (`p <= 0.0022`) across `student_t_df4`, `scale_mismatch_5x`, `burst_5x_t8_15`, `regime_switch_t16_30` on `LD2D` & 5/5 seeds on `Triangulation`, and outperformed every ablation. |
| 2026-12-08 | G11 Final | **`GO` (10-Seed Audited)** `[SUPERSEDED by 2026-12-08 Scientific Audit: 7 defects D1–D7 registered for G12]` | `M2_asg_nis_dz` passed 5% clean non-inferiority (`p=0.00875`, `-0.09%` overhead), beat `B0` (`Holm p<=0.00064`) on all heavy-tail/scale/burst/drift regimes across `10` seeds in both envs, and resolved `Triangulation seed=4` boundary convergence. Trade-offs vs `B4`/`B8` (3x/4x), `B2` (Student-t), and `B0` (LD2D 20% outlier) explicitly documented. |
| 2026-12-08 | Lit Audit & G12 Hold | **54-Paper Literature Audit Complete; `G12_PROTOCOL.md` Locked (Execution Held)** | Audited 54 papers against CrossRef/OpenAlex/arXiv (fixed `DelMoral2012`, `Mehra1972`, `Sage1969`, `Ting2007`, `Matsubara2022`, `Somani2013`, `Huang2017`; added 8 prior-art papers including `Kalif2026`, `Qiao2026_STVIARKF`, `Zhang2026_VBISPF`). Reframed `M2` strictly as causal covariance scaling; registered `D1–D8` in `FINAL_SCIENTIFIC_AUDIT.md` & `G12_PROTOCOL.md`. |
| 2026-12-08 | G12 Final | **`FINAL GO` (`D1–D8` Resolved, No `G13` Required)** | Full-text/appendix verification of 10 nearest prior art complete; G12 Kaggle T4 runs confirmed `5%` clean NI (return `p=0.00875`, RMSE `p=2.13e-10`), `M2` superiority over `B7_wolf_pred` (`p_holm<=6.99e-03`) and `Abl_no_deadzone` (`p_holm<=2.71e-03`) on `LD2D` (88-test Holm), stateful Protocol B `M2` (3 seeds: `clean=-11.52`, `-8.4%` return, `-49%` strip visits, `3x=-29.00`), negligible overhead (`-0.06%`/`+0.12%`), and `Tri seed=4` RNG decoupling (`D5`). All trade-offs (`B4`/`B8`, `B2`, `B0`) documented. |
| 2026-12-08 | Novelty Gate | **`GO` (Coursework + Scoped Empirical/Diagnostic Paper) / `NO-GO` (Breakthrough Divergence Claims)** | Audited `RAUKF`, `EMU-AMCPF`, `Kraske2026`, `WoLF`, `MAPF`, `Beta-SMC`, `P3O`, `Kalif2026` (`NOVELTY_MATRIX.md`); proved Propositions 1–6 (ESS invariance, Epistemic Dilution `2.1724` vs `2.1824` MC, heteroscedastic log-odds, 5-step recovery, and $\alpha_{\min}>0$ tail-PIF boundary); preserved `M2` & `G0–G12` untouched; specified future optional `TARGETED_EXPERIMENT_PROTOCOL.md`. |
| 2026-12-08 | M3 / Prop. 6 Gate | **`NO-GO` for `M3_epistemic_comp` (Preserve `M2` & `G0–G12`)** | Verified Prop. 6 equals dimensionless `Mohamed1999`/`Akhlaghi2017` Eq. (9) ($\hat{R}_k = S_k - H P_k^- H^T$). Pre-registered 20-seed CPU pilot (`M3_CPU_PILOT_PROTOCOL.md`) failed 5% clean NI (`M3=0.257` vs `B0=0.251`, `p_ni=0.298`) with `<3%` gain on `scale_2.5x/5x/shift` (`p>=0.069`). GPU run cancelled; `P1` & `P5b` math refined. |
| 2026-12-08 | M4 Decision-Aware Gate | **`NO-GO` for `M4_decision_aware` (Stop; Retain `M2_asg_nis_dz` Final)** | Added `LacosteJulien2011`, `Cobb2018`, `Kusmierczyk2019`, `Ma2020_DPFRL` (`61` papers); diagnosed `G12 Protocol B` bimodal `s=0` confounding (`strip=0.009` in `B0`); ran pre-registered 30-seed CPU pilot (`M4_CPU_PILOT_PROTOCOL.md`): `M4` failed `5%` clean NI (`p=0.586`) with zero significant return/IG gain over `M2` (`p>=0.157`) or `M4_eig_only` (`p>=0.183`). Stopped at 1 pilot round; `M2` retained. |


---

## Decision: Bayesian ML Pivot (`PS-GB-SMC`) — `NO-GO` at CPU Pilot Gate (2026-12-08)

- **Context:** Investigated 5 Bayesian ML directions ([TOPIC_SELECTION_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/research/literature/TOPIC_SELECTION_MATRIX.md)); selected `PS-GB-SMC` (parallel $\beta$-SMC bank with causal prequential closed-form CRPS Gibbs update).
- **Empirical Outcome (`results/ps_gb_smc_cpu_pilot.json`, 30 paired seeds):**
  - `PS_GB_SMC` beat `B0_standard_bayes` on `RMSE`, `CRPS`, and `cov90` across all 5 regimes (`p_holm <= 0.00466`) and beat `Abl_log_score_BMA` across all 5 regimes.
  - **Failed Criterion 1 of `PS_GB_SMC_CPU_PROTOCOL.md`:** `clean` `E[beta] = 0.137 >= 0.10` and `clean_5pct_noninferiority_p = 0.9906` (`return` `-24.25` vs `-22.25`).
- **Action:** Per the pre-registered stop rule, do **not** retune hyperparameters post-hoc or spend Kaggle T4 GPU hours. Issue `NO-GO` for the pivot and preserve `M2_asg_nis_dz` + `G0–G12` intact.


---

## Decision: Final Audit of `PS-GB-SMC` (Equal `512`-Particle Filtering Benchmark) — `NO-GO` Confirmed (2026-12-08)

- **Audit Triggered:** Fixed `M2`/`B8` weight bug from the earlier pilot, equalized particle budget (`512` particles), added `FixedEns_512` control, removed policy confounder, and audited mathematical & literature novelty ([PS_GB_SMC_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/PS_GB_SMC_AUDIT.md)).
- **Result ([results/ps_gb_smc_filtering_benchmark.json](file:///d:/Hoc-Bayesian/DOAN/results/ps_gb_smc_filtering_benchmark.json)):**
  - `PS_GB_SMC_512` fails `clean` 5% non-inferiority vs `B0_bayes_512` (`RMSE` `p=0.412`, `state_CRPS` `p=0.256`).
  - `M2_asg_512` outperforms `PS_GB_SMC_512` on `RMSE` and `state_CRPS` in all 5 regimes (`p_holm <= 0.0393` on all 4 misspecified regimes), and `B3_beta_512` beats `PS_GB_SMC_512` on `RMSE` in `student_t_df3`, `burst_5x`, and `outlier_20pct`.
- **Final Decision:** Confirm **`NO-GO`** for `PS-GB-SMC`; zero GPU spent; retain `M2_asg_nis_dz` + `G0–G12` as final validated project.


---

## Decision: Independent Scientific Peer Review Panel (`2026-12-08`)

- **Audit Scope:** Primary source verification across `src/`, `kaggle/`, `results/g12_stats_summary.json`, `results/p3o_g12_*`, `research/methodology/`, `research/literature/`, and `M3/M4/PS-GB-SMC` pilots (`0` GPU hours, `0` code edits).
- **Track A (Bayesian ML Coursework):** **`MAJOR REVISION`** — Mandatory framing, terminology, and non-parametric `Triangulation seed=4` statistical revisions required prior to defense (see [META_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/META_REVIEW.md) & [FINAL_RESEARCH_DECISION.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/FINAL_RESEARCH_DECISION.md)).
- **Track B (International Publication):** **`NO-GO`** — Do not write an international manuscript on `M2` (`Novelty 2.7/10`, `6/8` `LD2D` Holm losses, `G7->G12` overlap, `-49%` `G9` strip visits) or `PS-GB-SMC` (`NO-GO`).
