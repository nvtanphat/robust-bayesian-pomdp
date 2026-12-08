# Rejection Risk Matrix (Coursework Defense & Peer-Reviewed Publication)

> Grounded strictly in verified code, mathematical derivations, and `G0–G12` + `M3/M4/PS-GB-SMC` experimental artifacts.

---

## 1. Coursework Defense Risk Matrix (Bayesian ML Instructor / Committee)

| Risk ID | Risk Description | Severity | Likelihood | Primary Trigger in Repo | Concrete Mitigation |
|---|---|---|---|---|---|
| **C1** | **"Where is the Bayesian inference in `M2`?"** (`M2` is thresholded covariance inflation, not a posterior/prior model.) | **Critical** | **Very High** | `src/filters/asg_filter.py` lines 80–90 (`tau_fast=3.0, tau_slow=1.8, alpha_t = min(...)`); Prop. 1(b). | Reframe `M2` explicitly as an adaptive plug-in baseline evaluated alongside genuine Bayesian/generalized-Bayes filters (`B0`, `B2`, `B3`, `PS-GB-SMC`); center the defense on Prop. 2–4, `G8/G11` UQ calibration, and the `M3`/`M4`/`PS-GB-SMC` negative findings. |
| **C2** | **Confounding of `Triangulation` parametric stats by diverged `seed=4` (`-5914`).** | **High** | **High** | `results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json` (`seed=4` `-5914.36` vs others `-61` to `-168`); `g12_stats.py` NI margin `33.31`. | Add converged-subset (`9/10` seeds) + paired Wilcoxon/median/IQR breakdown alongside `10`-seed summary (`0` GPU cost). |
| **C3** | **Hyperparameter tuning on evaluation benchmark (`G7 -> G12` leakage).** | **High** | **High** | `G7_METHOD_VALIDATION.md` line 50 (`tau_slow=1.8` added to meet `LD2D <= 5%` clean target on `seeds 0..2`, reused in `G12` `seeds 0..9`). | Explicitly disclose that `G12` tests in-domain consistency on `LD2D`/`Tri` rather than unseen held-out domains; cite `G11` synthetic SSM + unseen corruptions carefully with caveats. |
| **C4** | **Terminology error: "epistemic variance" for state dispersion $v_t^{\text{state}}$.** | **Medium** | **High** | `src/utils/metrics.py` / `MATHEMATICAL_DERIVATION.md` (`epi_var` = weighted variance of `mu(s_t^{(i)})`). | Clarify in slides/report that `v_t^{state}` is **predictive state-dispersion**, not parameter/model epistemic uncertainty (already noted in `PRIOR_ART_AUDIT.md` line 36). |
| **C5** | **Failed active-perception preservation under retraining (`G9 Protocol B`) & `n=3` confounding.** | **Medium** | **High** | `results/g12_stats_summary.json` (`-8.38%` clean return, `-49.17%` strip visits; `B0 seed=0` `strip=0.009`). | Report `G9 Protocol B` strictly as an **open limitation / negative result** (frozen-policy robustness $\neq$ end-to-end active-sensing preservation). |

---

## 2. International Publication Rejection Risk Matrix (NeurIPS / ICML / ICLR / IEEE / Bayesian Journals)

| Risk ID | Rejection Reason | Severity | Likelihood | Primary Trigger | Can Be Fixed Without New Research? |
|---|---|---|---|---|---|
| **P1** | **Lack of Algorithmic Novelty** (`M2` = `Mehra1970` + `Zheng2018_RAUKF` + `Ozkan2013_MAPF` + `Wang2026_EMU_AMCPF`; `PS-GB-SMC` = `DMA` + `FBP` + `Beta-SMC`). | **Fatal** | **Near 100%** | `PRIOR_ART_AUDIT.md`, `PS_GB_SMC_AUDIT.md` | **No.** Requires genuinely new, empirically superior Bayesian theory/algorithm (`M3`, `M4`, `PS-GB-SMC` all failed `NO-GO`). |
| **P2** | **Non-Dominant Empirical Performance (`M2` loses on `6/8` `LD2D` & `5/8` `Tri` conditions in `G12`).** | **Fatal** | **Very High** | `results/g12_stats_summary.json` (`B0`, `B2`, `B4`, `B5`, `B8`, `Abl_no_deadzone` all beat `M2` in specific regimes). | **No.** Reflects fundamental precision–robustness trade-off of scalar plug-in `M2`. |
| **P3** | **Missing Head-to-Head Upstream Prior Art (`RAUKF`, `MAPF`, `EMU-AMCPF`, exact Kalman `WoLF`).** | **Fatal** | **Very High** | `kaggle/p3o_g12_ld2d/run.py` (`B7_wolf_*` are custom SMC approximations; zero `RAUKF`/`MAPF`/`EMU-AMCPF` runs). | Requires implementing & running exact prior-art baselines on matched domains. |
| **P4** | **Benchmark Leakage (`G7->G12`) & Narrow Domain Scope (`2` toy POMDPs at `M=32`).** | **Fatal** | **High** | `G7_METHOD_VALIDATION.md` line 50; `G12` `if False:` particle sensitivity. | Requires brand-new held-out continuous POMDP / nonlinear SSM domains + multi-$M$ runs. |
| **P5** | **Severe Calibration Deficit Under Scale Mismatch (`G11 cov90 = 0.578` at `3x`, `0.504` at `4x`).** | **High** | **High** | `G8_BAYESIAN_CALIBRATION.md` lines 65–69. | **No** for fixed `M2`; intrinsic consequence of Prop. 3 (*Epistemic Dilution*). |
| **P6** | **Broken Retrained Policy Performance (`-8.4%` clean return, `-49%` strip visits).** | **High** | **High** | `G12_FINAL_VALIDATION.md` line 10; `g12_stats_summary.json`. | Only honest if positioned as a *diagnostic negative finding*, not a proposed solution. |
