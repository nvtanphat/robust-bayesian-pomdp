# Reviewer 2 — Algorithmic Novelty Expert

- **Role:** Independent Algorithmic Novelty & Prior-Art Reviewer
- **Confidence:** `5 / 5` (directly verified `src/filters/asg_filter.py`, `src/filters/ps_gb_smc.py`, `kaggle/p3o_g12_ld2d/run.py`, `kaggle/p3o_g12_tri_g9/run.py`, `PRIOR_ART_AUDIT.md`, `NOVELTY_MATRIX.md`, `RESEARCH_GAP_VERIFICATION.md`, and `LITERATURE_REVIEW.csv`).
- **Overall Recommendation:** **Reject (NO-GO) for Methodological/Algorithmic Publication; Major Reframing Required for Coursework.**

---

## 1. Summary

The authors propose `M2_asg_nis_dz`, a scalar observation-covariance-inflation particle reweighting rule driven by predictive Normalized Innovation Squared (`z2`), an asymmetric EMA tracker (`trk`), a deadzone (`tau_slow=1.8`), and a fast outlier gate (`tau_fast=3.0`). A secondary pivot (`PS-GB-SMC`) combined `Beta-SMC` branches using prequential closed-form `CRPS` model weights, which failed pre-registered `NO-GO` gates twice (`results/ps_gb_smc_cpu_pilot.json` and `results/ps_gb_smc_filtering_benchmark.json`).

---

## 2. Direct Prior-Art Equivalence & Overlap Check

| Mechanism in `M2` / `PS-GB-SMC` | Nearest Prior Art | Mathematical / Algorithmic Equivalence | Real Difference |
|---|---|---|---|
| **Scalar Covariance Scaling** ($\alpha_t \ell_{\text{quad}} + \ell_{\text{det}}$) | `Mehra1970` / `Mehra1972`; `Sarkka2009`; `Qiao2026_STVIARKF` | **100% Algebraically Identical** to standard Gaussian update with $R_t(s) = R(s)/\alpha_t$ (Prop. 1b). | None algorithmically; Prop. 4 merely notes that keeping $\ell_{\text{det}}(s)$ unscaled preserves heteroscedastic log-determinant ratios compared to full tempering $\alpha_t(\ell_{\text{quad}}+\ell_{\text{det}})$. |
| **Total-Variance Predictive NIS ($z_t^2$)** | `Mohamed1999`; `Akhlaghi2017`; `Zheng2018_RAUKF` (Eq. 17) | Standard innovation normalization $e_t^\top S_t^{-1} e_t / D$ using predicted observation covariance $S_t = H P^- H^\top + R$ (diagonalized here for particles). | Applied to non-parametric heteroscedastic particle clouds rather than linearized Gaussian EKF/UKF covariances. |
| **Nominal Deadzone + Conditional Trigger** | `Zheng2018_RAUKF` (Eqs. 17–18); `DuranMartin2024` (`WoLF-TMD`); `Wang2026_EMU_AMCPF` (Eq. 61) | `RAUKF` gates covariance adaptation with a $\chi^2$ innovation test and stays exact nominal inside the threshold; `WoLF-TMD` defines an exact nominal acceptance region. | Replaces `RAUKF` $\chi^2$ threshold + window with heuristic constants `tau_slow = 1.8`, `tau_fast = 3.0`, and `alpha_min = 0.05`. |
| **Asymmetric EMA Tracker** | `Mehra1972`; `Ozkan2013_MAPF` (Alg. 1) | Standard exponential forgetting / sliding-window residual tracking. `MAPF` goes further by maintaining a per-particle Bayesian conjugate inverse-Wishart posterior. | Uses two hardcoded asymmetric decay constants (`gamma_up=0.20, gamma_down=0.50`) on a single shared scalar `trk` instead of per-particle sufficient statistics. |
| **Adaptive Learning-Rate / `Beta-SMC` / `PS-GB-SMC`** | `Boustati2020_BetaSMC`; `Raftery2010_DMA`; `LoaizaMaya2021_FBP`; `Pacchiardi2024_ScoringLFI` | `PS-GB-SMC` uses `Raftery2010` parallel-filter DMA architecture without particle mixing + `LoaizaMaya2021` `CRPS` Gibbs weights + `Boustati2020` $\beta$-SMC experts. | Incremental synthesis only; empirically dominated by `M2` and `B0`/`B3` at equal `512`-particle budget. |

---

## 3. Strict Contribution Classification

| Claimed Contribution | Classification | Justification |
|---|---|---|
| Dual-gate asymmetric `M2_asg_nis_dz` update | **Incremental Engineering Combination** | Combines known covariance scaling (`Mehra1970`), innovation deadzone (`Zheng2018`), and EMA smoothing (`Ozkan2013`) with 6 tuned constants. |
| Unscaled $\ell_{\text{det}}(s)$ in heteroscedastic SMC (Prop. 4) | **Known Result / Elementary Algebra** | Directly equivalent to Gaussian variance scaling $R/\alpha_t$ vs. likelihood tempering $p(y|s)^{\alpha_t}$; trivial algebra of Gaussian densities. |
| ESS invariance to uniform likelihood shifts (Prop. 2) | **Analytical Contribution (Elementary)** | One-line softmax invariance proof, useful diagnostically alongside `G5` (`r = -0.072` vs collapse) to critique naive ESS monitoring. |
| Epistemic Dilution in Predictive NIS (Prop. 3) | **Analytical Contribution (Genuine Diagnosis)** | Clean Law-of-Total-Variance decomposition ($\mathbb{E}[z_t^2] = 1 + (c^2-1)\bar{\rho}_t$) explaining why state spread masks observation scale mismatch. |
| Controlled empirical characterization in `P3O` (`G12`, `G8/G11`) | **Empirical Contribution (Scoped)** | Systematically maps clean-vs-robustness trade-offs across 11 baselines, with honest negative `G9 Protocol B`, `M3`, `M4`, `PS-GB-SMC` outcomes. |
| `PS-GB-SMC` CRPS-DMA over $\beta$-SMC | **Incremental / Unsupported (`NO-GO`)** | Overlaps `Raftery2010_DMA` + `LoaizaMaya2021_FBP` + `Boustati2020`, lacks conditional cross-branch mixing, and failed equal-budget benchmark. |
| Universal robustness or `WoLF`/`RAUKF`/`EMU-AMCPF` superiority | **Unsupported Claim** | No experiments against `RAUKF`, `MAPF`, or `EMU-AMCPF`; `B7_wolf_*` are simplified SMC variants; `M2` loses on `6/8` `LD2D` regimes to `B0`/`B2`/`B4`/`B5`/`B8`. |

---

## 4. The Core Novelty Question

> **If all new branding and acronyms (`ASG`, `NIS-DZ`, `fast/slow gate`, `PS-GB-SMC`) are stripped away, what algorithmic contribution remains in `M2` that prior art has not already solved?**

**Answer:** **Practically none at the level of filtering algorithms.**
Strip away the naming, and `M2` is a **shared-scalar adaptive covariance-inflating Gaussian particle weighter ($R_t = R/\alpha_t$) with two hand-set innovation thresholds ($\tau_{\text{fast}}=3.0, \tau_{\text{slow}}=1.8$), a clip at $[1, 25]$, an asymmetric EMA ($\gamma \in \{0.2, 0.5\}$), and a floor $\alpha_{\min}=0.05$**. Every individual component—scalar covariance inflation, NIS normalization, innovation deadzone for clean-case preservation, and exponential forgetting—is textbook or published prior art (`Mehra1970`, `Ozkan2013_MAPF`, `Zheng2018_RAUKF`, `DuranMartin2024_WoLF`, `Wang2026_EMU_AMCPF`). The only distinctive aspect is **applying and diagnosing this specific rule inside closed-loop `P3O` heteroscedastic active-perception POMDPs** (`LightDark2D`, `Triangulation`)—and even there, `M2` neither dominates simpler baselines (`B4`/`B8` beat `M2` on `3x/4x/drift`; `B2` beats `M2` on `Student-t`; `B0` beats `M2` on `LD2D outlier_20pct`; `Abl_no_deadzone` beats `M2` on `Triangulation`) nor preserves clean active sensing under policy retraining (`G9 Protocol B`: `-8.4%` return, `-49%` strip visits).

**Reviewer Verdict on Novelty:** **Insufficient for an international algorithmic ML/Bayesian paper.** Using `67+` reviewed papers and extensive negative pilots (`M3`, `M4`, `PS-GB-SMC`) does not convert an incremental plug-in heuristic into a novel algorithm.

---

## 5. Strengths & Weaknesses Summary

- **Strengths:** Rare honesty in `PRIOR_ART_AUDIT.md` and `NOVELTY_MATRIX.md` retracting overclaimed novelty; rigorous falsification of `M3` (shown equivalent to `Akhlaghi2017` Eq. 9), `M4`, and `PS-GB-SMC`; clear analytical insights (Prop. 2–4).
- **Major Weaknesses:** Zero genuine algorithmic breakthrough; direct conceptual overlap with `Zheng2018_RAUKF`, `Ozkan2013_MAPF`, `Wang2026_EMU_AMCPF`, and `DuranMartin2024_WoLF` with **zero empirical comparison against those actual upstream implementations** (`RAUKF`, `MAPF`, `EMU-AMCPF`); `M2` is beaten on most individual regimes by simple baselines in `G12`.
- **Minor Weaknesses:** Literature table includes many `Abstract/Excerpt`-only entries beyond the ~10–15 close papers actually read in full.

---

## 6. Questions & Potential Rejection Reasons

1. *Why wasn't `M2` benchmarked head-to-head against `Ozkan2013_MAPF`, `Zheng2018_RAUKF`, or `Wang2026_EMU_AMCPF` instead of custom simplified proxies (`B7_wolf_imq`, `B7_wolf_pred`)?*
2. *If `Abl_no_deadzone` (`tau_slow=1.0`) beats `M2` on `Triangulation` (`clean`, `outlier_20pct`, `student_t`, `scale_3x`, `drift`) AND beats `M2` on `LD2D student_t/scale_3x/4x/drift`, and `B4`/`B8`/`B2`/`B0` beat `M2` on `6/8` `LD2D` regimes, what problem does `M2` uniquely solve better than known methods?*
3. *Since all 3 attempts to add genuine novelty (`M3`, `M4`, `PS-GB-SMC`) failed `NO-GO`, why should this work be published rather than documented as a negative/diagnostic technical report?*

---

## 7. Rubric Scores (1–10)

| Criterion | Score | Grounded Justification |
|---|---|---|
| **Bayesian Relevance** | **5 / 10** | Evaluates Bayesian SMC filters, but `M2` itself is a frequentist/plug-in covariance scaling rule. |
| **Research Significance** | **6 / 10** | Diagnostic lessons (`ESS` blindness, `Epistemic Dilution`, heteroscedastic tempering loss) are valuable if framed as a benchmark/analysis study. |
| **Algorithmic Novelty** | **2 / 10** | `M2` is an incremental heuristic assembly of known ingredients (`Mehra1970`, `Zheng2018`, `Ozkan2013`); `PS-GB-SMC` is incremental DMA+FBP+`Beta-SMC` (`NO-GO`). |
| **Mathematical Soundness** | **7 / 10** | Propositions 1–6 are algebraically coherent and self-critical, though mostly elementary consequences of Gaussian identities. |
| **Experimental Rigor** | **6 / 10** | Extensive `G12` runs & Holm corrections, undermined by `G7->G12` tuning reuse and missing upstream code comparisons. |
| **Baseline Fairness** | **5 / 10** | Missing `MAPF`/`RAUKF`/`EMU-AMCPF`; `B7` baselines are approximate SMC adaptations with clamped `alpha_min=0.05`. |
| **Reproducibility** | **8 / 10** | Exact Kaggle scripts, fixed git hash `f700fc7`, unit tests, and complete negative-result logs. |
| **Publication Readiness** | **3 / 10** | Immediate **Reject (`NO-GO`)** at any venue expecting an algorithmic contribution. |
