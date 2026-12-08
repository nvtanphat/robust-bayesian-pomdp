# Reviewer 1 — Bayesian Machine Learning Expert

- **Role:** Independent Bayesian Machine Learning Reviewer
- **Confidence:** `5 / 5` (directly verified [asg_filter.py](file:///d:/Hoc-Bayesian/DOAN/src/filters/asg_filter.py), [ps_gb_smc.py](file:///d:/Hoc-Bayesian/DOAN/src/filters/ps_gb_smc.py), [MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/MATHEMATICAL_DERIVATION.md), [PS_GB_SMC_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/PS_GB_SMC_DERIVATION.md), [g8_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g8_calibration.py), [g11_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g11_calibration.py), and `G5–G12` + `M3/M4/PS-GB-SMC` results).
- **Overall Recommendation:** **Major Revision Required for Bayesian ML Coursework; Reject (NO-GO) for International Bayesian ML Publication.**

---

## 1. Summary

The repository studies sequential state estimation and closed-loop active perception in continuous POMDPs (`LightDark2D`, `Triangulation`) under observation misspecification (outliers, Student-$t$ heavy tails, scale inflation, bursts, drift). Its primary locked filter, `M2_asg_nis_dz`, adapts particle reweighting via a causal Law-of-Total-Variance predictive innovation statistic $z_t^2$, an asymmetric EMA tracker $\hat{s}_t$, a slow deadzone ($\tau_{\text{slow}}=1.8$), a fast gate ($\tau_{\text{fast}}=3.0$), and unscaled log-determinant Gaussian weighting. Alongside `M2`, the authors conducted Bayesian posterior calibration studies (`G8`, `G11`), mechanistic diagnostics (`G5`, `G6`, Propositions 1–6), and three failed extension pilots (`M3`, `M4`, `PS-GB-SMC`).

---

## 2. Core Bayesian ML Evaluation

1. **Is this genuinely a Bayesian Machine Learning topic?**
   - **Problem domain & diagnostics: Yes.** Misspecified Sequential Monte Carlo (`SMC`), generalized Bayesian tempering vs. covariance inflation, predictive uncertainty vs. particle degeneracy, and posterior calibration (`CRPS`, `Energy Score`, $W_1$, `cov90` against a `2048`-particle oracle in `G8`/`G11`) sit squarely in Bayesian ML.
   - **Primary method (`M2_asg_nis_dz`): Borderline / Weak.** As Proposition 1(b) and [PRIOR_ART_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/literature/PRIOR_ART_AUDIT.md) acknowledge, `M2` is a **causal plug-in covariance inflation rule** $R_t(s) = R(s)/\alpha_t$ whose scalar $\alpha_t$ is chosen deterministically from the current observation $y_t$ via two ad-hoc thresholds ($\tau_{\text{fast}}=3.0, \tau_{\text{slow}}=1.8$). There is **no** prior over a latent scale variable $c_t$, **no** coherent hierarchical Bayesian posterior $p(s_t, c_t \mid y_{1:t})$, **no** marginal likelihood/evidence calculation, and **no** principled loss-theoretic generalized Bayesian divergence (unlike `B3_beta_div` or `M3/PS-GB-SMC`).
2. **Role of Prior, Likelihood, Posterior, and Predictive Uncertainty:**
   - **Prior & Predictive Belief:** Particle propagation + Law of Total Variance ($\hat{V}_{t,d} = \bar{\sigma}_{t,d}^2 + v_{t,d}^{\text{state}} + \epsilon$) cleanly separates aleatoric sensor variance from state-ensemble dispersion.
   - **Likelihood:** Replaced when $\alpha_t < 1$ by $\mathcal{N}(y_t; \mu(s), R(s)/\alpha_t)$ (Propositions 1(b), 4). Notice this changes the effective Bayesian model *post-hoc after seeing $y_t$*, violating coherent Bayesian conditioning when $\alpha_t < 1$.
   - **Posterior & UQ:** `G8`/`G11` (`g11_calibration.py`) properly measure empirical `CRPS`, `Energy Score`, $W_1$, and `cov90`, proving that on `scale_mismatch_3x` (`G11`), `M2` achieves only `cov90 = 0.578` and `W1`/`CRPS = 0.373` (worse than `B4_iae_scale` `cov90 = 0.778`, `CRPS = 0.254`), while preserving `clean` calibration (`cov90 = 0.880` vs `B0` `0.883`).
3. **Standard Bayes vs. Generalized Bayes vs. Adaptive Approximate Inference:**
   - `B0_standard_bayes`: Exact SMC approximation to standard Bayes.
   - `B3_beta_div` / `B1_fixed_tempered`: Genuine generalized Bayesian updates ($\beta$-divergence / power likelihood).
   - `M2_asg_nis_dz`: **Not generalized Bayes**—it is **adaptive heuristic covariance-plug-in SMC**.
   - `M4_decision_aware`: Decision-dependent heuristic threshold modulation (failed `NO-GO` in 30-seed pilot, `p_ni = 0.586`).
   - `PS-GB-SMC`: Genuine generalized Bayesian DMA synthesis (`Boustati2020` + `CRPS` Gibbs weights), but mathematically lacks cross-branch particle mixing and failed both equal-budget parity (`p = 0.412` on `RMSE`) and `M2` comparison (`NO-GO`).
4. **Mathematical Validity of Propositions 1–6 ([MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/MATHEMATICAL_DERIVATION.md)):**
   - **Prop. 1(a)-(b) & Prop. 2 & Prop. 4 & Prop. 5(a):** Algebraically exact under their stated definitions. However, Prop. 1(b) and Prop. 4 are **elementary consequences of multivariate normal log-density scaling**, not deep theorems.
   - **Prop. 3 (*Epistemic Dilution*):** Exact identity $\mathbb{E}[z_t^2] = 1 + (c^2 - 1)\bar{\rho}_t$ holds **only** when $\hat{p}_t(s_t)$ equals the exact prior state distribution, moments are exact, and observations are diagonal Gaussian. In nonlinear SMC with $M=32$ particles (`G12`), finite-sample degeneracy and prior misspecification violate these ideal assumptions, and calling state dispersion $v_{t,d}^{\text{state}}$ "epistemic uncertainty" without qualification conflates filter state variance with model/parameter uncertainty.
   - **Prop. 5(b):** Correctly walks back an earlier false claim of bounded global PIF ($\alpha_{\min}=0.05 > 0$ gives $20\times$ damping, not robustness like $\alpha_{\min}=0$).
   - **Prop. 6 (`M3`):** Proved self-defeating (`Akhlaghi2017` subtraction non-positivity + $\bar{\rho}_t^{-2}$ variance explosion -> confirmed by `M3` `NO-GO`).
   - **`PS-GB-SMC` Prop. 3 (`PS_GB_SMC_DERIVATION.md`):** Overstated asymptotic clean concentration; symmetric $\epsilon_{\text{switch}} = 0.05$ bounds stationary $q_\infty(0) < 1$ (`q0 = 0.401`, `E[beta] = 0.139` observed).

---

## 3. Strengths

1. **Honest Mechanistic Diagnostics:** Propositions 2–4 explain *why* ESS fails under uniform shocks (`G5`), *why* prior state dispersion dilutes innovation-based scale detection (Prop. 3), and *why* full likelihood tempering penalizes precision-seeking in heteroscedastic sensors (`LightDark2D`, Prop. 4).
2. **Rigorous Negative Falsification:** Unlike typical student projects that hide failed attempts, `M3`, `M4`, and `PS-GB-SMC` were pre-registered and terminated cleanly on empirical `NO-GO` evidence.
3. **Posterior Calibration Infrastructure (`G8`/`G11`):** Evaluating `CRPS`, `Energy Score`, $W_1$, and `cov90` against a `2048`-particle reference demonstrates genuine Bayesian statistical hygiene beyond RL episodic return.

---

## 4. Major Weaknesses

1. **Weak Algorithmic Bayesian Depth of `M2`:** `M2` is a hand-tuned, threshold-based plug-in variance multiplier (`tau_fast=3.0, tau_slow=1.8, gamma_up=0.20, gamma_down=0.50, alpha_min=0.05`), not a principled Bayesian hierarchical, variational, or generalized-Bayes estimator.
2. **Misnomer of "Epistemic Variance" & Diagonal Assumption:** `compute_nis` uses diagonal particle variance $\hat{V}_{t,d}$ (`eps_var = 1e-8`) rather than full covariance Mahalanobis distance, ignoring cross-dimension correlations in `LightDark2D` ($D=2$) and treating state-posterior spread as "epistemic uncertainty."
3. **No Coherent Posterior Calibration Under `scale_mismatch_3x/4x`:** In `G11`, `M2` covers only `57.8%` (`scale_3x`) and `50.4%` (`scale_4x`) at nominal `90%` intervals (`Cal Error = 0.297, 0.364`), severely under-covering compared to `B4_iae_scale` (`0.778`, `Cal Error = 0.119`). In `G9 Protocol B` retraining, `M2` collapses clean active perception (`-8.4%` return, `-49%` strip visits).
4. **All Three Principled Bayesian Extensions Failed:** Every attempt to replace `M2`'s heuristic with genuine Bayesian inference (`M3` hierarchical scale estimate, `M4` decision-aware EIG, `PS-GB-SMC` proper-scoring BMA) failed pre-registered benchmarks (`NO-GO`), leaving the project with a heuristic filter as its surviving artifact.

---

## 5. Minor Weaknesses

1. `PS-GB-SMC` Markov transition notation in `PS_GB_SMC_DERIVATION.md` blurs independent-expert DMA with coupled Markov-switching SMC (subsequently corrected in `PS_GB_SMC_AUDIT.md`).
2. `G12` POMDP evaluation tracks only `mean_belief_rmse` (Euclidean error) and `return`, omitting `CRPS`, `Energy Score`, and `cov90` inside the `P3O` closed loop.

---

## 6. Hardest Defense Questions (Bayesian ML Instructor / Reviewer)

1. *"Where is the Bayesian model in `M2`? What is your prior over observation corruption, what is your posterior over the scale factor, and why is thresholding $z_t^2$ at $1.8$ and $3.0$ not just an engineering control heuristic?"*
   - **Can current evidence answer this?** **Partially / Defensively only.** Current evidence *must* concede `M2` is a causal plug-in filter (not a posterior over noise parameters), and justify why simple hierarchical (`M3`) and BMA (`PS-GB-SMC`) Bayesian alternatives failed or lost on `RMSE`.
2. *"Your own G11 table shows `M2` only achieves `57.8%` coverage for a `90%` credible interval under `3x` scale mismatch—why should a Bayesian ML panel consider `M2` well-calibrated under misspecification?"*
   - **Can current evidence answer this?** **No**, except by pointing to Prop. 3 (Epistemic Dilution) and admitting `M2` under-reacts to persistent scale mismatch while protecting `clean` (`cov90 = 0.880`).
3. *"Why does Prop. 3 call particle dispersion $v_t^{\text{state}}$ 'epistemic uncertainty' when the true state itself is random under $p(s_t \mid y_{1:t-1})$?"*
   - **Can current evidence answer this?** Requires explicit terminology correction (`state-prediction dispersion` vs. parameter epistemic uncertainty).
4. *"When `P3O` is actually trained inside `M2` (`G9 Protocol B`), clean active information-seeking drops by `49%`. Does robust filtering fundamentally conflict with Bayesian dual control?"*
   - **Can current evidence answer this?** **Inconclusive (`n=3` seeds, confounded by `B0 seed=0` having `strip=0.009`).**

---

## 7. Rubric Scores (1–10) & Required Evidence

| Criterion | Score | Grounded Justification |
|---|---|---|
| **Bayesian Relevance** | **6 / 10** | Strong Bayesian diagnostics/UQ (`G8/G11`, Prop. 2–4, `PS-GB-SMC` audit), but core method `M2` is a plug-in heuristic rather than Bayesian inference. |
| **Research Significance** | **6 / 10** | Identifying ESS blindness & clean-vs-robust trade-off in heteroscedastic active sensing is meaningful, though limited by domain narrowness. |
| **Algorithmic Novelty** | **3 / 10** | `M2` is covariance scaling + thresholded NIS gating + asymmetric EMA; all principled extensions (`M3`, `M4`, `PS-GB-SMC`) failed `NO-GO`. |
| **Mathematical Soundness** | **7 / 10** | Prop. 1–5 are valid under stated assumptions (with Prop. 5b boundary fixed), though ideal predictive assumptions break in finite-$M$ POMDPs. |
| **Experimental Rigor** | **6 / 10** | Strong 10-seed Holm stats in `G12` & honest `NO-GO` logs, but marred by `G7->G12` tuning overlap, `Tri seed=4` distortion, and `n=3` `G9` instability. |
| **Baseline Fairness** | **5 / 10** | `B7_wolf_pred` added in `D8`, but `RAUKF`, `MAPF`, `EMU-AMCPF` not run; `M2` loses on `6/8` `LD2D` regimes to `B0`/`B2`/`B4`/`B5`/`B8`. |
| **Reproducibility** | **8 / 10** | Clean modular code, deterministic seeds, `16/16` tests, preserved raw JSONs, and exact pinned upstream `particle-pomdp` commit. |
| **Publication Readiness** | **4 / 10** | Not publishable as an algorithmic Bayesian ML paper; requires major reframing and new held-out validation even for an empirical/diagnostic venue. |
