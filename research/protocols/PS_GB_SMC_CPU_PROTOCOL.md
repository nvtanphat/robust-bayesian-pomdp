# Pre-Registered CPU Pilot Protocol: `PS-GB-SMC`

> **Status:** LOCKED prior to implementation and execution  
> **Fallback Preservation:** `M2_asg_nis_dz`, `G0–G12`, and `M3/M4` artifacts remain untouched.

---

## 1. Objective & Hypothesis

Test whether **Prequential Scoring-Rule Generalized Bayesian SMC (`PS-GB-SMC`)** resolves the clean-vs-robust trade-off of fixed-$\beta$ `Beta-SMC` (`Boustati2020_BetaSMC`) in heteroscedastic active-sensing state-space models, without heuristic NIS deadzones.

**Falsifiable Hypotheses:**
- **H1 (Clean Exact-Bayes Recovery):** Under well-specified `clean` observations, `PS-GB-SMC` concentrates posterior mass on $\beta_1 = 0$ ($\mathbb{E}[\beta_t] < 0.10$), maintains calibrated 90% credible intervals (`cov90 >= 0.85`), and passes 5% relative non-inferiority vs `B0_standard_bayes` on episode `return`, while strictly outperforming fixed `B3_beta_div` ($\beta = 0.20$).
- **H2 (Adaptive Divergence & Robustness):** Under persistent misspecification (`student_t_df3`, `scale_3x`, `burst_5x`), `PS-GB-SMC` shifts posterior mass $\mathbb{E}[\beta_t]$ upward relative to `clean` and significantly improves posterior accuracy (`RMSE` / `CRPS`) or `return` over `B0_standard_bayes`.
- **H3 (Bounded Proper Scoring Rule):** On heavy-tailed/outlier regimes, closed-form `CRPS` scoring outperforms unbounded predictive `log-score` (`Abl_log_score_BMA`).

---

## 2. Experimental Design (Locked Hyperparameters & Simulator)

- **Environment:** 2D Heteroscedastic Light-Dark Active-Perception POMDP (`T = 40` steps, `d_s = 2`, `D = 2`):
  - Light strip at $x = 2.0$: $\sigma(s) = 0.05 + 0.45 \cdot \min(|x - 2.0|, 2.0)$ (low noise near $x=2.0$, high noise in dark region).
  - Goal at $g = (0.0, 0.0)$; start $s_0 \sim \mathcal{N}((-1.5, 1.5), 0.5^2 I_2)$.
  - Active-sensing belief-space controller: trades off goal-seeking with information gain toward the light strip when posterior variance is high.
- **Particle Budget:** `M = 128` particles per branch, systematic resampling at `ESS < 0.5 M`.
- **Paired Seeds:** `30` independent seeds (`0..29`), identical initial states, transitions, and observation noise draws across all 6 methods.

### Methods Compared (6)
1. `B0_standard_bayes`: Standard Bayes SMC ($\beta = 0$).
2. `B3_beta_div`: Fixed $\beta = 0.20$ `Beta-SMC` (`Boustati2020`).
3. `PS_GB_SMC`: $\mathcal{B} = \{0.0, 0.05, 0.20, 0.50\}$, closed-form dimension-wise `CRPS`, $\eta_{\text{score}} = 2.0$, Markov stickiness $1 - \epsilon = 0.95$, $q_0 = [0.7, 0.1, 0.1, 0.1]$.
4. `Abl_log_score_BMA`: Identical to `PS_GB_SMC` except replacing `CRPS` with predictive negative log-score $-\log \hat{p}_t^{(k)}(y_t)$.
5. `B8_nis_iae_simple`: Heuristic NIS adaptive covariance inflation (`src/filters/asg_filter.py`).
6. `M2_asg_nis_dz`: Existing dual-gate `M2` reference filter (`src/filters/asg_filter.py`).

### Observation Regimes (5)
1. `clean`: $y_t \sim \mathcal{N}(s_t, \sigma(s_t)^2 I_2)$
2. `student_t_df3`: $y_t = s_t + \sigma(s_t) \cdot \epsilon_t$, $\epsilon_{t,d} \sim t_3$
3. `scale_3x`: $y_t \sim \mathcal{N}(s_t, (3\sigma(s_t))^2 I_2)$
4. `burst_5x`: $5\sigma(s_t)$ noise for steps $t \in [10, 20)$, nominal otherwise
5. `outlier_20pct`: with probability `0.20`, $8\sigma(s_t)$ impulse noise (stress-tests 1-step causal delay)

---

## 3. Metrics & Pre-Registered GO / NO-GO Gate

- **Metrics:** `return`, `RMSE` (posterior mean Euclidean error), `CRPS` (posterior state CRPS), `cov90` (90% credible interval coverage), `E_beta` (mean posterior $\mathbb{E}[\beta_t \mid y_{1:t}]$), `light_strip_visits`.
- **Statistical Tests:** Paired two-sided Wilcoxon / t-test with Holm-Bonferroni correction; 5% relative non-inferiority test on `clean` `return` vs `B0_standard_bayes`.

**GO Gate (ALL required to proceed to Kaggle T4 GPU `P3O` validation):**
1. **Clean Recovery:** On `clean`, `PS_GB_SMC` achieves `cov90 >= 0.85`, mean `E_beta < 0.10`, passes 5% clean non-inferiority vs `B0` (`p < 0.05`), and outperforms `B3_beta_div` on `return`.
2. **Misspecification Gain:** On at least `2` of `{student_t_df3, scale_3x, burst_5x}`, `PS_GB_SMC` significantly improves `RMSE` or `CRPS` or `return` over `B0_standard_bayes` (`p_holm < 0.05`), with `E_beta` higher than on `clean`.
3. **Log-Score Ablation:** `PS_GB_SMC` matches or outperforms `Abl_log_score_BMA` on misspecified regimes.

**NO-GO Trigger:** Failure on any of (1)–(3) halts the pivot immediately and retains `M2_asg_nis_dz` + `G0–G12`.
