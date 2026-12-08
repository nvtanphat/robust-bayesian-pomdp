# Locked Independent Bayesian Filtering Benchmark Protocol (`512` Equal Particle Budget)

> **Status:** LOCKED prior to running benchmark (`archive/scratch/ps_gb_smc_filtering_benchmark.py`)  
> **Scope:** Pure Bayesian state-space filtering & uncertainty quantification (no policy/control loop confounder, no post-hoc tuning, no GPU, preserving old `NO-GO` pilot & `M2`/`G0–G12`).

---

## 1. Experimental Setup (Equal `512`-Particle Budget)

- **State-Space Model (Exogenous Trajectory — Eliminates Policy Feedback Confounder):**
  - Latent state $s_t \in \mathbb{R}^2$, deterministic-plus-noise control path sweeping both dark ($x \approx -1.5$) and light-strip ($x = 2.0$) regions over $T = 40$ steps, $s_t = s_{t-1} + u_{t-1} + \mathcal{N}(0, 0.05^2 I_2)$.
  - Heteroscedastic nominal observation model: $\mu(s) = s$, $\sigma(s) = 0.05 + 0.45 \cdot \min(|x - 2.0|, 2.0)$.
- **Paired Seeds:** `30` independent seeds (`0..29`), identical ground-truth trajectories and observations across all 7 filters.
- **Equal Total Particle Budget (`512` particles per method):**
  1. `B0_bayes_512`: Standard Bayes SMC (`M = 512`, $\beta = 0$)
  2. `B3_beta_512`: Fixed $\beta = 0.20$ `Beta-SMC` (`M = 512`)
  3. `M2_asg_512`: Locked `M2_asg_nis_dz` (`M = 512`, weight bug fixed: passes `prior_lw = log(w)`, stores normalized `weights`)
  4. `B8_nis_512`: `B8_nis_iae_simple` (`M = 512`, weight bug fixed)
  5. `FixedEns_512`: Static-weight ensemble over $\mathcal{B} = \{0.0, 0.05, 0.20, 0.50\}$ (`4 x 128 = 512` particles, fixed weights $q_t \equiv q_0 = [0.7, 0.1, 0.1, 0.1]$)
  6. `Abl_LogScore_DMA_512`: Dynamic CRPS replaced by predictive negative log-score (`4 x 128 = 512` particles, identical hyperparameters to `PS-GB-SMC`)
  7. `PS_GB_SMC_512`: Locked `PSGBSMCConfig(betas=(0.0, 0.05, 0.20, 0.50), prior_q0=(0.7, 0.1, 0.1, 0.1), eta_score=2.0, epsilon_switch=0.05, scoring_rule="crps")` (`4 x 128 = 512` particles)

---

## 2. Regimes (5) & Primary Bayesian Filtering Metrics

- **Regimes:** `clean`, `student_t_df3`, `scale_3x`, `burst_5x` (`10 <= t < 20`), `outlier_20pct` (`p=0.20`, `8x` impulse).
- **Primary Metrics (Bayesian Inference & UQ):**
  1. **Posterior Accuracy:** State posterior `RMSE` ($\| \hat{s}_t - s_t \|_2$)
  2. **Posterior Calibration & Sharpness:** Marginal 90% credible interval coverage (`cov90`) and state posterior `state_CRPS`
  3. **Predictive Scoring:** Causal 1-step-ahead predictive `pred_CRPS` and predictive negative `pred_log_score` against $y_t$
  4. **Regime Inference:** Mean posterior $\mathbb{E}[\beta_t \mid y_{1:t}]$ (`E_beta`) and Bayes branch weight $q_t(0)$
- **Raw Output:** All per-seed, per-regime, per-method metric values saved verbatim to `results/ps_gb_smc_filtering_benchmark.json`.

---

## 3. Strict Final `GO / NO-GO` Criteria

To earn a `GO` as a genuine Bayesian ML empirical contribution (even with its scoped DMA-synthesis novelty):
1. **Clean Parity (`clean`):** `PS_GB_SMC_512` must match `B0_bayes_512` within 5% relative margin on `RMSE`, `state_CRPS`, and `pred_CRPS` (`p < 0.05` non-inferiority) with `cov90 >= 0.85`.
2. **Value Over Fixed Ensemble (`FixedEns_512`):** `PS_GB_SMC_512` must outperform `FixedEns_512` on `RMSE` or `state_CRPS` or `pred_CRPS` in at least `2` of `4` misspecified regimes (`p_holm < 0.05`).
3. **Competitiveness vs `512`-Particle Baselines (`B0_bayes_512`, `B3_beta_512`, `M2_asg_512`):** `PS_GB_SMC_512` must outperform `B0_bayes_512` on misspecified regimes AND show clear advantage over `B3_beta_512` or `M2_asg_512` across the clean + misspecified trade-off (not strictly dominated).
