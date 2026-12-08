# Pre-Registered Experiment Protocol (`v2`)

Status: **PRE-REGISTERED FOR G7–G10** (2026-12-08)

## 1. Primary Metrics, Practical Effect Sizes & Decision Thresholds
- **Primary Task Metric:** Episodic cumulative return (higher is better) & task success rate (final position distance $< 1.0$ on `LightDark2D`, $< 10.0$ on `Triangulation`).
- **Primary Bayesian Inference Metrics:** State belief RMSE, Multivariate Energy Score, Marginal CRPS, Empirical 90% Credible-Region Coverage & Mean Absolute Coverage Error (`cal_err` across `{50%, 80%, 90%, 95%}`).
- **Primary Active-Perception Metrics:** Light-strip visit rate (`|x - 5| < 0.8`), mean time to light strip, and false rejection rate of clean informative observations (`alpha_t < 0.8` inside light strip).
- **Pre-Registered Engineering Targets (not universal standards):**
  1. **Clean Preservation:** $\le 5\%$ clean return degradation and $\le 5\%$ clean RMSE increase relative to `B0_standard_bayes`.
  2. **Corruption Advantage:** Meaningful improvement (`>= 10%` return / `>= 15%` RMSE reduction) over `B0` under corruptions, AND strict comparison against strongest robust baselines (`B2_student_t`, `B3_beta_div`, `B4_iae_scale`, `B5_ess_tempering`, `B7_wolf_imq`).
  3. **Runtime Overhead:** $\le 15\%$ evaluation/step runtime overhead relative to `B0_standard_bayes`.

## 2. Environments & Ordered Scope
1. **Synthetic Nonlinear Heteroscedastic SSM** (Local CPU, exact ground-truth state + `Oracle_M2048` reference posterior).
2. **`LightDark2DEnv`** (`Sahel13/particle-pomdp`, Kaggle T4 GPU, heteroscedastic $\sigma(s) = \sqrt{5(x-5)^2 + 10^{-4}}$).
3. **`TriangulationEnv`** (`Sahel13/particle-pomdp`, Kaggle T4 GPU, nonlinear bearing-only $\arctan(y/x)$).
4. **Conditional G11 (`CartPoleEnv` & `MuJoCo Ant` in `pf_control`)**: Executed ONLY if G10 meets `GO` criteria for methodological or clear empirical contribution.

## 3. Seed & Pairing Protocol
- **G7 Screening:** `3` independent training seeds (`[0, 1, 2]`), `1024` paired evaluation trajectories per `(env, seed, corruption, filter)` using identical initial states and noise keys (`random.key(5000 + seed)`).
- **G8 Calibration:** `5` independent seeds × `15` episodes × `20` steps (`1,500` posterior steps per regime, $M=128$ particles).
- **G9 Active Perception:** `3` training seeds (`[0, 1, 2]`) separated cleanly into **Protocol A (Frozen Policy)** and **Protocol B (Retrained Policy, matched 500k steps)**.
- **G10 Final Evaluation & Held-Out Generalization:** `10` independent training seeds (`[0..9]`, or `5` seeds if T4 budget requires, explicitly documented) on locked method & hyperparameters, evaluated on **unseen held-out corruptions**:
  - `outlier_30pct` (unseen severity)
  - `student_t_df4` (unseen heavy-tail df)
  - `scale_mismatch_5x` (unseen variance mismatch)
  - `burst_corruption` (steps `8..15` corrupted at `5x` / `50%` outlier, steps `16..30` clean — tests recovery)
  - `regime_switch` (steps `1..15` clean, `16..30` `3x` scale mismatch)

## 4. Required Ablations (G10)
- `B0_standard_bayes`
- `M2_asg_nis` (Full proposed: NIS $z_t^2$ + fast gate + asymmetric slow tracker + unscaled $\ell_{\text{det}}$)
- `Abl_fast_only` (Fast NIS gate only, no slow tracker)
- `Abl_slow_only` (Slow NIS tracker only, no fast instantaneous gate)
- `Abl_no_norm` (Raw `r_mean` / unnormalized residual without Law-of-Total-Variance epistemic term)
- `Abl_symmetric_recov` (Symmetric EMA $\gamma_{\text{up}} = \gamma_{\text{down}} = 0.20$, no fast recovery)
- `Abl_full_ll_temper` (Tempering both $\ell_{\text{quad}}$ and $\ell_{\text{det}}$)

## 5. Aggregation & Statistical Testing
- Treat **training seeds** (not timesteps, particles, or episodes within a seed) as the independent unit of analysis for policy-level POMDP metrics, reporting mean, SD, individual seed values, 95% $t$-CI, and paired $t$-test / Wilcoxon signed-rank $p$-values.
