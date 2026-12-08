# Novelty Comparison Matrix (`M2_asg_nis_dz` vs. Nearest Prior Art)

Last updated: 2026-12-08  
Baseline commit: `a2562dd` (post-G12 consolidation + 57-paper literature audit)

## 1. Component-by-Component Attribution

| Component in `M2_asg_nis_dz` | Exact Prior Art Precedent | Mathematical Equivalence / Overlap | Genuine Distinction / Incremental Contribution |
|---|---|---|---|
| **Predictive Mahalanobis Innovation** ($z_t^2$) | `DuranMartin2024` (`WoLF-MD`, Eq. 18); `Zheng2018_RAUKF` (Eq. 17) | `WoLF-MD` uses measurement noise $R_t$; `RAUKF` uses UKF innovation $P_{zz,k}$. | Computes total predictive variance $\hat{V}_t = \mathbb{E}[\sigma^2] + \operatorname{Var}(\mu) + \epsilon$ across SMC particles prior to assimilation. |
| **Clean Deadzone / Nominal Preservation** ($\hat{s}_t \le 1.8, z_t^2 \le 3.0$) | `Zheng2018_RAUKF` (Sec 3, Eqs. 17–18); `DuranMartin2024` (`WoLF-TMD`, Eq. 19) | **Direct prior art overlap:** conditional adaptation / hard nominal region already exist. | Combines soft bounded fast gate with hysteresis-like slow deadzone inside SMC active perception (preserving `5%` clean NI on `LD2D`). |
| **Asymmetric EMA Scale Tracker** ($\gamma_{\text{up}}=0.20, \gamma_{\text{down}}=0.50$) | `Mehra1970/1972`; `Sarkka2009` (`VB-AKF` forgetting); `Ozkan2013_MAPF` | Standard exponential forgetting / adaptive covariance tracking. | Asymmetric fast recovery (`5`-step return to deadzone) avoids lingering over-inflation after transient bursts. |
| **Unscaled Log-Determinant** ($\alpha_t \ell_{\text{quad}} + \ell_{\text{det}}$) | `Mehra1970` ($R_t = R/\alpha_t$); `Qiao2026_STVIARKF` | **Algebraically identical** to scalar observation covariance inflation $R_t(s) = R(s)/\alpha_t$ (Prop. 1b). | Explicitly preserves heteroscedastic precision preference $-\sum\log\sigma(s)$ unlike full likelihood tempering (Prop. 4). |
| **Joint NIS-Driven Robust PF** | `Wang2026_EMU_AMCPF` (Sec 4, Eq. 61) | Uses NIS/ESS scheduling + Huber threshold in cubature PF. | `M2` is evaluated inside closed-loop `P3O` active-perception POMDP policies (`LightDark2D`, `Triangulation`). |

## 2. Novelty & Contribution Classification Matrix

| Dimension | Classification | Evidence & Scope | Can Be Claimed in Publication? |
|---|---|---|---|
| **New Generalized-Bayes Divergence** | **NO-GO (Refuted)** | Prop. 1(b) proves `M2` is scalar covariance inflation $R_t(s) = R(s)/\alpha_t$. | **No** — must disclose equivalence explicitly. |
| **First Deadzone / NIS-Gated PF** | **NO-GO (Refuted)** | `Zheng2018_RAUKF` (Eqs. 17–18) and `Wang2026_EMU_AMCPF` (Eq. 61) precede `M2`. | **No** — cite as direct prior art. |
| **Global Bounded PIF ($\sup_y \text{PIF} < \infty$)** | **NO-GO (Refuted)** | Prop. 5(b): $\alpha_{\min}=0.05 > 0$ implies $20\times$ damping rather than vanishing tail slope; finite-support SMC KL is trivially bounded by particle support. | **No** — state 20× damping boundary honestly. |
| **Epistemic-Compensated Scale Estimator (`P6` / `M3`)** | **NO-GO (Refuted)** | Eq. equivalent to dimensionless scalar `Mohamed1999`/`Akhlaghi2017` Eq. (9) ($\hat{R}_k = S_k - H P_k^- H^T$). 20-seed CPU pilot: `M3` **failed** `5%` clean NI (`p=0.298`) and gave `<3%` gain on `scale_2.5x/5x` (`p>=0.069`). | **No** — preserve `M2`; report `P3` dilution + `M3` negative pilot as mechanistic insight. |
| **Decision-Aware Policy-Modulated Tempering (`M4`)** | **NO-GO (Refuted)** | Grounded in `LacosteJulien2011`/`Kusmierczyk2019`/`Ma2020_DPFRL`, but suffers non-identifiability between high-VoI clean obs and action-perturbing outliers. 30-seed CPU pilot: `M4` failed `5%` clean NI (`p=0.586`) with zero significant return/IG gain over `M2` (`p>=0.157`) or `M4_eig_only` (`p>=0.183`). | **No** — stop after 1 round; retain `M2_asg_nis_dz` as final method. |
| **ESS Blindness & Heteroscedastic Trade-off Diagnosis** | **Strong Empirical + Analytical Contribution** | Prop. 2 (ESS invariance), Prop. 3 (Epistemic Dilution), Prop. 4 (Het. log-odds), `G5/G6` (`25.4%` FRR), `G12` (`88`-test Holm). | **Yes** — core diagnostic & theoretical finding. |
| **Controlled Active-Perception Evaluation in `P3O`** | **Scoped Methodological / Empirical Contribution** | `M2` passes `5%` clean NI on `LD2D` (`p=0.00875`) and outperforms `B7_wolf_pred` (`p_holm=6.99e-3`) & `Abl_no_deadzone` (`p_holm=2.71e-3`); loses on `LD2D outlier_20pct` (`B0`), `student_t` (`B2`), `3x/4x` (`B4`/`B8`), and `Tri` (`B1`). | **Yes (Scoped)** — position as an empirical operating-point analysis, not universal superiority. |


---

## 3. Bayesian ML Pivot Evaluation (`PS-GB-SMC`)

| Component | Nearest Prior Art | Overlap / Equivalence? | Distinctive Bayesian Contribution |
|---|---|---|---|
| **Parallel $\beta$-SMC Bank ($\beta_1=0, \beta_k > 0$)** | `Boustati2020_BetaSMC` | Uses `Boustati2020` per-branch $\beta$-divergence update. | Replaces fixed $\beta > 0$ with a joint posterior $p(s_t, \beta_t \mid y_{1:t})$ including exact Bayes ($\beta_1 = 0$). |
| **Prequential Proper-Scoring Gibbs Update** | `Lee2025_LearningRate`, `LoaizaMaya2021_FBP`, `Gneiting2007_ProperScoring` | **No online SMC equivalent found.** (`Lee2025`: batch ELPPD; `Tanaka2024`: static batch GPC-SMC; `LoaizaMaya2021`: static FBP). | Strictly out-of-sample causal predictive Energy Score / CRPS avoids unnormalized $\beta$-loss collapse and unbounded log-score sensitivity, with zero heuristic deadzones. |
| **Status** | **`NO-GO` at 30-Seed CPU Pilot** | Beat `B0` on `RMSE`/`CRPS`/`cov90` (`p_holm <= 0.00466`) & `Abl_log_score_BMA` across all 5 regimes, but failed pre-registered clean `E[beta] < 0.10` (`0.137`) & 5% return NI (`p = 0.9906`). Retained `M2` + `G0–G12`. | — |
