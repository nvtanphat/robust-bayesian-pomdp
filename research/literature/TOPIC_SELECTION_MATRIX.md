# Bayesian Machine Learning Research Pivot — Topic Selection Matrix

> **Purpose:** Identify and select one genuine **algorithmic Bayesian Machine Learning** contribution with strong theoretical grounding, clear research gap, and international publication potential, while preserving `M2_asg_nis_dz` and `G0–G12` (plus negative `M3/M4` pilots) intact as the fallback coursework package.

---

## 1. Mandatory Bayesian Evaluation Criteria & Weights

Every candidate topic must place **Bayesian inference** (prior, likelihood/loss, posterior, predictive distribution, uncertainty quantification) at the algorithmic core, rather than using Bayes as an auxiliary heuristic.

| Criterion | Weight | Scoring Rubric (1–5) |
|---|---|---|
| **Bayesian Relevance** | **25%** | 5 = Core contribution is a new posterior/predictive/prior Bayesian inference algorithm; 1 = Heuristic gate or RL trick |
| **Algorithmic Novelty** | **25%** | 5 = Clearly distinct from 2024–2026 prior art on formulation & mechanism; 1 = Equivalent to existing method |
| **Scientific Significance** | **15%** | 5 = Solves a fundamental, general failure mode in Bayesian ML; 1 = Narrow patch |
| **Research Gap Evidence** | **15%** | 5 = Verified from full-text primary papers & equations (`2020–2026`); 1 = Keyword concatenation |
| **Mathematical Tractability** | **10%** | 5 = Provable properties (propriety, consistency, boundedness, exact recovery); 1 = Purely empirical |
| **Computational Feasibility** | **10%** | 5 = CPU pilot + `<= 5h` Kaggle T4 GPU (`P3O` infra); 1 = Needs cluster-scale compute |

---

## 2. Candidate Evaluation Matrix (5 Candidates)

| # | Candidate Topic | Bayes (25%) | Novelty (25%) | Signif. (15%) | Gap (15%) | Math (10%) | Compute (10%) | **Weighted Score** | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **Prequential Scoring-Rule Generalized Bayesian SMC (`PS-GB-SMC`)** | **5.0** | **4.5** | **4.5** | **4.2** | **4.5** | **4.0** | **4.53 / 5.00** | **SELECTED (Top 1)** |
| **2** | **Stein / Flow-Transport Proposal SMC for Low-Noise Degeneracy** | 4.5 | 3.8 | 4.0 | 3.5 | 4.0 | 3.5 | 3.95 / 5.00 | Runner-up (overlap risk with `MegaParticles` / `Daum-Huang`) |
| **3** | **Robust Sibson-$\alpha$ / Gibbs-EIG Sequential Bayesian Experimental Design** | 5.0 | 2.5 | 4.2 | 2.2 | 4.5 | 2.5 | 3.54 / 5.00 | **Excluded** (`Abdulsamad2026` `arXiv:2603.14094` & `Barlas2025` `arXiv:2511.07671` already cover this) |
| **4** | **IMM / Switching-Regime Rao-Blackwellized SMC** | 4.0 | 2.0 | 3.0 | 2.0 | 4.0 | 4.5 | 3.10 / 5.00 | **Rejected** (overlaps `IMM-PF`, `Ozkan2013_MAPF`) |
| **5** | **Conformalized / Calibrated Sequential Filtering** | 3.0 | 2.5 | 3.0 | 2.5 | 3.0 | 4.5 | 2.95 / 5.00 | **Rejected** (previously `NO-GO` in `BMA_DiscBayes`; non-Bayesian conformal wrapper) |

---

## 3. Deep Dive on Top 2 Candidates

### Candidate 1 (SELECTED): Prequential Scoring-Rule Generalized Bayesian SMC (`PS-GB-SMC`)

1. **Core Bayesian Problem:**
   In `Boustati2020` (`Beta-SMC`), fixed $\beta > 0$ replaces the log-likelihood with a $\beta$-divergence generalized Bayes update:
   $$
   \ell_\beta(y_t; s) = \frac{1}{\beta} p(y_t \mid s)^\beta - \frac{1}{1+\beta}\int p(y \mid s)^{1+\beta}\,\mathrm{d}y.
   $$
   In heteroscedastic active-sensing state-space models (`LightDark2D`, `G12`), the normalizing integral $\int \mathcal{N}(y; \mu(s), \Sigma(s))^{1+\beta}\,\mathrm{d}y \propto |\Sigma(s)|^{-\beta/2}$ enters with a **negative sign**, systematically penalizing informative low-variance states even on clean data (`G12` clean return: `-13.79` vs `-11.57` for standard Bayes). Conversely, standard Bayes ($\beta = 0$) collapses under outliers or heavy-tailed misspecification.

2. **Why Prior Learning-Rate / Divergence Selection Methods Do Not Solve This:**
   - **Cannot use $\ell_\beta$ directly for $\beta$ selection:** `Lee2025` (`arXiv:2506.12532`, Sec. 2, Eqs. 3–4) proves that unnormalized Bregman/power losses cannot be evaluated in-sample on the same data to infer $(\eta, \beta)$ without collapsing toward trivial $\beta$ extremes; `Lee2025` therefore uses held-out ELPPD (cross-validation) in a **batch/static** setting.
   - **Batch SMC for static learning rate:** `Tanaka2024` (`arXiv:2404.16528`) uses SMC to infer a single static learning rate $\eta$ for bootstrap Generalized Posterior Calibration on a fixed batch dataset $D$.
   - **Static Focused Bayesian Prediction:** `LoaizaMaya2021` (`arXiv:1912.12571`, *J. Appl. Econometrics* 2021) updates a prior over a static model class via a sample proper scoring rule criterion, without sequential state-space filtering, dynamic regime switching, or $\beta$-divergence particle posteriors.
   - **Log-score fragility:** Using standard sequential predictive log-likelihood $p(y_t \mid y_{1:t-1}, \beta_k)$ in a switching/BMA filter still suffers unbounded single-outlier sensitivity if any component is sharp, whereas bounded strictly proper scoring rules (Energy Score / CRPS, `Gneiting2007`) keep single-step score differences bounded while preserving Fisher consistency on clean data.

3. **Proposed Bayesian Mechanism (`PS-GB-SMC`):**
   - Maintain a joint Bayesian posterior $p(s_t, \beta_t \mid y_{1:t}, a_{1:t-1})$ over continuous latent state $s_t$ and discrete divergence order $\beta_t \in \{\beta_1 = 0, \beta_2, \dots, \beta_K\}$ with Markov regime prior $\Pi_{j k} = P(\beta_t = \beta_k \mid \beta_{t-1} = \beta_j)$.
   - For each $\beta_k$, particles $\{s_t^{(i,k)}, w_{t-1}^{(i,k)}\}_{i=1}^M$ propagate through $p(s_t \mid s_{t-1}, a_{t-1})$ to form the **causal 1-step-ahead predictive mixture** $\hat{p}_t^{(k)}(y_t \mid y_{1:t-1}, a_{1:t-1})$.
   - Update the regime posterior $q_t(k) = P(\beta_t = \beta_k \mid y_{1:t})$ via a **prequential Gibbs update using a bounded strictly proper scoring rule** $S(\hat{p}_t^{(k)}, y_t)$ (multivariate Energy Score or dimension-wise CRPS):
     $$
     q_t(k) \propto \big(\Pi^\top q_{t-1}\big)_k \exp\!\big(-\eta_{\text{score}}\, S(\hat{p}_t^{(k)}, y_t)\big).
     $$
   - Update particle weights within each $\beta_k$ via $\beta_k$-divergence generalized Bayes (exact Bayes at $\beta_1 = 0$), and form the **Bayesian Model Averaged (BMA)** state posterior & predictive distribution:
     $$
     \hat{p}(s_t \mid y_{1:t}) = \sum_{k=1}^K q_t(k) \sum_{i=1}^M w_t^{(i,k)} \delta_{s_t^{(i,k)}}(s_t).
     $$

4. **Verified Mathematical & Practical Advantages:**
   - **Zero heuristic thresholds / zero NIS deadzones:** Adaptation is driven solely by Bayesian prior $\Pi$ and strictly proper predictive scoring $S(\hat{p}_t^{(k)}, y_t)$.
   - **Clean-data Fisher consistency:** Because $\beta_1 = 0$ corresponds to the true generative predictive distribution under well-specified data and Energy Score / CRPS is strictly proper (`Gneiting2007`), $\mathbb{E}_{p_0}[S(\hat{p}_t^{(0)}, Y_t)] < \mathbb{E}_{p_0}[S(\hat{p}_t^{(k)}, Y_t)]$ for $k > 1$, driving $q_t(0) \to 1$ and recovering exact Bayes.
   - **Bounded outlier sensitivity:** $\sup_{y_t} |S(\hat{p}_t^{(k)}, y_t) - S(\hat{p}_t^{(j)}, y_t)| < \infty$ (proved in `PS_GB_SMC_DERIVATION.md`).
   - **Full posterior uncertainty:** Outputs calibrated state credible intervals (`cov90`), posterior divergence expectation $\mathbb{E}[\beta_t \mid y_{1:t}]$, and posterior regime entropy $H(q_t)$.

### Candidate 2 (Runner-Up): Stein / Flow-Transport Proposal SMC (`MegaParticles` / `Daum-Huang` family)

- **Idea:** Use particle-flow / Stein variational transport between prior and likelihood to avoid particle collapse when observation noise $\sigma(s) \to 0$ in `LightDark2D` or `Triangulation`.
- **Why Ranked #2:**
  1. Significant overlap with `MegaParticles` (`arXiv:2404.16370`, already in `LITERATURE_REVIEW.csv`) and classical Daum–Huang particle flow filters.
  2. Addresses *sample degeneracy* rather than *observation model misspecification* (heavy tails / outliers / scale mismatch), which is the central scientific problem of `robust-bayesian-pomdp`.
  3. Higher computational overhead per step on Jacobian/kernel transport inside `P3O` rollouts.

---

## 4. Decision

**Selected Pivot Topic:** **`PS-GB-SMC` (Prequential Scoring-Rule Generalized Bayesian Sequential Monte Carlo)**.

All subsequent work follows the strict validation pipeline:
1. Full mathematical derivation & proofs (`research/methodology/PS_GB_SMC_DERIVATION.md`)
2. Pre-registered CPU pilot protocol (`research/protocols/PS_GB_SMC_CPU_PROTOCOL.md`)
3. Standalone implementation (`src/filters/ps_gb_smc.py`) + unit tests + 30-seed CPU pilot
4. Strict GO/NO-GO evaluation before any Kaggle T4 GPU run (`<= 5h` budget).
