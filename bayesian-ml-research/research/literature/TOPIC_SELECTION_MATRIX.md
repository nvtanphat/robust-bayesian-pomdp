# Topic Selection Matrix — 5 Bayesian ML Candidates

## 1. Evaluation Rubric and Weights

Per project approval standards, up to 5 concrete Bayesian Machine Learning candidates identified from the 23 verified primary sources in [LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/LITERATURE_REVIEW.csv) are scored on a 0–10 scale using fixed weights:

- **Bayesian ML Relevance (25%):** Prior, likelihood/generalized loss, posterior, predictive uncertainty, and necessity of Bayes.
- **Algorithmic Novelty Potential (25%):** Genuine departure in objective, estimator, or theory rather than heuristic tuning or combining two plug-ins.
- **Research Gap Evidence (15%):** Direct support in verified 2024–2026 primary texts and absence of fatal counter-evidence.
- **Academic & Engineering Significance (15%):** Coursework rigor + international publication potential + practical AI Engineer portfolio value.
- **Mathematical Tractability (10%):** Clean provable theorems (e.g., bounded influence function, Fisher consistency, KL optimality) without fragile assumptions.
- **Compute Feasibility on <= 60h Kaggle T4 (10%):** Ability to run multi-seed benchmarks, 6+ baselines, and ablations cleanly within 16 GB VRAM and 60 GPU-hours.

---

## 2. Candidate Definitions and Eliminations

### Candidate 1 (C1): Amortized Coordinate-Robust Generalized Bayesian SBI via Masked Score Matching and Off-Manifold Reverse-KL Flows (`CoW-AGB` / `MCW-AGB`)
- **Core Idea:** Unify **single-pass amortization** (`sun2026amortized`) with **provably bounded PIF** (`bharti2026amortised`) for `n >= 1` (including `n = 1` single-observation SBI) without real calibration datasets or test-time MCMC, while solving **sparse-coordinate contamination** where scalar weights collapse clean coordinates and naive coordinate weights suffer cross-coordinate leakage.
- **Bayesian Core:** Stage 1 trains an arbitrary-subset masked surrogate conditional score model $\hat{p}_\phi(x_j \mid x_M, M, \theta)$ on clean simulator draws $(\theta, x) \sim \pi(\theta)p(x|\theta)$ and computes prior-predictive `(med_j, MAD_j)` + Plateau-IMQ coordinate weights $w_j(x_j)$ and soft masks $\gamma_{-j}(x_{-j})$. This defines a **Masked Coordinate-Weighted Hyvärinen Generalized Posterior** $p_{W,\beta}(\theta \mid x) \propto \pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$. Stage 2 amortizes a $(x, \beta)$-conditional normalizing flow $q_\psi(\theta \mid x, \beta)$ via **Off-Manifold Reverse-KL** over augmented contexts $x \sim p_{\mathrm{aug}}(x)$.

### Candidate 2 (C2): Shift-Aware Epistemic Regret & Last-Layer Laplace / Subspace VI for Selective Prediction (`DPR-VI`)
- **Core Idea:** Couple `franc2026epistemic` optimal epistemic reject-option thresholds with `futami2025excess` PAC-Bayes Bayesian Excess Risk VI under covariate shift so deep BNNs do not miscalibrate regret on shifted OOD inputs.
- **Vulnerability / Overlap Audit:** `futami2025excess` (AISTATS 2025) *already* proves exact equivalence between BER and conditional mutual information / predictive variance and derives a PAC-Bayes joint VI objective (`Eq. 21`). Adding covariate shift or Franc's threshold risks narrow, incremental novelty.

### Candidate 3 (C3): Heavy-Tailed Localized Likelihoods vs Global Tempering in Robust Bayesian Optimization (`LocHT-BO`)
- **Core Idea:** Replace the global tempering parameter $\alpha_t$ in `li2026tempered` with localized Student-$t$ / coordinate-gated mixture observation likelihoods to prevent clean-region variance inflation while retaining sublinear cumulative regret bounds.
- **Vulnerability:** Heavy-tailed GP bandits and Student-$t$ BO (`martinez-cantin` et al.) are mature; establishing undeniable algorithmic novelty over classical Student-$t$ GPs + modern truncation bandits requires heavy theoretical bandit proofs with narrower AI engineering impact.

### Candidate 4 (C4): Structured Natural-Gradient / Adaptive-Window Bounded-Memory Variational Continual Learning (`KFAC-MESU`)
- **Core Idea:** Extend `bonnet2025mesu` (`MESU`) from uniform window diagonal Gaussians to adaptive forgetting windows $N_t$ or K-FAC Kronecker covariances.
- **DISQUALIFIED / ELIMINATED:** (i) Adaptive forgetting $N_t$ conceptually mirrors the abandoned exponential-discounting / `M2` lineage; (ii) pairing `MESU` with K-FAC is textbook "technique stitching" (`MESU` + K-FAC); (iii) `cottart2026bimu` (ICML 2026) already published metaplastic uncertainty-gated forgetting + online active querying.

### Candidate 5 (C5): Gauge-Invariant Bayesian LoRA Calibration on Small Edge Vision/Language Models (`1B–2B`)
- **Core Idea:** Adapt `shi2025tfb` / `lin2026bayesianlora` to `1B` models (`Llama-3.2-1B` dropped in `TFB`) or ViT classification under strong OOD shifts.
- **DISQUALIFIED / ELIMINATED:** `wang2024blob`, `shi2025tfb`, `cong2024ivonlora`, and `lin2026bayesianlora` severely crowd 2024–2026; `7B–30B` models exceed 16 GB T4 multi-seed 60h budgets; scaling down to `1B`/ViT looks like an engineering port rather than a Bayesian algorithmic innovation.

---

## 3. Weighted Quantitative Scoring Table

| Candidate | Bayes (25%) | Novelty (25%) | Gap Evid. (15%) | Signif. (15%) | Math (10%) | T4 Budget (10%) | **Weighted Total (/10)** | Decision |
|---|---|---|---|---|---|---|---|---|
| **C1: Amortized Coordinate-Robust GBI (`MCW-AGB`)** | **9.5** | **9.0** | **9.0** | **9.0** | **9.0** | **9.5** | **9.18** | **RANK #1 — SELECT (Top-1)** |
| **C3: Localized Heavy-Tailed BO (`LocHT-BO`)** | 8.5 | 6.5 | 6.5 | 6.5 | 7.5 | 9.0 | **7.35** | **RANK #2 (Backup Compare -> Not Selected)** |
| **C2: Shift-Aware Epistemic Regret VI (`DPR-VI`)** | 8.5 | 6.0 | 5.5 | 7.5 | 7.5 | 9.0 | **7.23** | **RANK #3 — ELIMINATED (Futami 2025 overlap)** |
| **C4: Structured Adaptive MESU (`KFAC-MESU`)** | 8.0 | 4.0 | 4.0 | 6.0 | 6.5 | 8.5 | **6.00** | **ELIMINATED (Technique stitching / M2 risk)** |
| **C5: Small-Scale Bayesian LoRA (`1B-TFB`)** | 7.0 | 4.5 | 4.5 | 7.0 | 6.5 | 5.5 | **5.70** | **ELIMINATED (Hyper-crowded & T4 limit)** |
