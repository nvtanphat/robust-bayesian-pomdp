# Prior Art Audit — Nearest Competitors to Top-2 Candidates

*(Strictly scoped to Top-1 `MCW-AGB` and Runner-Up `LocHT-BO` / `DPR-VI` from [TOPIC_SELECTION_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/TOPIC_SELECTION_MATRIX.md).)*

---

## 1. Deep Audit of Nearest Prior Art to Top-1 (`MCW-AGB`)

| Method / Paper | Exact Objective / Target Posterior | Inference Mechanism | Test-Time Speed | Real Data Needed? | `n=1`? | Bounded PIF? | Multimodal Posterior? | Sparse-Coord Robust? |
|---|---|---|---|---|---|---|---|---|
| **NLE / SNLE** (`Papamakarios2019`) | $\pi(\theta)\hat{p}(x\mid\theta)$ | Test-time MCMC / Slice | Slow (`~36s+`) | No | Yes | **No** ($\sup \mathrm{PIF}=\infty$) | Yes | No |
| **NPE / SNPE** (`Greenberg2019`) | Forward KL $\mathbb{E}[\mathrm{KL}(p(\theta|x)\|q_\phi(\theta|x))]$ | Single forward pass | Instant (`<0.01s`) | No | Yes | **No** (erratic OOD collapse) | Yes | No |
| **Route A/B AGB** (`sun2026amortized`, ICML 2026) | $\pi(\theta)p(x\mid\theta)^\beta$ (power posterior) | $(x,\beta)$-NPE via Langevin SDE or SNIS | Instant (`<0.01s`) | No | Yes | **No** (power lik. $\mathrm{PIF}=\infty$; SNIS finite var only $\beta \in [0.5,1]$) | Yes | No (global $\beta$) |
| **NSM-Bayes** (`bharti2026amortised`, 2026) | $\pi(\theta)\exp(-\beta \ell_{\mathrm{SM}, w}(\theta; x_{1:n}))$ (scalar `MinCovDet` IMQ) | Test-time Slice MCMC + `>=2` MCMC runs for $\beta$ | Very slow (`~163s`) | No | **No** (`MinCovDet` requires $n \ge 2$) | **Yes** (Theorems 2–3) | Yes (via MCMC) | **No** (scalar $w(x)$ zeroes clean coords) |
| **NSM-Bayes-conj** (`bharti2026amortised`, 2026) | Same weighted score matching on exp-family surrogate | Closed-form Gaussian conjugate update | Fast (`~5.1s` w/ $\beta$ tuning) | No | **No** ($n \ge 2$) | **Yes** (`PIF_KL < \infty`) | **No** (unimodal Gaussian Prop. 1) | **No** (scalar $w(x)$) |
| **ACE / NeuralGBI** (`gao2023generalized`, NeurIPS 2023) | $\pi(\theta)\exp(-\beta c_\phi(\theta, x))$ (amortized MMD cost) | Test-time MCMC | Very slow (`~390s`) | No | Yes | Depends on cost $c_\phi$ (no PIF proof) | Yes (via MCMC) | Depends on metric |
| **RNPE** (`ward2022robust`, NeurIPS 2022) | Latent $\tilde{x}$ via spike-slab $p(y|x)q(x)$ + $q(\theta|\tilde{x})$ | Mixed-HMC MCMC (`100k` samples) | Very slow | No | Yes | Soft (Cauchy slab) | Yes | Yes (explicit $z_j$ spike-slab) |
| **NPE-RS** (`huang2023learning`, NeurIPS 2023) | NPE on summary $\eta_\psi(x)$ regularized by $\mathrm{MMD}(\eta(x_{\mathrm{sim}}), \eta(y_{\mathrm{obs}}))$ | Retrained per $y_{\mathrm{obs}}$ | Retrain per obs (`~41s`) | Needs target $y_{\mathrm{obs}}$ | Yes | **No** | Yes | Implicitly filters noisy dims for one $y_{\mathrm{obs}}$ |
| **FIM-NPE** (`gloeckler2023adversarial`, ICML 2023) | $\mathbb{E}[-\log q_\phi(\theta|x)] + \beta\,\mathrm{Tr}(I_x)$ | Single forward pass | Instant | No | Yes | Local $\delta$ only (biases clean fit) | Yes | No |
| **SC-ABI / RVNP / FMCPE** (`mishra2026robust`, `ocallaghan2025rvnp`, `ruhlmann2026fmcpe`) | Self-consistency / IWAE error model / OT flow matching | Single forward pass | Instant | **Yes** ($\{x^*_m\}$, $\mathcal{O}$, or $\mathcal{D}_{\mathrm{cal}}$) | Yes | Analytic Target 1 (`SC-ABI`) or learned | Yes | Requires real training corpus |
| **`MCW-AGB` (Proposed Top-1)** | $\pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$ (Plateau-IMQ + masked subset score) | $(x,\beta)$-NSF/MAF trained via Off-Manifold Reverse KL | **Instant** (`<0.01s`) | **No** (zero-shot) | **Yes** ($n \ge 1$) | **Yes** (`Theorem 3`) | **Yes** | **Yes** (marginalizes corrupted $x_j$) |

---

## 2. Structural Failure Proof Verification from Prior Art Codebases

1. **`bharti-ayush/nsm-bayes/nsm-bayes/method.py`:** Directly inspected function `w_imq_squared(x, mu_hat, Sigma_inv, c)` (`MinCovDet` on `(n, d_x)` input). When `n = 1`, `MinCovDet` cannot estimate a covariance matrix; when `n >= 2` and a single coordinate blows up (`|x_j| -> inf`), `norm_sq = sum((diff @ Sigma_inv) * diff)` diverges and `w2 -> 0` globally across the vector.
2. **`Komorebiww/amortized-generalized-bayes/RouteB_utils.py` & `RouteB_NLE.py`:** Verified SNIS weight $w_\beta(\theta, x) \propto \hat{p}(x|\theta)^{\beta-1}$. When $x_{\mathrm{obs}}$ lies far outside the simulated support (extreme contamination or severe misspecification), no simulator draw $x_i$ lies near $x_{\mathrm{obs}}$, leaving the $(x,\beta)$-MDN/flow uncalibrated at $x_{\mathrm{obs}}$ while its target power posterior still explodes linearly/quadratically wrt outliers (`Theorem 1` of `bharti2026amortised`).
3. **`danielward27/rnpe`:** Spike-and-slab coordinate model (`Eq. 5-8` of `ward2022robust`) proves the **value** of per-coordinate misspecification modeling (`Pr(z_j = 1 | y)`), yet `RNPE` relies on `100,000` mixed-HMC MCMC samples per observation (`Sec. 4`), making real-time / large-batch evaluation infeasible.

---

## 3. Audit of Runner-Up Candidates (Why Not Selected)

- **`DPR-VI` (`futami2025excess` + `franc2026epistemic`):** `futami2025excess` (`AISTATS 2025`) already closed the primary theoretical gap connecting variational posterior epistemic metrics (`I(\theta; Y|x)` and `Var(f_\theta(x))`) to excess risk via PAC-Bayes (`Theorems 1–2`) and proposed a regularized VI loss (`Eq. 21`). Adding shift-aware prior scaling on top risks incremental rejection.
- **`LocHT-BO` (`li2026tempered`):** While `li2026tempered` admits mixed Student-$t$ empirical results under global tempering $\alpha_t$, robust Student-$t$ / Huber GP-BO (`martinez-cantin` 2018) and truncation heavy-tailed GP bandits already exist, offering lower novelty upside and narrower AI engineering showcase value than `MCW-AGB`.
