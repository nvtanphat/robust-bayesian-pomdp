# Literature Review — Clean-Slate Bayesian Machine Learning Research Discovery

## 1. Review Scope and Verification Protocol

Following strict evidence-verification standards, every paper recorded here and in [LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/LITERATURE_REVIEW.csv) and [REFERENCES.bib](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/REFERENCES.bib) was retrieved from primary arXiv PDFs (`sources/pdfs/`) and converted to plaintext (`sources/extracted/`) via PyMuPDF (`fitz`). Direct codebases were inspected via the GitHub REST API and raw source files. No secondary blog summary was used as sole proof of an equation, limitation, or license.

- **Verified Full Texts Inspected:** 23 primary papers (22 across 5 active 2024–2026 Bayesian ML subfields + 1 foundational robust SBI anchor from 2022–2023).
- **Subfields Surveyed:**
  1. **Amortized & Robust Generalized Bayesian Simulation-Based Inference (SBI):** P01–P12 (`sun2026amortized`, `bharti2026amortised`, `gao2023generalized`, `ward2022robust`, `huang2023learning`, `gloeckler2023adversarial`, `mishra2026robust`, `ocallaghan2025rvnp`, `ruhlmann2026fmcpe`, `kelly2026precond`, `battaglia2025amortized`, `mittal2025amortized`).
  2. **Decision-Theoretic Epistemic Uncertainty & Variational Excess Risk:** P13–P15 (`futami2025excess`, `franc2026epistemic`, `bickfordsmith2025rethinking`).
  3. **Bounded-Memory Bayesian Continual Learning:** P16–P17 (`bonnet2025mesu`, `cottart2026bimu`).
  4. **Tempered & Heavy-Tailed Robust Bayesian Optimization:** P18 (`li2026tempered`).
  5. **Parameter-Efficient Bayesian Deep Learning & Active Preference Modeling:** P19–P23 (`wang2024blob`, `shi2025tfb`, `lin2026bayesianlora`, `cong2024ivonlora`, `melo2024balpm`).

---

## 2. Thematic Synthesis Matrix

| Subfield | Core Bayesian Formulation | Dominant Bottleneck / Open Gap Verified in Primary Texts | Compute Fit for 60h Kaggle T4 |
|---|---|---|---|
| **1. Amortized & Robust GBI / SBI** | $p_\beta(\theta \mid x) \propto \pi(\theta)\exp(-\beta \ell(\theta; x))$ or weighted score matching / error-model denoising | Split into incompatible halves: (i) *amortized forward-pass* methods (`sun2026amortized`) use **unbounded** power likelihoods (`PIF = \infty`) & SNIS collapse off-manifold; (ii) *provably robust* methods (`bharti2026amortised`) either need test-time MCMC (`NSM-Bayes`, $n \ge 2$ `MinCovDet`, scalar collapse on sparse coordinates) or Gaussian conjugacy (`NSM-Bayes-conj`), or real calibration datasets (`mishra2026robust`, `ocallaghan2025rvnp`, `ruhlmann2026fmcpe`) | **Excellent:** Flow / MLP SBI models on `sbibm`, `g-and-k`, `SIR`, `Lorenz-96` train in minutes–hours on T4 16GB |
| **2. Epistemic Regret & Excess Risk VI** | Minimizing expected conditional regret / PAC-Bayes Bayesian Excess Risk (BER) | `futami2025excess` (AISTATS 2025) already proved `BER_log = I(\theta; Y|x)` and `BER_2 = \mathrm{Var}(f_\theta(x))` plus joint VI objective; `franc2026epistemic` already derived Bayes-optimal regret thresholds. Remaining shifts-under-BNN extensions risk high overlap / incrementality | **Good:** Vision/tabular BNNs fit easily on T4, but novelty margin is narrow |
| **3. Bounded-Memory Continual Learning** | KL projection onto sliding-window posterior $p(\omega \mid D_{t-N:t})$ (`MESU`, `BiMU`) | `bonnet2025mesu` uses diagonal Gaussian; `cottart2026bimu` (ICML 2026) already introduced uncertainty-gated relaxation & online querying for binary synapses; extending $N \to N_t$ mirrors exponential forgetting (`M2`) and K-FAC addition looks like technique stitching | **Good:** MNIST / OpenLORIS fit T4, high conceptual/novelty risk |
| **4. Tempered Robust Bayesian Optimization** | Fractional GP likelihood $p(D_t \mid f)^{\alpha_t}$ (`li2026tempered`) | Global scalar $\alpha_t$ uniformly dilutes information in clean regions; mixed Student-$t$ behavior acknowledged (`li2026tempered`), yet Student-$t$/Huber GP-BO (`martinez-cantin`) & heavy-tailed bandits are already heavily studied | **Good:** CPU/light GPU, narrower algorithmic impact |
| **5. Bayesian LoRA & Active LLM Preference** | Asymmetric/SVD/SGP-flow Gaussian posteriors over LoRA adapters; Epistemic active RLHF (`BAL-PM`) | `wang2024blob`, `shi2025tfb`, `cong2024ivonlora`, `lin2026bayesianlora` heavily crowd 2024–2026 (`TFB` drops `Llama-3.2-1B`, targets `7B–30B`); `melo2024balpm` requires `~1 A100 GPU-day` per experiment | **Poor / Disqualified:** 7B–30B LLMs and A100-day active loops violate 60h T4 budget |

---

## 3. Deep Verification of Nearest Prior Art in Robust & Amortized SBI

Reading full PDFs uncovered **five concrete failure mechanisms** across the state of the art:

1. **Power-Posterior Amortization Fails Severe Contamination & Off-Manifold Support (`sun2026amortized`, ICML 2026):**
   - Route B SNIS uses base simulator weights $w_\beta(\theta, x) \propto p(x|\theta)^{\beta-1} m(x)$. Proposition 4.2 guarantees finite variance **only** for $\beta \in [0.5, 1]$ under NRE weighting. Under severe misspecification or $\beta \to 0$, ESS collapses and SNIS cannot generate support outside simulator draws (acknowledged on p. 8).
   - Route A synthesizes pairs via annealed Langevin SDE on an auxiliary score network, still targeting the power posterior $\pi(\theta)p(x|\theta)^\beta$, whose Posterior Influence Function (`PIF`) remains **unbounded** wrt arbitrary contamination (`bharti2026amortised`, Theorem 1) and whose scalar $\beta$ penalizes clean and corrupted coordinates equally.
2. **Weighted Score-Matching SBI Fails Single-Observation (`n=1`), Non-Gaussian Multimodal Posteriors, & Sparse Coordinate Corruption (`bharti2026amortised`, 2026):**
   - `NSM-Bayes` uses a scalar Inverse Multiquadric (`IMQ`) weight $w_\zeta(x)$ computed via Minimum Covariance Determinant (`MinCovDet`) over $n$ test observations (`method.py`, Eq. 11). This is **mathematically undefined for `n=1`** (the standard amortized SBI regime).
   - `NSM-Bayes` is **only partially amortized**: test-time inference requires slice-sampler MCMC (`~163 s` CPU) plus `>= 2` MCMC runs in Algorithm 1 to bootstrap-calibrate $\beta$.
   - `NSM-Bayes-conj` restores fast single-pass inference **only** by imposing an exponential-family conjugate Gaussian likelihood (`Assumption A3`, Proposition 1), which **cannot represent multimodal or skewed posteriors** (e.g., `Two Moons`, `SLCP`).
   - Crucially, scalar $w(x)$ downweights the entire $d_x$-dimensional vector even when only $k \ll d_x$ coordinates are corrupted, collapsing clean-coordinate Fisher information toward the prior.
3. **Hyperparameter-Only Reverse-KL Flows Are Non-Amortized Over Data (`battaglia2025amortized`, 2025):**
   - Trains conditional flows via Reverse-KL over $(\eta, \phi)$ for a **fixed dataset $Y$**, explicitly noting that data-amortization was not performed due to absence of a data-generating process in SMI.
4. **Post-Hoc / Semi-Supervised Methods Require Either Test-Time MCMC or Real Unlabeled/Paired Data:**
   - `ward2022robust` (`RNPE`, NeurIPS 2022) requires `100,000` mixed-HMC MCMC samples + `20,000` warmup per test observation.
   - `gao2023generalized` (`ACE`, NeurIPS 2023) amortizes cost $c_\phi(\theta, x)$ but still requires MCMC (`~390 s`) at inference time (`sun2026amortized` Future Work explicitly notes distance-based GBI lacks sampler-free amortization).
   - `huang2023learning` (`NPE-RS`, NeurIPS 2023) regularizes summary statistics toward a specific $y_{\mathrm{obs}}$, losing cross-observation amortization.
   - `mishra2026robust` (ICLR 2026), `ocallaghan2025rvnp`, and `ruhlmann2026fmcpe` all require an extra real-world calibration dataset ($\{x^*_m\}$, $\mathcal{O}$, or $\mathcal{D}_{\mathrm{cal}}$) and cannot protect **zero-shot** simulator-only inference.
   - `gloeckler2023adversarial` (ICML 2023) regularizes local `Tr(I_x)` only against tiny local perturbations $\delta$, inducing systematic bias on clean posteriors even asymptotically (p. 4).

---

## 4. Verification Ledger Summary

Every source in `LITERATURE_REVIEW.csv` has `verification_level = Full text verified` (except `gao2023generalized`, verified via abstract + official `mackelab/neuralgbi` codebase + exact description/tables in `bharti2026amortised` and `sun2026amortized`), with zero guessed DOIs or unverified performance claims.
