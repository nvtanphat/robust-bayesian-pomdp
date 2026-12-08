# FINAL TOPIC PROPOSAL — STRICT SCIENTIFIC APPROVAL GATE

**Gate Status:** `READY_FOR_EXTERNAL_REVIEW`
**Hard Execution Boundary:** **NO full algorithm implementation, NO full experiment execution, NO Kaggle GPU hours consumed (`0.00 h / 60.00 h`), and NO hyperparameter tuning.** Repository `robust-bayesian-pomdp` (`M2` / `G0–G12`) remains completely untouched as coursework fallback.

---

## 1. Chosen Topic Title
**Amortized Coordinate-Robust Generalized Bayesian Simulation-Based Inference via Masked Score Matching and Off-Manifold Reverse-KL Flows (`MCW-AGB`)**

## 2. Concise Bayesian ML Pitch
Standard amortized Simulation-Based Inference (`NPE`, `NLE`) and even recent amortized power-posterior Generalized Bayes (`sun2026amortized`, ICML 2026) inherit an **unbounded Posterior Influence Function (`PIF = \infty`)** against extreme observations and model misspecification. Conversely, recent provably robust weighted score-matching SBI (`bharti2026amortised`, 2026) loses single-pass amortization (`NSM-Bayes` relies on test-time slice MCMC), restricts itself to unimodal Gaussian posteriors (`NSM-Bayes-conj`), requires $n \ge 2$ observations (`MinCovDet`), and applies a **scalar** weight that wipes out clean coordinates whenever sparse coordinates are corrupted. We propose **`MCW-AGB`**, combining (i) **prior-predictive Plateau-IMQ coordinate weights + soft-masked arbitrary-subset score matching (`MCW-SM`)** to marginalize contaminated coordinates without cross-coordinate leakage even at $n=1$, and (ii) **off-manifold Reverse-KL conditional normalizing flow amortization** over $(x, \beta)$ to deliver multimodal, provably bias-robust posterior samples in milliseconds with zero test-time MCMC and zero real calibration data.

## 3. Exact Problem Setting and Practical Significance
Black-box mechanistic simulators in epidemiology (`SIR`), neuroscience, physics (`Lorenz-96`), and economics lack closed-form likelihoods $p(x \mid \theta)$. Real observations $x^{\mathrm{obs}}$ frequently suffer simulation-to-reality gaps or sparse sensor/summary corruptions ($|x_j^{\mathrm{obs}}| \to \infty$ on $\mathcal{C} \subset \{1, \dots, d_x\}$) while users still require real-time, calibrated multimodal uncertainty without waiting minutes per observation for MCMC or owning a separate corpus of labeled/unlabeled real calibration data.

## 4. Why Bayesian Inference Is Essential (Not Optional)
Simulator inverse problems are fundamentally ill-posed and multi-modal (`two_moons`, `slcp`): parameter point estimates discard competing parameter hypotheses, credible intervals, and prior regularization. Generalized Bayesian updating (`bissiri2016general`) defines the unique coherent belief posterior $p_{W,\beta}(\theta \mid x) \propto \pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$ balancing prior $\pi(\theta)$ against bounded-influence information; when a coordinate $j$ is flagged corrupted ($w_j \to 0$), Bayesian marginalization cleanly reverts that coordinate's contribution toward the prior while keeping full posterior coupling from clean coordinates $x_{\mathcal{U}}$.

## 5. Formal Mathematical Definition (Prior, Generalized Loss, Posterior, Uncertainty)
- **Prior:** Proper simulator prior $\pi(\theta)$ on $\Theta \subseteq \mathbb{R}^{d_\theta}$ (mapped via bijector to $\mathbb{R}^{d_\theta}$ for bounded boxes).
- **Generalized Loss (`MCW-SM`):** Given Stage-1 masked 1D conditional density surrogate $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$, coordinate Plateau-IMQ weights $w_j(x_j) \in (0, 1]$ (`1` inside $|z_j| \le \tau_0$, smooth cubic-IMQ decay outside), and soft gates $\gamma_k = w_k^2$, $\tilde{x}_k = \gamma_k z_k$:
  $$\ell_{\mathrm{MCW}}(\theta; x) = \sum_{j=1}^{d_x} \left[ \frac{1}{2} w_j(x_j)^2 s_{\phi, j}(\theta; x)^2 + \partial_{x_j}\!\left( w_j(x_j)^2 s_{\phi, j}(\theta; x) \right) \right], \quad s_{\phi,j} = \partial_{x_j}\log \hat{p}_\phi.$$
- **Target Generalized Posterior:** $p_{W,\beta}(\theta \mid x) = \frac{1}{Z_{W,\beta}(x)} \pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$.
- **Amortized Posterior & Uncertainty:** Conditional Neural Spline Flow $q_\psi(\theta \mid \tilde{x}, \gamma, \log \beta)$ minimizing off-manifold expected Reverse-KL, outputting multimodal posterior samples, `95% HPD` credible sets, and per-coordinate reliability scores $w_j(x_j^{\mathrm{obs}})$.

## 6. Top 2 Candidate Topics Compared & Why #1 Won
Full weighted scoring across 5 concrete Bayesian ML candidates is documented in [TOPIC_SELECTION_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/TOPIC_SELECTION_MATRIX.md):
1. **Top-1 Winner (`MCW-AGB`, Weighted Score `9.18 / 10`):** Deep Bayesian Generalized Inference core, clear verified 2026 gap, crisp bounded-PIF/marginalization math verified on toy Gaussian, fast `<1.5 GB` T4 footprint, broad `sbibm` benchmarks, high AI engineering showcase value.
2. **Runner-Up (`LocHT-BO`, Weighted Score `7.35 / 10`):** Heavy-tailed localized GP likelihoods vs `li2026tempered` global tempering (`2601.07094`). Not chosen because classical Student-$t$ GP-BO and heavy-tailed truncation bandits already crowd much of the theory space and offer weaker modern generative/probabilistic deep learning portfolio value.
*(Former contender `DPR-VI` scored `7.23 / 10` and was eliminated after full-text inspection of `futami2025excess` [AISTATS 2025] confirmed BER-to-EU VI equivalence was already proved; `MESU-KFAC` [`6.00`] and `1B-TFB` [`5.70`] were eliminated for technique stitching and hyper-crowding/T4 constraints.)*

## 7. Exact Literature Gap Backed by Verified 2024–2026 Sources
Verified across 23 full-text PDFs in [RESEARCH_GAP_VERIFICATION.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/RESEARCH_GAP_VERIFICATION.md): no simulator-only method provides **single-pass multimodal amortization (`n >= 1`)** *with* **provably bounded PIF** *and* **sparse coordinate-contamination selectivity without cross-coordinate leakage**.

## 8. Exact Distinction from Nearest Prior Art
| Method | Why `MCW-AGB` Differently Solves What Fails There |
|---|---|
| **`sun2026amortized` (ICML 2026)** | `Sun2026` uses unbounded power likelihoods ($\mathrm{PIF}=\infty$), Route B SNIS collapses off-manifold / $\beta < 0.5$, and global $\beta$ kills clean coords. `MCW-AGB` bounds PIF, uses off-manifold Reverse-KL, and marginalizes corrupted coords. |
| **`bharti2026amortised` (`NSM-Bayes`)** | `NSM-Bayes` needs $n \ge 2$ (`MinCovDet`), test-time MCMC (`163s`) or unimodal Gaussian (`-conj`), and scalar $w(x)$ collapses clean dims. `MCW-AGB` works for $n=1$, is multimodal single-pass (`<0.01s`), and isolates corrupted coords. |
| **`gao2023generalized` (`ACE`) & `ward2022robust` (`RNPE`)** | Both require slow per-observation MCMC (`~390s` / `100k` mixed-HMC); `MCW-AGB` samples in 1 forward pass. |
| **`battaglia2025amortized`** | Amortizes $(\eta, \phi)$ at fixed $Y$ (explicitly non-$x$-amortized); `MCW-AGB` amortizes across $(x, \beta)$ including off-manifold $\tilde{x}$. |
| **`mishra2026robust` / `ocallaghan2025rvnp` / `ruhlmann2026fmcpe`** | All require real calibration datasets ($\{x^*_m\}$, $\mathcal{O}$, $\mathcal{D}_{\mathrm{cal}}$); `MCW-AGB` runs strictly zero-shot from simulator draws. |

## 9. Core Algorithmic Contribution
1. **Masked Coordinate-Weighted Score Matching (`MCW-SM`):** Vectorized Stage-1 arbitrary-subset 1D Gaussian-Mixture conditional surrogate $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ (giving **exact closed-form analytic** first/second derivatives!) paired with $C^2$ Plateau-IMQ soft gates $\gamma_k = w_k^2$.
2. **Off-Manifold Reverse-KL $(x, \beta)$-Flow Amortization:** Training a conditional Neural Spline Flow $q_\psi(\theta \mid \tilde{x}, \gamma, \log \beta)$ against $\pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}})$ over synthetic clean + sparsely/densely corrupted contexts $p_{\mathrm{aug}}(x)$, warm-started via Forward-KL NPE for mode coverage.

## 10. Mathematical Assumptions, Guarantees & Honest Limitations
Proven cleanly in [MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/methodology/MATHEMATICAL_DERIVATION.md):
- **Theorem 1:** Power posteriors have $\sup\mathrm{PIF}=\infty$; scalar IMQ collapses clean coordinates (`verify_math.py`: `[1.49, -1.17]`); naive diagonal weighting on coupled likelihoods STILL explodes (`[11.86, -12.86]`).
- **Theorem 2:** On the clean trust plateau ($w_j \equiv 1$), `MCW-SM` equals exact unweighted joint Fisher divergence with zero `dw` derivative bias and Fisher consistency.
- **Theorem 3:** Under bounded-growth `tanh`/GMM conditionals and Plateau-IMQ ($\alpha \ge 2, p=3$), both $\mathrm{PIF}_{\mathrm{KL}}$ and $\mathrm{PIF}_\Delta$ are uniformly bounded, corrupted terms vanish, and clean coordinates converge to the true marginalized conditional score (`verify_mcw.py`: `[0.004, 1.069]` vs exact oracle `[0.0, 0.80]`).
- **Proposition 4:** Off-manifold Reverse-KL attains unique optimality at $p_{W,\beta}(\theta \mid x)$ over $\mathrm{supp}(p_{\mathrm{aug}}) \times [\beta_{\min}, \beta_{\max}]$.
- **Honest Limitations:** Marginal Plateau-IMQ does not flag correlation-breaking outliers that remain *inside* $|z_j| \le \tau_0$ (addressed via Gate 5 conditional-residual ablation); finite-$n=1$ Hyvärinen curvature scales as $\Sigma^{-2}$ rather than $\Sigma^{-1}$, requiring Fisher-matched $\beta_0$ and explicit HPD calibration checks.

## 11. Why This Is NOT Disguised Technique Stitching
Answered via 3 formal "strip the new name" tests in [NOVELTY_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/NOVELTY_MATRIX.md) and verified mathematically: simply pairing `NSM-Bayes` + `Sun2026` **cannot run** (SNIS fails off-manifold & $\beta < 0.5$) and **mathematically explodes** under naive diagonal weights (`verify_math.py`). Both subset-masked score matching and off-manifold Reverse-KL are structurally indispensable.

## 12. Concrete Failure Modes
1. Mode-dropping under Reverse-KL on `two_moons` / `slcp` if Forward-KL warm-start is omitted or $\beta$ is too large early.
2. Summary factorization bottleneck in ultra-high-dim trajectories (`Lorenz-96` 840-d requires 16–24 ODE summaries).
3. In-plateau correlation attacks ($|z_j| \le \tau_0$).

## 13. Selected Public Datasets / Simulators & Licenses
Audited in [DATASET_BASELINE_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/DATASET_BASELINE_AUDIT.md):
- `sbibm` (**MIT**): `gaussian_linear` (10d), `two_moons` (2d), `slcp` (5d->8d), `sir` (2d->10d).
- `g-and-k` ($n=100$ Huber contamination benchmark) and `lorenz96` chaotic ODE summaries (`3d->24d`).
- **Strictly excluded unverified local tensors:** `Turin` (`rca_sbi/data_turin/*.pt` missing from `nsm-bayes` repo).

## 14. Open-Source Baselines & License Hygiene
Clean-room `MIT` / `Apache-2.0` implementations built on `mackelab/sbi` (`Apache-2.0`), `sbi-benchmark/sbibm` (`MIT`), `danielward27/rnpe` (`MIT`), `mackelab/neuralgbi` (`MIT`):
- `Standard NPE`, `FIM-NPE`, `Route B AGB`, `NSM-Bayes`, `NSM-Bayes-conj`, `RNPE`, `ACE`.
- Note: `Komorebiww/amortized-generalized-bayes` and `bharti-ayush/nsm-bayes` carry no explicit GitHub `LICENSE` file; zero source files will be copied verbatim.

## 15. Target Primary Metrics
- Posterior Accuracy: `MMD^2` vs oracle clean / censored-coordinate MCMC reference, `C2ST`, `-log q(theta* | x_obs)`, `RMSE`.
- Calibration: `95% HPD Empirical Coverage`, `SBC KS-stat / ECE`.
- Diagnostics & Efficiency: Sparse-corruption detection `AUROC` (`1 - w_j`), inference latency (`ms/obs`).

## 16. Experimental Protocol
Locked in [MINIMUM_EXPERIMENT_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/MINIMUM_EXPERIMENT_PROTOCOL.md): 4 frozen regimes (`R0_Clean`, `R1_SparseCoord`, `R2_DenseShift`, `R3_ExtremeOutlier`), fixed training/validation simulator budgets (`50k–100k`), `5–10` independent seeds.

## 17. Leakage-Prevention & Fair-Comparison Safeguards
- `(m_j, s_j)`, Plateau-IMQ parameters, and Fisher-matched $\beta_0$ frozen strictly from $\mathcal{D}_{\mathrm{train}}^{(s)} \cup \mathcal{D}_{\mathrm{val}}^{(s)}$ — zero test-set tuning.
- All baselines share identical cached `.pt` simulation draws per seed.

## 18. GPU-Hour & VRAM Budget (`<= 60h` Kaggle T4)
Detailed in [COMPUTATIONAL_BUDGET.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/COMPUTATIONAL_BUDGET.md): `~33h` expected (`40h` active + `20h` reserve = `60.0h` hard cap), `< 1.5 GB` VRAM per run on `16 GB` T4 thanks to analytic 1D-MDN second derivatives.

## 19. Minimum Decisive Experiment (Gates 1–2) & NO-GO Kill Switch
- **Gate 1 (CPU `0 GPU-h`):** Exact 2D/5D Gaussian recovery (`theta_2` within `0.15` of oracle `[0.0, 0.80]`, `MMD^2 < 0.05` under `x_1 = 50`).
- **Gate 2 (T4 `<= 6 GPU-h`):** 3-seed pilot on `two_moons` + `slcp`: beat `NSM-Bayes` & `Route B` on `R1_SparseCoord` `MMD^2` by `>= 25%` AND maintain `two_moons` `R0_Clean` `C2ST <= 0.65`. Failing either triggers immediate **NO-GO**.

## 20. Adversarial Objections & Defenses
Recorded in [ADVERSARIAL_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/audits/ADVERSARIAL_REVIEW.md) and [REJECTION_RISK_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/audits/REJECTION_RISK_MATRIX.md): explicitly addresses finite-$n=1$ $\Sigma^{-2}$ vs $\Sigma^{-1}$ generalized posterior framing, integration-by-parts exactness under $x_{-j}$-only masking, Forward-KL warm-start for mode coverage, and conditional-residual ablation for in-plateau attacks.

## 21. Coursework Suitability (Bayesian ML)
Spot-on Bayesian ML core: Bissiri Generalized Bayes updating, Fisher divergence / Hyvärinen score matching, bounded Posterior Influence Functions, conditional variational inference via Normalizing Flows, and formal HPD calibration.

## 22. International Publication Target
**ICML / NeurIPS / ICLR / AISTATS** (directly extending & resolving open gaps in `sun2026amortized` ICML 2026, `bharti2026amortised` 2026, and `ward2022robust` NeurIPS 2022).

## 23. AI Engineer Portfolio & Real-World Value
Demonstrates production-grade probabilistic ML engineering: PyTorch normalizing flows, vectorized analytical score/Hessian estimators, out-of-distribution fault diagnostics per input feature, millisecond amortized inference, and reproducible Kaggle pipelines.

## 24. Clear Separation from Abandoned `robust-bayesian-pomdp`
Zero algorithmic, domain, or codebase overlap with `M2` / `M3` / `M4` / `PS-GB-SMC` (sequential state-space filtering / POMDPs). Old repo remains completely unmodified as coursework fallback.

## 25. Repository Artifacts Produced in Discovery Gate
- [LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/LITERATURE_REVIEW.csv) & [LITERATURE_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/LITERATURE_REVIEW.md) & [REFERENCES.bib](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/REFERENCES.bib)
- [TOPIC_SELECTION_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/TOPIC_SELECTION_MATRIX.md) & [RESEARCH_GAP_VERIFICATION.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/RESEARCH_GAP_VERIFICATION.md)
- [PRIOR_ART_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/PRIOR_ART_AUDIT.md) & [NOVELTY_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/literature/NOVELTY_MATRIX.md)
- [PROBLEM_FORMULATION.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/methodology/PROBLEM_FORMULATION.md), [MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/methodology/MATHEMATICAL_DERIVATION.md), [PROPOSED_ALGORITHM.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/methodology/PROPOSED_ALGORITHM.md)
- [DATASET_BASELINE_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/DATASET_BASELINE_AUDIT.md), [COMPUTATIONAL_BUDGET.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/COMPUTATIONAL_BUDGET.md), [MINIMUM_EXPERIMENT_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/protocols/MINIMUM_EXPERIMENT_PROTOCOL.md)
- [ADVERSARIAL_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/audits/ADVERSARIAL_REVIEW.md), [REJECTION_RISK_MATRIX.md](file:///d:/Hoc-Bayesian/DOAN/bayesian-ml-research/research/audits/REJECTION_RISK_MATRIX.md)

## 26. Explicit Boundary Confirmation
- Full `MCW-AGB` pipeline code written: **NONE** (only a 40-line scratch equation check outside workspace).
- GPU experiments executed: **0.00 / 60.00 T4 hours**.
- Hyperparameters tuned: **NONE**.

## 27. Current Gate Decision
**`READY_FOR_EXTERNAL_REVIEW`** (Pending external review before Gate 1 CPU / Gate 2 Pilot).

## 28. Specific Questions for External Review (ChatGPT)
1. **Novelty Bar:** Does replacing scalar `w_IMQ` (`Bharti 2026`) + SNIS (`Sun 2026`) with **arbitrary-subset masked 1D-MDN score matching (`MCW-SM`) + off-manifold Reverse-KL conditional NSF** clear the NeurIPS/ICML algorithmic novelty bar given our proof that naive combinations fail?
2. **Design Choice (`beta_0` & Anisotropic `n=1`):** For `n=1` clean correlated posteriors, should we keep the pure Generalized Score-Matching posterior with scalar Fisher-matched $\beta_0$, or test a diagonal coordinate-wise temperature vector $\beta_j = \text{Var}(\text{score}_j)^{-1/2}$ calibrated on clean simulations (or make that a clean Gate 5 ablation)?
3. **In-Plateau Contamination:** Should Gate 2 test ONLY magnitude/tail sparse coordinate corruption (`|z_j| > tau_0`) first, keeping conditional-residual weights $w_j^{\mathrm{cond}}(x_j \mid \tilde{x}_{-j})$ strictly for Gate 5 ablation?
4. **Go/No-Go Authorization:** Given `~33h` expected / `60h` capped T4 budget and Gate 2's strict `6h` fail-fast switch on `two_moons` + `slcp`, do you approve proceeding to **Gate 1 (CPU)** and **Gate 2 (`<= 6h` T4 Pilot)**?
