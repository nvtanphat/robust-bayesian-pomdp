# Research Gap Verification & Counter-Evidence Audit

Target Winner Under Verification: **Candidate 1 (`MCW-AGB`: Amortized Coordinate-Robust Generalized Bayesian SBI via Masked Score Matching and Off-Manifold Reverse-KL Flows)**.

---

## 1. Mandatory 10-Question Gap Verification

### Q1. Exact Gap Being Claimed
In Simulation-Based Inference (`SBI`), no existing method simultaneously achieves **all five** properties without real-world calibration data:
1. **Fully amortized single-pass sampling** at test time across arbitrary new observations $x_{\mathrm{obs}}$ and temperatures $\beta$ (zero test-time MCMC or sequential ABC retraining);
2. **Provably bounded Posterior Influence Function (`PIF`)** against arbitrary misspecification and unbounded outliers;
3. **Single-observation (`n = 1`) applicability** as well as multi-observation (`n >= 1`);
4. **Multimodal / non-Gaussian posterior expressivity** (no exponential-family Gaussian conjugacy restriction);
5. **Sparse coordinate-contamination selectivity** — ignoring corrupted summary coordinates $x_j$ without collapsing Fisher information on clean coordinates $x_{-j}$ and without cross-coordinate gradient leakage.

### Q2. Why Existing SOTA Methods Do Not Solve This
Verified directly against full texts and repositories:
- `sun2026amortized` (ICML 2026) amortizes the **power posterior** $\pi(\theta)p(x|\theta)^\beta$: retains **unbounded PIF** (`bharti2026amortised`, Thm 1), its Route B SNIS has finite variance only on $\beta \in [0.5, 1]$ (Prop. 4.2) and collapses off-manifold (p. 8), and Future Work explicitly leaves sampler-free amortization of distance/loss-based GBI open.
- `bharti2026amortised` (Feb 2026) proves bounded PIF via scalar `w_IMQ(x)` score matching, **but**: (i) `NSM-Bayes` requires $n \ge 2$ (`MinCovDet`), requires `>= 2` MCMC runs to tune $\beta$ plus test-time slice-sampler MCMC (`~163 s`), and uses a **scalar** weight $w(x)$ that shrinks clean coordinates globally when $k < d_x$ coordinates blow up; (ii) `NSM-Bayes-conj` forces an exponential-family Gaussian surrogate (`Assumption A3`, Prop. 1), failing on multimodal posteriors.
- `gao2023generalized` (`ACE`, NeurIPS 2023) and `ward2022robust` (`RNPE`, NeurIPS 2022) require test-time MCMC (`~390 s` / `100,000` mixed-HMC steps).
- `huang2023learning` (`NPE-RS`, NeurIPS 2023) optimizes summary embeddings specifically for one $y_{\mathrm{obs}}$, requiring retraining per observation.
- `mishra2026robust` (ICLR 2026), `ocallaghan2025rvnp`, and `ruhlmann2026fmcpe` require real unlabeled or paired calibration observations (`{x*_m}`, `O`, `D_cal`).
- `battaglia2025amortized` (2025) runs Reverse-KL flow amortization **only over hyperparameters** $(\eta, \phi)$ at fixed data $Y$.

### Q3. Why Prior Methods Failed When Tested
- **Scalar IMQ collapse & wrong-sign bias (verified in local math check `verify_math.py`):** On a 2D correlated Gaussian ($\Sigma_{12} = 0.5$, $x_{\mathrm{obs}} = [50, 1]$, prior $\mathcal{N}(0, 4I)$), unweighted score matching explodes (`[16.21, -14.78]`), scalar IMQ collapses/inverts sign (`[1.49, -1.17]` vs exact clean-$x_2$ posterior `[0.00, 0.80]`), and **naive diagonal coordinate weighting** on the joint score STILL explodes (`[11.86, -12.86]`) because $\partial_{x_2}\log p(x_1,x_2|\theta)$ linearly injects corrupted $x_1$ via $(\Sigma^{-1})_{2,1}$.
- **On-manifold SNIS/forward-KL collapse:** Forward-KL NPE / SNIS reweighting only sees simulator draws $x \sim p(x)$ and collapses when $x_{\mathrm{obs}}$ sits in low-density corrupted regions.

### Q4. Core Algorithmic & Bayesian Contributions
1. **Prior-Predictive Plateau-IMQ Coordinate Weights + Arbitrary-Subset Masked Score Matching (`MCW-SM`):** Uses simulator median/MAD `(m_j, s_j)` (working at $n=1$ as well as $n\ge 1$) with $C^2$ Plateau-IMQ weights $w_j(x_j)$ (`1` inside trust plateau $|z_j| \le \tau_0$, smooth IMQ decay outside) AND soft mask gates $\gamma_k = w_k^2$ fed into an arbitrary-subset conditional score surrogate $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$. As $|x_{c,j}| \to \infty$, term $j$ vanishes cleanly while $\gamma_j \to 0, \tilde{x}_j \to 0$ marginalizes $x_{c,j}$ out of all clean coordinates $k \neq j$. (On `verify_mcw.py`, MAP recovers `[0.004, 1.069]`, eliminating explosion and sign inversion.)
2. **Off-Manifold Reverse-KL Conditional Flow Amortization (`q_\psi(\theta \mid x, \beta)`):** Trains an expressive $(x, \beta)$-conditioned normalizing flow against $\pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$ over an augmented off-manifold distribution $p_{\mathrm{aug}}(x)$ (clean + sparse/dense heavy-tailed perturbations), achieving millisecond multimodal inference with zero test-time MCMC and zero real calibration data.

### Q5. Counter-Evidence Searched & Evaluated
- **Counter-evidence 1:** *Schwank, McCormack & Drton (AISTATS 2025), "Robust Score Matching"* — Checked: proposes Geometric Median of Means (`GMoM`) point estimation for exponential-family graphical models; not Bayesian posterior inference and not amortized.
- **Counter-evidence 2:** *Battaglia & Nicholls (2025), `2412.16419`* — Checked full text: explicitly states Reverse-KL conditional flows are amortized over $(\eta, \phi)$ at fixed $Y$, NOT over observations $x$.
- **Counter-evidence 3:** *Mishra et al. (ICLR 2026), `2501.13483`* — Checked full text: uses Reverse/variance self-consistency losses on real unlabeled data `{x*_m}` targeting Target 1 (unmodified analytic Bayes posterior), which has unbounded PIF under misspecification and cannot run zero-shot without real observations.
- **Counter-evidence 4:** *Ezzerg et al. (2025) / Altamirano et al. (2024)* — Cited in `bharti2026amortised`: provide scalar Plateau-IMQ / SE weights for $n$-sample scalar GBI/Conjugate Bayes; do not solve arbitrary-subset coordinate marginalization, multimodal flow amortization, or single-observation SBI.

### Q6. Failure Modes Under Misspecification & Assumption Violations
1. **In-support adversarial bias (`|z_j| <= tau_0`):** If contamination shifts a coordinate *within* the prior-predictive plateau $|z_j| \le \tau_0$ (not marginally extreme, only jointly inconsistent with $x_{-j}$), marginal weights stay near $1$. *Mitigation/Scope:* Honest scope boundary — marginal Plateau-IMQ defends tail/magnitude coordinate outliers & global misspecification; conditional-residual weights $w_j^{\mathrm{cond}}(x_j \mid x_{-j})$ (ablation!) can flag off-manifold correlations if $d_x \ge 2$, though at added variance.
2. **Masked surrogate approximation error:** If $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ fits arbitrary subsets poorly in high dimensions ($d_x = 840$ in `Lorenz-96`), `MCW-SM` targets an imperfect surrogate score. *Mitigation:* Use invariant/grouped masking (or summary-level factorization for 840-d trajectories) and verify against ground-truth MCMC in Gate 1–2.
3. **Finite-$n=1$ Godambe / weighting mismatch on clean data:** When $n=1$ and $\beta \ell_{\mathrm{MCW}}$ replaces $-\log p(x|\theta)$, posterior covariance approximates $\Sigma^{-2}$ rather than $\Sigma^{-1}$ unless calibrated by Fisher-information matching $\beta_0$, and can differ from exact Bayes curvature for correlated non-Gaussian likelihoods.

### Q7. How `MCW-AGB` Differs from Previous Abandoned Work (`M2`/`M3`/`M4`/`PS-GB-SMC`)
Completely distinct problem, math, domain, and algorithms:
- **Zero overlap** with sequential state filtering, POMDPs, particle filters, NIS gating, Beta-SMC, or adaptive forgetting windows.
- Pure **static/simulator Bayesian inference**: amortized normalizing flows + Hyvärinen score matching + Generalized Bayesian Inference (`Bissiri 2016`), benchmarked on canonical SBI suites (`sbibm`, `g-and-k`, `SIR`, `Lorenz-96`).

### Q8. Real-World & AI Engineer Portfolio Value
Amortized SBI underpins climate modeling, computational neuroscience (`Hodgkin-Huxley`), epidemiology (`SIR`), and astrophysics (`Gaia`), while **generalized variational normalizing flows + bounded-influence diagnostics (`w_j` per feature)** directly demonstrate core probabilistic AI engineering: PyTorch normalizing flows, `torch.func` higher-order score/divergence autograd, calibration metrics, and fault-tolerant sensor/feature-level uncertainty diagnostics.

### Q9. Feasibility Verification on Kaggle T4 (16 GB VRAM, <= 60h Total)
- Benchmark networks (`tanh`-MAF / Neural Spline Flows with `2–6` hidden layers, width `64–128`) use `< 500 MB` VRAM — zero OOM risk.
- Simulator runs (`sbibm`, `g-and-k`, `SIR`, `Lorenz-96`) + Stage 1/2 flow training take `~5–25 minutes` per benchmark seed on T4 (`~35–42 GPU-hours` total across 5–10 seeds, all baselines, and ablations, leaving `>= 18h` margin).

### Q10. Explicit Risk of Marginal / Incremental Rejection
Highest reviewer risk: *"Isn't this just Bharti's `NSM-Bayes` + Sun's conditional flow with diagonal weights?"*
- **Exact counter-proof (`verify_math.py` + Theorem 1):** Replacing scalar IMQ in `NSM-Bayes` with diagonal weights **catastrophically fails** on correlated data (`[11.86, -12.86]` explosion), AND naive `NPE` / `Route B SNIS` fails off-manifold (`beta < 0.5`). Neither component works by simple combination — **subset-masked conditional score matching (`MCW-SM`) + off-manifold Reverse-KL flow amortization** are both algorithmically necessary to resolve the two mathematically coupled failure modes.
