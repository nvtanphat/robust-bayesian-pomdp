# Novelty Matrix & "Strip the New Name" Adversarial Verification

## 1. Algorithmic Component Comparison Matrix

| Dimension | `Sun2026` (ICML 2026) | `Bharti2026` (2026) | `Battaglia2025` (2025) | `Ward2022` (`RNPE`) | **`MCW-AGB` (Proposed)** |
|---|---|---|---|---|---|
| **Generalized Loss** | Power log-lik $\beta \log p(x|\theta)$ | Scalar IMQ weighted joint score matching | General loss at fixed data $Y$ | Spike-and-slab latent error $p(y|x)q(x)$ | **Masked Coordinate-Weighted Hyvärinen score matching** $\ell_{\mathrm{MCW}}(\theta; x)$ |
| **Cross-Coord Outlier Handling** | None (global $\beta$) | None (scalar $w(x)$ collapses clean dims) | N/A | Mixed-HMC binary mask $z_j$ | **Soft IMQ mask $\gamma_j(x_j)$ marginalizes corrupted $x_j$ inside arbitrary-subset surrogate** |
| **Calibration Without Real Data / `n=1`** | Simulator-only ($n \ge 1$) | Requires $n \ge 2$ (`MinCovDet`) | Fixed $Y$ only | Simulator-only ($n \ge 1$) | **Prior-predictive `(med_j, MAD_j)` Plateau-IMQ ($n \ge 1$, zero-shot)** |
| **Amortization Mechanism** | Forward KL via SNIS ($\beta \in [0.5, 1]$) or Langevin SDE | None (`NSM-Bayes`: slice MCMC) / Gaussian (`conj`) | Reverse KL over $\psi=(\eta,\phi)$ at fixed $Y$ | None (`100k` mixed-HMC MCMC) | **Off-Manifold Reverse KL over $(x, \beta)$ via differentiable $\ell_{\mathrm{MCW}}$** |
| **Posterior Family** | Conditional Flow / MDN | Nonparametric (MCMC) / Gaussian (`conj`) | Conditional Flow | Flow on MCMC-denoised $\tilde{x}$ | **$(x,\beta)$-Conditional NSF / MAF (multimodal, instant forward pass)** |

---

## 2. Mandatory Three "Strip the New Name" Novelty Checks

### Test 1: Strip the New Name — Is This Just `Bharti2026` (`NSM-Bayes`) + `Sun2026` (`(x, \beta)`-NPE)?
- **What fails if you literally combine them?**
  1. You **cannot** train `(x, \beta)`-NPE (`Sun2026` Route B SNIS) on `NSM-Bayes`'s generalized posterior $\pi(\theta)\exp(-\beta \ell_{\mathrm{SM}, W})$ using forward KL without MCMC, because $\exp(-\beta \ell_{\mathrm{SM}, W}) / p(x|\theta)$ is **not a tractable importance weight** when $p(x|\theta)$ is unknown and when off-manifold $x$ has $p(x) \approx 0$! (`Sun2026` Future Work explicitly states distance/loss-based GBI lacks sampler-free amortization.)
  2. Even if you evaluated `NSM-Bayes`'s scalar `w_IMQ(x)` at $n=1$ using simulator `(med, MAD)` and kept `q(x|\theta)` unmodified, our local verification (`verify_math.py`) proved two fatal breakdowns: (i) scalar $w(x)$ collapses ALL clean coordinates when one coordinate blows up (`[1.49, -1.17]` wrong-sign collapse on 2D Gaussian); (ii) naive diagonal coordinate weighting without masking STILL explodes (`[11.86, -12.86]`) via cross-coordinate likelihood coupling $(\Sigma^{-1})_{2,1} x_1$.
- **Verdict:** **PASS.** Removing either Masked Subset Score Matching (`MCW-SM`) or Off-Manifold Reverse-KL Amortization breaks correctness or speed completely.

### Test 2: Strip the New Name — Is This Just `Battaglia2025` (`2412.16419`) Applied to `x`?
- **Exact distinction:** `Battaglia2025` explicitly states that $x$-amortization was *not* done because SMI lacks a data-generating process, and their Reverse-KL target is a **tractable exact likelihood** at a single fixed dataset $Y$. Here:
  1. The target is a **learned, bounded-PIF generalized score-matching surrogate** $\ell_{\mathrm{MCW}}(\theta; x)$ in likelihood-free SBI;
  2. Conditioning varies over **both $(x, \beta)$**, and crucially requires **off-manifold context augmentation** $x \sim p_{\mathrm{aug}}(x)$ outside $\mathrm{supp}(p_{\mathrm{sim}})$ so the amortized flow remains accurate specifically on *unseen misspecified/outlier observations* without simulator re-calls or real data.
- **Verdict:** **PASS.**

### Test 3: Strip the New Name — Is `MCW-SM` Just `Ward2022` (`RNPE`) with Score Matching Instead of Spike-and-Slab MCMC?
- **Exact distinction:** `RNPE` relies on a prior flow $q(x)$ and an explicit Gaussian-Cauchy error model $p(y|x)$ sampled via `100,000` test-time mixed-HMC steps to impute $\tilde{x}$, then feeds $\tilde{x}$ into a **standard** unbounded NPE $q(\theta|\tilde{x})$. By contrast, `MCW-AGB`:
  1. Has **zero test-time MCMC** (single forward pass);
  2. Never passes imputed fake data $\tilde{x}$ directly into an unmodified NPE (which still extrapolates unpredictably if $q(\theta|\tilde{x})$ sees novel combinations); instead it modifies the **Generalized Bayesian loss itself** with provably bounded PIF (`Theorem 3`), preserving Fisher information on clean coordinates via arbitrary-subset conditional masking rather than sampling $2^{d_x}$ latent discrete indicators via mixed-HMC.
- **Verdict:** **PASS.**
