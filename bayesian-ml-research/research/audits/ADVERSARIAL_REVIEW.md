# Adversarial Simulated Peer Review — Pre-Execution Approval Gate

Before writing full implementation code or spending Kaggle T4 GPU hours, three independent adversarial reviewers evaluate `MCW-AGB` to surface mathematical flaws, novelty gaps, or experimental traps early.

---

## Reviewer 1 — Bayesian Machine Learning Theorist

### Critical Questions & Flaws Investigated
1. **Is $\pi(\theta)\exp(-\beta \ell_{\mathrm{MCW}}(\theta; x))$ a genuine Bayesian update, or an ad-hoc regularized optimization?**
   - *Critique:* `MCW-SM` replaces $-\log p(x \mid \theta)$ with a Hyvärinen divergence objective. Under exact $n = 1$ data, $-\log p(x \mid \theta)$ has Hessian $\mathcal{I}(\theta)$ whereas unweighted Hyvärinen score matching scales as $\mathcal{I}(\theta)^2$. Can $\beta$ really fix a matrix power mismatch ($\Sigma^{-2}$ vs $\Sigma^{-1}$) when eigenvalues of $\Sigma$ vary across dimensions?
   - *Verification & Honest Defense:* In our `verify_mcw.py` sanity check on 2D correlated Gaussian ($\Sigma = [[1, 0.5], [0.5, 1]]$), clean `MCW-SM` gave MAP `[0.988, 0.988]` vs exact Bayes `[0.727, 0.727]` at uncalibrated $\beta = 1.0$. Why? Two reasons: (i) scalar $\beta_0$ matches trace scale, not directional curvature $\Sigma^{-2}$ vs $\Sigma^{-1}$, and (ii) inside `tanh`/Gaussian conditionals, score variance scales quadratically unless normalized per coordinate (`W` scaling or learned/calibrated $\beta$). **Wait — crucial insight!** In Generalized Bayes (`Bissiri 2016`), the generalized posterior is NOT required to replicate exact $\Sigma^{-1}$ likelihood curvature — it IS the optimal belief update for loss $\ell_{\mathrm{MCW}}$, *AND* matching Fisher scale $\beta_0$ preserves calibrated frequentist coverage on well-specified regimes (`Theorem 2` + `g-and-k` in `bharti2026amortised`). We MUST honestly state in the paper that `MCW-AGB` targets a **Generalized Score-Matching Posterior**, not exact likelihood Bayes covariance in finite $n=1$ anisotropic models!
2. **Does Soft-Masked Conditioning Violate Integration-by-Parts in Hyvärinen Divergence?**
   - *Critique:* If $\gamma_{-j}(x_{-j})$ depends on $x$, doesn't differentiating $w_j^2 s_{\phi, j}$ wrt $x_j$ break integration-by-parts?
   - *Check:* **No!** By construction, $\tilde{x}_{-j}$ and $\gamma_{-j}$ depend ONLY on $x_{-j} = \{x_k : k \neq j\}$, NOT on $x_j$! Holding $x_{-j}$ fixed, integrating $\partial_{x_j}(w_j(x_j)^2 p^*(x_j | x_{-j}) s_{\phi, j}(x_j | \dots))$ over $x_j \in \mathbb{R}$ holds **exact** 1D integration-by-parts for each coordinate $j$ cleanly!

### Verdict (Reviewer 1): **PROCEED WITH EXPLICIT SCOPE BOUNDARY** (Must clearly distinguish Generalized Score-Matching Posterior curvature from exact likelihood Bayes covariance in anisotropic $n=1$ models).

---

## Reviewer 2 — NeurIPS / ICML Robust SBI Methodologist

### Critical Questions & Flaws Investigated
1. **Isn't this just combining `Bharti2026` (`NSM-Bayes`) + `Sun2026` (`(x, \beta)`-NPE)?**
   - *Critique:* You use IMQ weights (`Bharti`) and a $(x,\beta)$-conditional normalizing flow (`Sun`). Why isn't this technique stitching?
   - *Counter-Evidence (`verify_math.py` + `PROPOSED_ALGORITHM.md`):*
     (a) `Sun2026` uses forward KL via SNIS (`Route B`), which CANNOT train arbitrary score-matching targets without MCMC and provably diverges for $\beta < 0.5$ or off-manifold $x$. Switching to **Off-Manifold Reverse-KL** over synthetic augmented contexts $p_{\mathrm{aug}}(x)$ is structurally required.
     (b) `Bharti2026`'s scalar `w_IMQ` requires $n \ge 2$ (`MinCovDet`) and **inverted clean $\theta_2$** (`[1.49, -1.17]` vs `+0.80`) on sparse contamination, while naive diagonal weights **exploded** (`[11.86, -12.86]`). Without **arbitrary-subset masking $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$**, diagonal coordinate weights fail mathematically!
2. **Does Reverse-KL collapse modes on `two_moons` and `slcp`?**
   - *Critique:* Everyone knows $\mathrm{KL}(q \| p)$ is mode-seeking and drops modes on multimodal posteriors!
   - *Mitigation Check:* Gate 2 specifically puts `two_moons` (bimodal) and `slcp` (4-mode!) at the front of the pipeline (`C2ST <= 0.65` required!). Forward-KL NPE warm-start + temperature-annealed Reverse-KL (`beta: 0.1 -> beta_0`) + NSF expressivity must pass Gate 2 or trigger immediate **NO-GO / Pivot**!
3. **What about In-Plateau Misspecification (`|z_j| <= tau_0`)?**
   - *Critique:* If a sensor freezes at `0.0` (the median!), $|z_j| = 0 \le \tau_0$, so marginal `w_j = 1` will NOT catch it!
   - *Admission & Plan:* Valid limitation! Marginal Plateau-IMQ detects magnitude/distribution-tail contamination; frozen-at-median / correlation-breaking contamination requires **conditional residual weights** $w_j^{\mathrm{cond}}(x_j \mid \tilde{x}_{-j})$ (using predicted mean/std from Stage 1's own masked conditional surrogate $\hat{p}_\phi$!). Gate 5 includes ablation `(e)` comparing marginal vs conditional-residual weights!

### Verdict (Reviewer 2): **CONDITIONALLY ACCEPTABLE FOR GATE 1–2** (Mode-coverage on `two_moons`/`slcp` under Reverse-KL is the #1 empirical make-or-break risk).

---

## Reviewer 3 — Compute, Reproducibility, & Engineering Auditor

### Critical Questions & Flaws Investigated
1. **License hygiene on `Komorebiww/amortized-generalized-bayes` and `bharti-ayush/nsm-bayes`?**
   - *Audit Result:* GitHub API confirmed both repos currently have `license: None`. Clean-room MIT reimplementation using `sbi` (`Apache-2.0`) and `sbibm` (`MIT`) eliminates copyright contamination.
2. **Are `60 GPU-hours` on Kaggle T4 realistic for Stage 1 Masked 1D-MDN + Stage 2 Reverse-KL NSF + 6 Baselines?**
   - *Audit Result:* Stage 2 evaluates closed-form 1D Gaussian Mixture score & second derivatives (`O(K)` scalar ops, NO nested `hessian()` autograd!). For $d_x \le 16$, each batch takes milliseconds. Only `Lorenz-96` (`d_x = 840` raw path) must reduce to summary features ($d_s \le 24$) before Stage 1, and `RNPE`/`ACE` MCMC baselines should be capped at 20 test observations to prevent MCMC dominating T4 hours.
3. **Zero overlap with old `robust-bayesian-pomdp`?**
   - *Audit Result:* Verified completely separate domain (`SBI` & normalizing flows vs `POMDP` filtering), separate folder (`bayesian-ml-research/`), zero modifications to old codebase.

### Verdict (Reviewer 3): **APPROVED FOR GATE 1–2 PILOT** (Clean T4 margin `~20h` reserve).
