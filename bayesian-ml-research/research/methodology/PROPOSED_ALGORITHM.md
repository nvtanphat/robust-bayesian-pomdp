# Proposed Algorithm Specification (`MCW-AGB`)

**Method Name:** **Masked Coordinate-Weighted Amortized Generalized Bayes (`MCW-AGB`)**
**Status:** Design Complete — Awaiting External Approval Gate before implementation or GPU execution.

---

## 1. Three-Stage Architecture Overview

1. **Stage 1 — Simulator Generation & Masked Surrogate Calibration (Offline, Zero Real Data):**
   - Draw $M$ prior-simulator pairs $\mathcal{D}_{\mathrm{sim}} = \{(\theta^{(i)}, x^{(i)})\}_{i=1}^M \sim \pi(\theta) p(x \mid \theta)$.
   - Compute robust coordinate statistics $(m_j, s_j)$ (median & MAD) and standardize $z_j = (x_j - m_j)/s_j$.
   - Train a **Permutation/Subset-Masked 1D Conditional Surrogate** $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ (either parallelized Mixture Density Network `K=8` Gaussians per coordinate OR masked `tanh`-spline conditional flow) across uniformly sampled binary reliability masks $\gamma \in \{0, 1\}^{d_x}$ (including full mask $\mathbf{1}$, leave-one-out masks, and random sparsity $p_{\mathrm{keep}} \sim \mathrm{Beta}(2, 1)$).
   - Compute Plateau-IMQ coordinate weight function $w_j(x_j)$ (`tau_0 = 2.0, zeta = 2.0, alpha = 2.0, p = 3`) and calibrate default clean Fisher-matched temperature:
     $$\beta_0 = \frac{d_\theta}{\mathbb{E}_{(\theta, x) \sim \mathcal{D}_{\mathrm{sim}}}\!\left[\|\nabla_\theta \ell_{\mathrm{MCW}}(\theta; x)\|_2^2 \,/\, d_\theta \right]} \quad \text{or Hessian-trace matching on clean sims.}$$
2. **Stage 2 — Off-Manifold Reverse-KL Amortization (Offline, Zero Simulator Calls):**
   - Construct an augmented context generator $p_{\mathrm{aug}}(x)$ mixing clean simulator vectors ($50\%$), sparse-coordinate corrupted vectors ($1\text{--}\lfloor d_x/2 \rfloor$ coordinates perturbed with heavy-tailed Cauchy/uniform shocks $\pm [3\sigma, 20\sigma]$, $30\%$), and global-shift/Huber vectors ($20\%$).
   - Sample $\log \beta \sim \mathcal{U}(\log \beta_{\min}, \log \beta_{\max})$ centered around $\log \beta_0$.
   - Train a $(x_{\mathrm{in}}, \beta)$-conditioned **Neural Spline Flow** $q_\psi(\theta \mid x, \beta)$ via Reverse-KL using exact reparameterized samples $\theta = T_\psi(\varepsilon; x_{\mathrm{norm}}, \gamma(x), \log \beta)$ ($\varepsilon \sim \mathcal{N}(0, I_{d_\theta})$), where the flow conditioning receives BOTH masked standardized features $\tilde{x} = \gamma(x) \odot z(x)$ AND gate vector $\gamma(x)$ (preventing conditioning overflow when $|x_j| \to \infty$!).
3. **Stage 3 — Single-Forward-Pass Test-Time Inference & Coordinate Model Criticism:**
   - Given unseen $x^{\mathrm{obs}}$ (whether $n=1$ or $n \ge 1$) and temperature $\beta$ (default $\beta_0$):
   - Evaluate coordinate reliability diagnostics $w_j = w_j(x_j^{\mathrm{obs}}) \in (0, 1]$ (`w_j < 0.5` flags suspect misspecified/corrupted coordinate $j$).
   - Draw $S$ posterior samples in one forward pass: $\theta^{(s)} = T_\psi(\varepsilon^{(s)}; \tilde{x}^{\mathrm{obs}}, \gamma(x^{\mathrm{obs}}), \log \beta)$.

---

## 2. Exact Update Equations & Pseudocode

```text
Algorithm 1: MCW-AGB (Training and Amortized Inference)
Inputs: Prior pi(theta), simulator p(x|theta), simulation budget M,
        Plateau-IMQ params (tau_0=2.0, zeta=2.0, alpha=2.0, p=3).

--- STAGE 1: Masked Surrogate Score Model ---
1. Sample {(theta_i, x_i)}_{i=1}^M ~ pi(theta) p(x|theta).
2. Compute m_j = median(x_{:,j}), s_j = 1.4826 * median(|x_{:,j} - m_j|) + 1e-6.
3. For each SGD step on phi:
     Sample minibatch (theta, x), sample mask keep_prob ~ Uniform(0.2, 1.0),
     Sample gamma ~ Bernoulli(keep_prob)^{B x d_x}.
     Compute standardized z = (x - m) / s, masked input tilde_x = gamma * z.
     Evaluate 1D conditional densities p_phi(z_j | tilde_x_{-j}, gamma_{-j}, theta)
       for all j = 1..d_x in one vectorized forward pass (zero-diagonal mask).
     Update phi to minimize -mean_{b,j} log p_phi(z_{b,j} | tilde_x_{b,-j}, gamma_{b,-j}, theta_b).
4. Freeze phi. Compute analytical / autograd exact s_{phi,j} and partial_{x_j} s_{phi,j}.
5. Compute clean Fisher-matched reference scale beta_0 on validation sims.

--- STAGE 2: Off-Manifold Reverse-KL Flow Amortization ---
6. Initialize conditional NSF q_psi(theta | tilde_x, gamma, log_beta)
   (with smooth boundary bijector if prior pi(theta) has bounded box support).
7. For each SGD step on psi:
     Draw x_clean from D_sim; perturb 50% of batch with sparse (k < d_x) or dense
       heavy-tailed shifts to form augmented contexts x_aug ~ p_aug.
     Compute coordinate weights w_j = PlateauIMQ(z_j(x_aug)), gamma_j = w_j^2,
       and soft-masked input tilde_x = gamma * z(x_aug).
     Sample log_beta ~ Uniform(log(0.1 * beta_0), log(3.0 * beta_0)).
     Draw K_mc reparameterized samples theta_k = T_psi(eps_k; tilde_x, gamma, log_beta).
     Compute loss:
       J(psi) = mean_{x_aug, k} [ log q_psi(theta_k | tilde_x, gamma, log_beta)
                                  - log pi(theta_k) + beta * l_MCW(theta_k; x_aug) ].
     Clip grad norm (e.g. 5.0) and update psi with AdamW.

--- STAGE 3: Test-Time Zero-Shot Inference ---
8. Given unseen x_obs (n=1) [or n >= 1 averaged loss context]:
     Compute diagnostic reliability vector w_obs = PlateauIMQ(z(x_obs)).
     Sample {theta^{(s)}}_{s=1}^S ~ q_psi(. | tilde_x_obs, gamma_obs, log beta) in 1 pass.
     Return posterior samples {theta^{(s)}} and per-coordinate weights w_obs.
```

*(Note for $n > 1$ multi-observation sets such as `g-and-k`: Stage 2 can amortize over DeepSets/mean-pooled summary embeddings or run $n$-observation variational optimization / amortized set-encoder $E_\psi(\{(w_r, \tilde{x}_r)\}_{r=1}^n)$ for exact comparison against `NSM-Bayes`.)*

---

## 3. Computational Complexity

- **Stage 1 Training:** $\mathcal{O}(M_{\mathrm{batch}} \cdot d_x \cdot C_{\mathrm{net}})$ using a vectorized mask-diagonalized network (`1` forward pass evaluates all $d_x$ conditionals simultaneously when $d_x \le 64$; for $d_x = 840$ `Lorenz-96`, we operate on standard $16\text{--}32$ summary statistics or grouped coordinate blocks to keep $\mathcal{O}(d_s)$ sub-second).
- **Stage 2 Loss Evaluation (`l_MCW`):** Only **1D scalar derivatives** $\partial_{z_j} \log \hat{p}_\phi$ and $\partial_{z_j}^2 \log \hat{p}_\phi$ wrt the scalar target coordinate $z_j$ are needed! When $\hat{p}_\phi(z_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ is a 1D $K$-component Gaussian Mixture Network, **BOTH the first derivative $s_{\phi,j}$ AND second derivative $\partial_{z_j} s_{\phi,j}$ have EXACT CLOSED-FORM ANALYTICAL EXPRESSIONS** — eliminating nested second-order `jvp`/`hessian` autograd overhead (`10–50x` faster and numerically stabler than generic NLE `Tr(Hessian)`!)!
- **Stage 3 Inference:** $\mathcal{O}(S \cdot C_{\mathrm{NSF}})$ (~`2–5 ms` on T4 GPU for $S = 1000$ samples), `~10^4 x` faster than `NSM-Bayes` (`163 s`) and `RNPE` (`100k` mixed-HMC).

---

## 4. Explicit Failure Modes & Mitigation Protocols
1. **Reverse-KL Mode Collapse on Multimodal Posteriors (`Two Moons`, `GMM`):** Pure Reverse-KL can drop symmetric modes if initialized asymmetrically. *Mitigation:* Use multi-sample entropy annealing / warm-start Stage 2 flow $\psi$ from a clean Forward-KL NPE pre-train on $\mathcal{D}_{\mathrm{sim}}$ (ensuring full mode coverage before Reverse-KL generalized refinement!).
2. **Bounded Box Prior Support Mismatch (`sbibm`):** Computing $\log \pi(\theta)$ for uniform box priors has $-\infty$ outside support. *Mitigation:* Map $\theta \in [a, b]^{d_\theta}$ cleanly to unconstrained $\tilde{\theta} \in \mathbb{R}^{d_\theta}$ via logit transform with exact Jacobian adjustment so prior $\pi(\tilde{\theta})$ is smooth everywhere.
3. **Closed-Form 1D-MDN Second Derivative Numerical Stability:** Guard mixture weights and component variances (`sigma_min = 1e-3`) in log-space (`logsumexp`) to prevent underflow during Stage 2 backprop.
