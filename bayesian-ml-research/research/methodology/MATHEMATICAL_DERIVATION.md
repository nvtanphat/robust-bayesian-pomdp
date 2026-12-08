# Mathematical Derivation & Theoretical Properties of `MCW-AGB`

---

## 1. Failure Mechanism of Prior Methods Under Sparse Coordinate Corruption

Recall the Posterior Influence Function (`PIF`, Ghosh et al. 2016; Matsubara et al. 2022; Bharti et al. 2026) under replacement of an observation $x$ by outlier $x_c$ (with $n=1$ or $r \in \{1,\dots,n\}$):
$$\mathrm{PIF}_\Delta(x_c, \theta; \ell) := \sup_{\theta \in \Theta} \left| \pi_{\ell}(\theta \mid x_c) - \pi_{\ell}(\theta \mid x) \right|, \qquad \mathrm{PIF}_{\mathrm{KL}}(x_c; \ell) := \mathrm{KL}\!\left(\pi_{\ell}(\cdot \mid x) \,\|\, \pi_{\ell}(\cdot \mid x_c)\right).$$

**Theorem 1 (Unbounded PIF of Amortized Power Posteriors and Clean-Coordinate Collapse of Scalar/Uncoupled Weights).**
Let $x^{(c)} \in \mathbb{R}^{d_x}$ agree with clean $x$ on $\mathcal{U} = \{2, \dots, d_x\}$ and let $|x_1^{(c)}| \to \infty$ (sparse corruption on coordinate $1$).
1. *(Power Posterior Failure, `sun2026amortized`):* For any non-degenerate parametric or MAF/Gaussian surrogate likelihood $\hat{p}(x \mid \theta)$ with quadratic/unbounded score growth wrt $x_1$ and any fixed $\beta > 0$, $\sup_{x_1^{(c)}, \theta} \mathrm{PIF}_\Delta(x^{(c)}, \theta; -\beta \log \hat{p}) = \infty$ and $\lim_{|x_1^{(c)}| \to \infty} \mathrm{PIF}_{\mathrm{KL}} = \infty$.
2. *(Scalar IMQ Collapse, `bharti2026amortised`):* For scalar IMQ weight $w_{\mathrm{scal}}(x) = (1 + (x - \hat{\mu})^\top \hat{\Sigma}^{-1}(x - \hat{\mu})/\zeta^2)^{-\alpha/2}$ ($\alpha \ge 1$) applied to Hyvärinen score matching $\ell_{\mathrm{SM}, w_{\mathrm{scal}}}$, both the score weight and cross-coordinate clean likelihood information collapse globally:
   $$\lim_{|x_1^{(c)}| \to \infty} w_{\mathrm{scal}}(x^{(c)}) = 0 \implies \lim_{|x_1^{(c)}| \to \infty} \left\| \nabla_\theta \ell_{\mathrm{SM}, w_{\mathrm{scal}}}(\theta; x^{(c)}) \right\|_2 = 0,$$
   so the posterior reverts uniformly to prior $\pi(\theta)$ on $\theta$ dimensions informed exclusively by clean $x_{\mathcal{U}}$. (Confirmed numerically on 2D correlated Gaussian in `verify_math.py`: scalar IMQ yields MAP `[1.49, -1.17]`, inverting clean $\theta_2 = +0.80$.)
3. *(Naive Diagonal Coupling Explosion):* Suppose $x \mid \theta \sim \mathcal{N}(\theta, \Sigma)$ with off-diagonal precision $(\Sigma^{-1})_{k,1} \neq 0$ for some $k \in \mathcal{U}$, and diagonal weight matrix $W(x) = \mathrm{diag}(w_1(x_1), \dots, w_{d_x}(x_{d_x}))$ multiplies the **joint** score $\nabla_x \log p(x \mid \theta)$. Then $\partial_{x_k}\log p(x^{(c)}|\theta) = -\sum_m (\Sigma^{-1})_{k,m}(x_m^{(c)} - \theta_m)$ grows linearly in $|x_1^{(c)}|$ while $w_k(x_k^{(c)}) = w_k(x_k) > 0$ remains strictly positive. Thus $\sup_{x_1^{(c)}} |\nabla_\theta \ell_{\mathrm{diag}}(\theta; x^{(c)})| = \infty$ and $\sup_{x_1^{(c)}} \mathrm{PIF}_{\mathrm{KL}} = \infty$. (Confirmed in `verify_math.py`: naive diagonal weights yield MAP `[11.86, -12.86]`.)

---

## 2. Prior-Predictive Plateau-IMQ and Masked Coordinate-Weighted Score Matching (`MCW-SM`)

### 2.1 Single-Observation Well-Posed Coordinate Weighting (`n >= 1`)
From training simulations $\{x^{(i)}\}_{i=1}^M \sim p(x)$ (zero real test data needed), compute robust coordinate-wise location and scale:
$$m_j = \mathrm{median}_i(x_j^{(i)}), \qquad s_j = 1.4826 \cdot \mathrm{median}_i\left|x_j^{(i)} - m_j\right| + \epsilon_{\mathrm{mad}}, \qquad z_j(x_j) := \frac{x_j - m_j}{s_j}.$$
Define the $C^2$-smooth **Plateau-IMQ coordinate weight** with clean trust radius $\tau_0 > 0$, IMQ scale $\zeta > 0$, exponent $\alpha \ge 2$, and smoothness degree $p = 3$:
$$w_j(x_j) := \begin{cases} 1, & |z_j(x_j)| \le \tau_0, \\ \left( 1 + \frac{(|z_j(x_j)| - \tau_0)^3}{\zeta^3} \right)^{-\alpha/2}, & |z_j(x_j)| > \tau_0. \end{cases}$$
Check regularity at $|z_j| = \tau_0$: $w_j(\tau_0^\pm) = 1$, $w_j'(\tau_0^\pm) = 0$, and $w_j''(\tau_0^\pm) = 0$, so $w_j \in C^2(\mathbb{R})$ with $w_j(x_j) \in (0, 1]$ everywhere and exact flat plateau inside $|z_j| \le \tau_0$ (eliminating derivative-shift bias $\partial_{x_j}(w_j^2)$ on clean in-distribution data!). Notice also that $w_j$ works identically for $n=1$ and $n \ge 1$.

### 2.2 Soft-Masked Arbitrary-Subset Score Matching (`MCW-SM`)
Let $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ be a Stage-1 neural conditional density surrogate trained on clean simulator draws $(\theta, x)$ with random binary masks $\gamma \in \{0, 1\}^{d_x}$ (where masked entry $k$ sets $\gamma_k = 0$ and masked value $\tilde{x}_k = 0$). During inference/loss evaluation at $x \in \mathbb{R}^{d_x}$, define the **soft reliability gate** and **soft-masked input**:
$$\gamma_k(x_k) := w_k(x_k)^2 \in (0, 1], \qquad \tilde{x}_k(x_k) := \gamma_k(x_k) \cdot z_k(x_k).$$
Crucially, as $|z_k| \to \infty$, because $\alpha \ge 2$ and cubic tail $(|z_k| - \tau_0)^3$ decays as $|z_k|^{-3\alpha} \le |z_k|^{-6}$:
$$\lim_{|x_k| \to \infty} \gamma_k(x_k) = 0, \qquad \lim_{|x_k| \to \infty} \tilde{x}_k(x_k) = \lim_{|z_k|\to\infty} \gamma_k(z_k) z_k = \mathcal{O}(|z_k|^{1 - 3\alpha}) = 0.$$
Define the coordinate-$j$ conditional score $s_{\phi, j}(\theta; x) := \partial_{x_j} \log \hat{p}_\phi(x_j \mid \tilde{x}_{-j}(x_{-j}), \gamma_{-j}(x_{-j}), \theta)$.
The **Masked Coordinate-Weighted Hyvärinen Score-Matching Loss** is:
$$\ell_{\mathrm{MCW}}(\theta; x) := \sum_{j=1}^{d_x} \left[ \frac{1}{2} w_j(x_j)^2 \, s_{\phi, j}(\theta; x)^2 + \partial_{x_j}\!\left( w_j(x_j)^2 \, s_{\phi, j}(\theta; x) \right) \right].$$
Observe a critical structural simplification: $(\tilde{x}_{-j}, \gamma_{-j})$ **does not depend on $x_j$**, so $\partial_{x_j}$ differentiates ONLY $w_j(x_j)^2$ and the explicit first argument $x_j$ of $s_{\phi,j}$ — zero cross-coordinate chain-rule terms arise!

---

## 3. Main Theoretical Guarantees

**Theorem 2 (Clean-Regime Pseudo-Score Fisher Consistency).**
Suppose all coordinates lie within the trust plateau ($|z_j(x_j)| \le \tau_0$ so $w_j(x_j) \equiv 1$, $\gamma_k \equiv 1$), and $\hat{p}_\phi(x_j \mid x_{-j}, \mathbf{1}, \theta) = p(x_j \mid x_{-j}, \theta)$ matches the simulator conditional density with standard integration-by-parts boundary decay $\lim_{|x_j|\to\infty} p^*(x) \partial_{x_j} \log p(x_j \mid x_{-j}, \theta) = 0$.
1. Because $\partial_{x_j} \log p(x_j \mid x_{-j}, \theta) \equiv \partial_{x_j} \log p(x \mid \theta)$, inside the clean plateau $\ell_{\mathrm{MCW}}(\theta; x)$ equals the exact unweighted Hyvärinen joint score-matching loss of the full model $p(x \mid \theta)$ with zero `dw` derivative bias.
2. In population under well-specified $p^* = p(\cdot \mid \theta^\star)$,
   $$\mathbb{E}_{x \sim p^*}\!\left[\ell_{\mathrm{MCW}}(\theta; x)\right] = \frac{1}{2} \mathbb{E}_{p^*}\!\left[\left\|\nabla_x \log p(x \mid \theta) - \nabla_x \log p^*(x)\right\|_2^2\right] + C(p^*),$$
   which is uniquely minimized at $\theta = \theta^\star$ whenever $p(\cdot \mid \theta)$ is score-identifiable.

*Proof Sketch:* Integrate by parts coordinate-by-coordinate: since $w_j \equiv 1$ inside the plateau and decays like $|z_j|^{-3\alpha/2}$ outside, standard boundary vanishing holds and $\mathbb{E}_{p^*}[\partial_{x_j} s_j] = -\mathbb{E}_{p^*}[s_j \partial_{x_j} \log p^*]$ yields the weighted Fisher divergence, equal to full Fisher divergence when $w_j \approx 1$ on $\mathrm{supp}(p^*)$. $\square$

**Theorem 3 (Bounded Joint & Coordinate PIF + Non-Vanishing Clean Information).**
Let $\pi(\theta)$ be a sub-exponential prior ($\pi(\theta) \le C e^{-c\|\theta\|}$) or bounded-support prior (`sbibm` box priors), and let each conditional density $\hat{p}_\phi(x_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ be a $C^2$ bounded-coefficient Gaussian Mixture Network or `tanh`-MAF/spline whose conditioning MLP outputs are bounded in $(\tilde{x}_{-j}, \gamma_{-j})$ and grow at most polynomially $(1 + \|\theta\|^r)$ in $\theta$, with $|\partial_{x_j}^k \log \hat{p}_\phi| \le P_k(\theta)(1 + |x_j|)$ ($k=1,2$). With Plateau-IMQ exponent $\alpha \ge 2$ ($p=3$):
1. *(Global & Coordinate Bounded PIF):* For any fixed $x$ and arbitrary contamination subset $\mathcal{C} \subset \{1, \dots, d_x\}$ with $\sup_{j \in \mathcal{C}} |x_j^{(c)}| \to \infty$,
   $$\sup_{x^{(c)}_{\mathcal{C}}, \, \theta \in \Theta} \left| \ell_{\mathrm{MCW}}(\theta; x^{(c)}) - \ell_{\mathrm{MCW}}(\theta; x) \right| < \infty \quad \Longrightarrow \quad \sup_{x^{(c)}_{\mathcal{C}}} \mathrm{PIF}_{\mathrm{KL}}(x^{(c)}; \ell_{\mathrm{MCW}}) < \infty \text{ and } \sup_{x^{(c)}_{\mathcal{C}}} \mathrm{PIF}_\Delta < \infty.$$
2. *(Exact Contaminated Coordinate Marginalization & Clean Sensitivity Preservation):* For every $j \in \mathcal{C}$, term $j$ vanishes uniformly ($\lim_{|x_j^{(c)}|\to\infty} \ell_{\mathrm{MCW}, j}(\theta; x^{(c)}) = 0$). Simultaneously, in every clean term $k \in \mathcal{U}$, $(\gamma_j, \tilde{x}_j) \to (0, 0)$, so $\ell_{\mathrm{MCW}, k}(\theta; x^{(c)}) \to \ell_{\mathrm{MCW}, k}(\theta; x_{\mathcal{U}})$ — the clean conditional score evaluated with corrupted coordinates marginalized out. Hence whenever $\theta$ is identifiable from $x_{\mathcal{U}}$, the clean-coordinate Fisher sensitivity $\|\nabla_\theta \sum_{k \in \mathcal{U}} \ell_{\mathrm{MCW}, k}\|_2$ stays bounded away from $0$ (`verified: [0.004, 1.069]` vs scalar collapse `[1.49, -1.17]`).

*Proof Sketch:* Since $w_j(x_j)^2 \sim |z_j|^{-3\alpha}$ with $\alpha \ge 2$ (`\ge |z_j|^{-6}`) and $\partial_{x_j}(w_j^2) \sim |z_j|^{-3\alpha-1}$, multiplying $(1 + |x_j|)^2$ gives $\mathcal{O}(|z_j|^{2 - 3\alpha}) \to 0$ uniformly in $\theta$ when weighted against $e^{-c\|\theta\|}$. For $k \in \mathcal{U}$, $(\gamma_j, \tilde{x}_j) \to (0,0)$ in the bounded conditioning MLP leaves $s_{\phi, k}$ finite and evaluated at clean marginal inputs $x_{\mathcal{U}}$, guaranteeing strict non-vanishing information on clean dimensions. $\square$

**Proposition 4 (Off-Manifold Reverse-KL Amortization Optimality).**
Let $p_{\mathrm{aug}}(x)$ be any augmentation distribution over $\mathbb{R}^{d_x}$ satisfying $\mathrm{supp}(p_{\mathrm{aug}}) \supset \mathrm{supp}(p) \cup \mathcal{X}_{\mathrm{shift}}$ and let $p(\beta)$ have full support on $[\beta_{\min}, \beta_{\max}]$. Training a universal conditional normalizing flow $q_\psi(\theta \mid x, \beta)$ via:
$$\mathcal{J}(\psi) = \mathbb{E}_{x \sim p_{\mathrm{aug}}, \, \beta \sim p(\beta), \, z \sim \mathcal{N}(0, I)} \left[ \log q_\psi(T_\psi(z; x, \beta) \mid x, \beta) - \log \pi(T_\psi(z; x, \beta)) + \beta \ell_{\mathrm{MCW}}(T_\psi(z; x, \beta); x) \right]$$
requires **zero simulator calls** during Stage 2 and attains its unique global minimum iff $q_\psi(\theta \mid x, \beta) = p_{W, \beta}(\theta \mid x)$ for $p_{\mathrm{aug}} \otimes p(\beta)$-a.e. $(x, \beta)$, using **one forward pass** at test time across multimodal posteriors.

---

## 4. Honest Limitations of the Theory
1. **In-Plateau Misspecification (`|z_j| <= tau_0`):** If contamination perturbs a coordinate strictly inside the marginal trust plateau ($|z_j| \le \tau_0$) while violating cross-coordinate dependencies, marginal $w_j$ equals $1$ (an ablation using conditional Mahalanobis/residual weights $w_j^{\mathrm{cond}}(x_j \mid \tilde{x}_{-j})$ is pre-registered in `MINIMUM_EXPERIMENT_PROTOCOL.md` to test this regime!).
2. **Finite-$n=1$ Curvature vs Exact Likelihood:** Hyvärinen score matching scales as inverse variance squared ($\Sigma^{-2}$) rather than log-likelihood precision ($\Sigma^{-1}$); therefore **Fisher-information matching $\beta_0$** (calibrated automatically on clean training pairs so expected score trace matches Bayes Fisher information, `Holmes & Walker 2017`) is required to prevent over/under-confident dispersion on clean data.
3. **Surrogate Subset Error:** `MCW-SM` inherits approximation error if the masked 1D-conditional density estimator $\hat{p}_\phi$ underfits complex multimodal conditionals $p(x_j \mid x_M, \theta)$.
