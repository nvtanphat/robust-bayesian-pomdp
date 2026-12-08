# Formal Bayesian Problem Formulation (Top-2 Comparison & Chosen Topic)

---

## 1. Runner-Up Formulation (`LocHT-BO`, Ranked #2 — Not Selected)

Given an unknown black-box objective $f \sim \mathcal{GP}(0, k)$ observed through noisy evaluations $y_t = f(x_t) + \epsilon_t$ where $\epsilon_t$ suffers localized heavy-tailed outliers (infinite variance or $\epsilon$-contamination concentrated in subsets of $\mathcal{X}$), `li2026tempered` forms a globally tempered posterior $p_{\alpha_t}(f \mid \mathcal{D}_t) \propto \pi(f) \prod_{i=1}^t p(y_i \mid f(x_i))^{\alpha_t}$, inflating variance everywhere by $1/\alpha_t$. Replacing global $\alpha_t$ with input-localized Student-$t$/Huber likelihoods reduces clean-region over-exploration, **but** classical Student-$t$ GP-BO and heavy-tailed truncation bandits already cover much of this formulation, yielding narrower algorithmic differentiation than Top-1.

---

## 2. Chosen Winner Formulation (`MCW-AGB` — Top-1 Selected)

### 2.1 Simulator Model, Misspecification, and Regimes
Let $\Theta \subseteq \mathbb{R}^{d_\theta}$ be the parameter space with proper prior $\pi(\theta)$, and let a black-box stochastic simulator define an intractable implicit likelihood $p(x \mid \theta)$ over summary/data vectors $x \in \mathcal{X} \subseteq \mathbb{R}^{d_x}$. During training, only synthetic draws $\{(\theta^{(i)}, x^{(i)})\}_{i=1}^M \stackrel{\text{i.i.d.}}{\sim} \pi(\theta) p(x \mid \theta)$ are available (**strictly zero real calibration data**).

At inference time, we observe either:
- **Single-observation regime ($n = 1$):** a single vector $x^{\mathrm{obs}} \in \mathbb{R}^{d_x}$ (`sbibm`, `Lorenz-96`), or
- **Multi-observation regime ($n \ge 1$):** an i.i.d. set $x_{1:n}^{\mathrm{obs}} = \{x^{(o)}_r\}_{r=1}^n$ (`g-and-k`, `SIR`),

drawn from an unknown true data-generating distribution $p^*$ that may deviate from $\{p(x \mid \theta) : \theta \in \Theta\}$ under two contamination topologies:
1. **Global observation contamination:** $p^* = (1 - \epsilon) p(x \mid \theta^\star) + \epsilon q_c(x)$ where outliers $x_c$ have arbitrary magnitude $\|x_c\|_2 \to \infty$ (e.g., Huber $\epsilon$-contamination or global misspecification).
2. **Sparse coordinate contamination:** for a subset of coordinates $\mathcal{C} \subset \{1, \dots, d_x\}$ ($|\mathcal{C}| < d_x$), observed components $x_j^{\mathrm{obs}}$ ($j \in \mathcal{C}$) suffer heavy-tailed shift or corruption ($|x_j^{\mathrm{obs}}| \to \infty$), while clean coordinates $\mathcal{U} = \{1, \dots, d_x\} \setminus \mathcal{C}$ remain informative about $\theta^\star$.

### 2.2 Generalized Bayesian Updating Objective
Under Bissiri et al. (2016), given a bounded-influence coordinate-weighted discrepancy loss $\ell_W(\theta; x)$ and learning rate (inverse temperature) $\beta > 0$, the target generalized Bayesian posterior is the unique minimizer of the variational free-energy objective:
$$p_{W,\beta}(\theta \mid x_{1:n}) = \arg\min_{q \in \mathcal{P}(\Theta)} \left\{ \mathbb{E}_{\theta \sim q}\left[ \frac{\beta}{n} \sum_{r=1}^n \ell_W(\theta; x_r) \right] + \mathrm{KL}\!\left(q(\theta) \,\|\, \pi(\theta)\right) \right\} = \frac{\pi(\theta)\exp\!\left(-\frac{\beta}{n}\sum_{r=1}^n \ell_W(\theta; x_r)\right)}{Z_{W,\beta}(x_{1:n})}.$$

*(Note: For single-observation SBI, $n = 1$, giving $\pi(\theta)\exp(-\beta \ell_W(\theta; x))$ directly; for $n > 1$, either sum-scaled $\beta_{\mathrm{agg}} = n\beta$ or normalized $n^{-1}\sum_{r=1}^n$ can be amortized identically over the mean loss.)*

### 2.3 Amortized Posterior Mapping Goal
We seek a single parametric conditional normalizing flow $q_\psi(\theta \mid x, \beta)$ trained **before test time** such that for any unseen observation $x^{\mathrm{obs}} \in \mathbb{R}^{d_x}$ (clean, globally misspecified, or sparsely coordinate-corrupted) and temperature $\beta \in [\beta_{\min}, \beta_{\max}]$:
1. Sampling $\theta \sim q_\psi(\theta \mid x^{\mathrm{obs}}, \beta)$ requires **one forward pass** (zero MCMC, zero simulator calls, zero retraining);
2. Both the **Global Posterior Influence Function** and **Coordinate Posterior Influence Function** remain uniformly bounded ($\sup \mathrm{PIF} < \infty$);
3. Under sparse corruption $\mathcal{C} \neq \emptyset$, clean coordinates $\mathcal{U}$ retain non-vanishing Fisher sensitivity without cross-coordinate leakage.
