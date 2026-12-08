# PS-GB-SMC: Mathematical Formulation, Proofs, and Complexity Analysis

> **Method Name:** Prequential Scoring-Rule Generalized Bayesian Sequential Monte Carlo (`PS-GB-SMC`)  
> **Scope:** Standalone Bayesian state-space filtering under potential observation model misspecification, preserving `M2_asg_nis_dz` and `G0–G12` untouched.

---

## 1. Problem Formulation

Consider a continuous-state discrete-time partially observable state-space model with latent state $s_t \in \mathbb{R}^{d_s}$, control action $a_{t-1} \in \mathcal{A}$, and observation $y_t \in \mathbb{R}^D$:
$$
s_0 \sim p(s_0), \qquad s_t \mid (s_{t-1}, a_{t-1}) \sim p(s_t \mid s_{t-1}, a_{t-1}), \qquad y_t \mid s_t \sim p_{\text{nom}}(y_t \mid s_t).
$$
We focus on heteroscedastic diagonal-Gaussian nominal emission models common in active perception (`LightDark2D`, `Triangulation`):
$$
p_{\text{nom}}(y_t \mid s_t) = \prod_{d=1}^D \mathcal{N}\!\big(y_{t,d};\, \mu_d(s_t),\, \sigma_d(s_t)^2\big).
$$
Under misspecification, the true data-generating distribution $p^*(y_t \mid s_t)$ may exhibit heavy tails (e.g., Student-$t$), scale inflation ($\sigma_d^* > \sigma_d$), transient bursts, or outliers.

---

## 2. Failure Mechanism of Fixed-$\beta$ Generalized Bayes (`Beta-SMC`)

In `Boustati2020_BetaSMC`, standard Bayes is replaced by a $\beta$-divergence generalized Bayes update ($\beta > 0$):
$$
\ell_\beta(y_t; s_t) = \frac{1}{\beta}\, p_{\text{nom}}(y_t \mid s_t)^\beta - \frac{1}{1+\beta} \int_{\mathbb{R}^D} p_{\text{nom}}(y \mid s_t)^{1+\beta}\,\mathrm{d}y.
$$
For the heteroscedastic diagonal Gaussian $p_{\text{nom}}(\cdot \mid s_t)$, the normalizing integral evaluates in closed form to:
$$
I_\beta(s_t) := \int_{\mathbb{R}^D} p_{\text{nom}}(y \mid s_t)^{1+\beta}\,\mathrm{d}y
= (2\pi)^{-\beta D / 2} (1+\beta)^{-D/2} \prod_{d=1}^D \sigma_d(s_t)^{-\beta}.
$$
**Why fixed $\beta > 0$ degrades clean active sensing:**
1. The term $-\frac{1}{1+\beta} I_\beta(s_t)$ enters with a **negative sign** and grows in magnitude as $\sigma_d(s_t) \to 0$ (informative low-noise regions such as the light strip in `LightDark2D`).
2. Even when $y_t \sim p_{\text{nom}}(\cdot \mid s_t^*)$ is completely clean, particles in low-noise regions that are not exact matches to $y_t$ receive a strong $-\sigma_d(s_t)^{-\beta}$ penalty, biasing the posterior away from informative states and degrading clean `LightDark2D` policy return (`-13.79` vs `-11.57` for standard Bayes in `G12`).
3. Furthermore, as shown by `Lee2025_LearningRate` (`arXiv:2506.12532`, Sec. 2), $\ell_\beta$ is an unnormalized Bregman/power loss and **cannot be evaluated in-sample on $y_t$** to infer $\beta_t$ without collapsing toward trivial extremes.

---

## 3. Joint Bayesian Model & `PS-GB-SMC` Algorithm

### 3.1 Prior, Likelihood/Loss, and Joint Posterior
Introduce a discrete divergence-order latent variable $\beta_t \in \mathcal{B} = \{\beta_1, \beta_2, \dots, \beta_K\}$ with $\beta_1 = 0$ (exact standard Bayes) and $0 < \beta_2 < \dots < \beta_K$:
- **Initial Prior:** $q_0(k) = P(\beta_0 = \beta_k)$ (e.g., $q_0(1) = 0.7$, uniform over $k > 1$).
- **Markov Regime Prior:** $P(\beta_t = \beta_k \mid \beta_{t-1} = \beta_j) = \Pi_{jk}$, where $\Pi_{jj} = 1 - \epsilon$ and $\Pi_{jk} = \epsilon / (K-1)$ for $j \neq k$ ($\epsilon \in (0, 1)$).
- **Target Joint Posterior:** $p(s_t, \beta_t = \beta_k \mid y_{1:t}, a_{1:t-1}) = q_t(k)\, p_k(s_t \mid y_{1:t}, a_{1:t-1})$.

Each branch $k \in \{1, \dots, K\}$ maintains $M$ weighted particles $\{(s_t^{(i,k)}, w_t^{(i,k)})\}_{i=1}^M$.

### 3.2 Step-by-Step Sequential Update at Time $t$

1. **Transition & Causal 1-Step-Ahead Predictive Mixture (Out-of-Sample w.r.t. $y_t$):**
   For each branch $k$, sample $s_t^{(i,k)} \sim p(s_t \mid s_{t-1}^{(i,k)}, a_{t-1})$ with prior weights $\tilde{w}_t^{(i,k)} = w_{t-1}^{(i,k)}$. This induces the causal predictive observation mixture:
   $$
   \hat{p}_t^{(k)}(y \mid y_{1:t-1}, a_{1:t-1}) = \sum_{i=1}^M \tilde{w}_t^{(i,k)}\, \mathcal{N}\!\big(y;\, \mu(s_t^{(i,k)}),\, \Sigma(s_t^{(i,k)})\big).
   $$

2. **Prequential Scoring-Rule Gibbs Update for $q_t(\beta_t \mid y_{1:t})$:**
   Evaluate a **bounded strictly proper scoring rule** $S(\hat{p}_t^{(k)}, y_t)$ (positively oriented as a loss: lower is better) on the causal predictive mixture $\hat{p}_t^{(k)}$ against the realized observation $y_t$. Propagate the Markov prior and update:
   $$
   \tilde{q}_t(k) = \sum_{j=1}^K \Pi_{jk}\, q_{t-1}(j), \qquad
   q_t(k) = \frac{\tilde{q}_t(k)\, \exp\!\big(-\eta_{\text{score}}\, S(\hat{p}_t^{(k)}, y_t)\big)}{\sum_{m=1}^K \tilde{q}_t(m)\, \exp\!\big(-\eta_{\text{score}}\, S(\hat{p}_t^{(m)}, y_t)\big)},
   $$
   where $\eta_{\text{score}} > 0$ is the Gibbs learning rate. Because $\hat{p}_t^{(k)}$ depends only on $y_{1:t-1}$, $y_t$ is strictly out-of-sample, avoiding the in-sample collapse of unnormalized $\beta$-losses (`Lee2025_LearningRate`).

3. **Closed-Form Dimension-Wise CRPS (Zero Monte Carlo Variance):**
   Using the Gaussian-mixture CRPS identity (`Gneiting2007_ProperScoring`), for each observation dimension $d \in \{1, \dots, D\}$:
   $$
   \mathrm{CRPS}\!\left(\sum_{i=1}^M w_i \mathcal{N}(\mu_i, \sigma_i^2),\, y_d\right)
   = \sum_{i=1}^M w_i\, A(y_d - \mu_i, \sigma_i^2)
   - \frac{1}{2} \sum_{i=1}^M \sum_{j=1}^M w_i w_j\, A(\mu_i - \mu_j, \sigma_i^2 + \sigma_j^2),
   $$
   where $A(\mu, v) = \mu\big(2\Phi(\mu / \sqrt{v}) - 1\big) + 2\sqrt{v}\,\phi(\mu / \sqrt{v})$, and $S_{\mathrm{CRPS}}(\hat{p}_t^{(k)}, y_t) = \sum_{d=1}^D \mathrm{CRPS}_d(\hat{p}_t^{(k)}, y_{t,d})$.
   *(Alternatively, for coupled multivariate correlations, the Energy Score $\mathrm{ES}_1(P, y) = \mathbb{E}_P\|X-y\|_2 - \frac{1}{2}\mathbb{E}_{P\otimes P}\|X-X'\|_2$ can be used.)*

4. **Within-Branch $\beta$-Divergence Particle Weight Update:**
   For $k = 1$ ($\beta_1 = 0$, exact Bayes):
   $$
   \log w_t^{(i,1)} = \log \tilde{w}_t^{(i,1)} + \log p_{\text{nom}}(y_t \mid s_t^{(i,1)}) + \text{const}.
   $$
   For $k > 1$ ($\beta_k > 0$):
   $$
   \log w_t^{(i,k)} = \log \tilde{w}_t^{(i,k)} + \frac{1}{\beta_k} p_{\text{nom}}(y_t \mid s_t^{(i,k)})^{\beta_k} - \frac{1}{1+\beta_k} I_{\beta_k}(s_t^{(i,k)}) + \text{const}.
   $$
   Normalize $w_t^{(i,k)}$ within each branch and apply systematic resampling when $\mathrm{ESS}_k < \tau_{\text{ESS}} M$.

5. **Bayesian Model Averaged (BMA) Posterior & Uncertainty Outputs:**
   $$
   \hat{p}(s_t \mid y_{1:t}) = \sum_{k=1}^K q_t(k) \sum_{i=1}^M w_t^{(i,k)}\, \delta_{s_t^{(i,k)}}(s_t), \qquad
   \mathbb{E}[\beta_t \mid y_{1:t}] = \sum_{k=1}^K q_t(k)\, \beta_k.
   $$

---

## 4. Theoretical Properties (Proofs)

### Proposition 1 (Exact Bayes Limit as $\beta \to 0^+$)
For any fixed $(y_t, s_t)$ with $\sigma_d(s_t) > 0$,
$$
\lim_{\beta \to 0^+} \left[\ell_\beta(y_t; s_t) - \left(\frac{1}{\beta} - 1\right)\right] = \log p_{\text{nom}}(y_t \mid s_t).
$$
*Proof:* Expanding $p_{\text{nom}}(y_t \mid s_t)^\beta = 1 + \beta \log p_{\text{nom}}(y_t \mid s_t) + O(\beta^2)$ gives $\frac{1}{\beta} p_{\text{nom}}^\beta = \frac{1}{\beta} + \log p_{\text{nom}} + O(\beta)$. Similarly, $I_\beta(s_t) = \int p_{\text{nom}}(y \mid s_t) (1 + \beta \log p_{\text{nom}}(y \mid s_t) + O(\beta^2))\,\mathrm{d}y = 1 + O(\beta)$, so $-\frac{1}{1+\beta} I_\beta(s_t) = -1 + O(\beta)$. Since $\frac{1}{\beta} - 1$ is independent of $s_t$, it cancels upon particle weight normalization. $\square$

### Proposition 2 (Exact Bayes Recovery under Clean Regime Concentration)
Whenever $q_t(1) \to 1$ (since $\beta_1 = 0$), the BMA state posterior $\hat{p}(s_t \mid y_{1:t})$ converges in total variation to the exact standard Bayesian SMC posterior $\sum_{i=1}^M w_t^{(i,1)} \delta_{s_t^{(i,1)}}$. $\square$

### Proposition 3 (Clean-Data Fisher Consistency of the Scoring Update)
Suppose observations are generated from the nominal model $Y_t \sim p_{\text{nom}}(\cdot \mid s_t^*)$, and branch $k=1$ ($\beta_1 = 0$) tracks the true filtering predictive distribution $\hat{p}_t^{(1)} = p_{\text{Bayes}}(Y_t \mid y_{1:t-1})$ while branch $k > 1$ ($\beta_k > 0$) produces a distinct predictive distribution $\hat{p}_t^{(k)} \neq \hat{p}_t^{(1)}$. Because $S_{\mathrm{CRPS}}$ (and $\mathrm{ES}_1$) is **strictly proper** (`Gneiting2007_ProperScoring`, Sec. 4–5):
$$
\mathbb{E}_{Y_t \sim \hat{p}_t^{(1)}}\!\big[S(\hat{p}_t^{(1)}, Y_t)\big] < \mathbb{E}_{Y_t \sim \hat{p}_t^{(1)}}\!\big[S(\hat{p}_t^{(k)}, Y_t)\big] \qquad \forall\, k > 1.
$$
Thus, in expectation, the prequential log-ratio $\log \frac{\exp(-\eta_{\text{score}} S(\hat{p}_t^{(1)}, Y_t))}{\exp(-\eta_{\text{score}} S(\hat{p}_t^{(k)}, Y_t))} > 0$ strictly favors $\beta_1 = 0$ on well-specified data without any heuristic threshold or NIS deadzone. $\square$

### Proposition 4 (Bounded Single-Outlier Score Sensitivity)
For any two predictive distributions $P_k, P_j$ with finite first moments $\mathbb{E}_{P_k}\|X\|_1 < \infty, \mathbb{E}_{P_j}\|X'\|_1 < \infty$:
$$
\sup_{y \in \mathbb{R}^D} \big|S_{\mathrm{CRPS}}(P_k, y) - S_{\mathrm{CRPS}}(P_j, y)\big|
\le \sum_{d=1}^D \Big(\mathbb{E}_{P_k}|X_d| + \mathbb{E}_{P_j}|X'_d| + \frac{1}{2}\mathbb{E}|X_{k,d} - \tilde{X}_{k,d}| + \frac{1}{2}\mathbb{E}|X_{j,d} - \tilde{X}_{j,d}|\Big) < \infty.
$$
*Proof:* Recall $\mathrm{CRPS}(F_d, y_d) = \mathbb{E}_{F_d}|X_d - y_d| - \frac{1}{2}\mathbb{E}|X_d - \tilde{X}_d|$. For any $y_d \in \mathbb{R}$, by the triangle inequality, $\big|\mathbb{E}_{P_{k,d}}|X_d - y_d| - \mathbb{E}_{P_{j,d}}|X'_d - y_d|\big| = \big|\mathbb{E}_{P_{k,d}}[|X_d - y_d| - |y_d|] - \mathbb{E}_{P_{j,d}}[|X'_d - y_d| - |y_d|]\big| \le \mathbb{E}_{P_{k,d}}|X_d| + \mathbb{E}_{P_{j,d}}|X'_d|$. Summing over $d=1,\dots,D$ yields the uniform bound independent of $y$. (The identical proof holds for $\mathrm{ES}_1$ using $\|\cdot\|_2$.) By contrast, logarithmic score differences $|-\log p_k(y) + \log p_j(y)|$ can grow as $O(\|y\|_2^2)$ under unequal predictive variances. $\square$

---

## 5. Computational Complexity & Honest Failure Modes

- **Complexity per step:** $O(K M D)$ for particle propagation and $\beta$-divergence weights, plus $O(K M^2 D)$ for exact Gaussian-mixture CRPS (or $O(K L^2 D)$ with $L \le M$ stratified predictive samples). For $K=4, M=128, D=2$, this is $\approx 1.3 \times 10^5$ scalar ops/step (sub-millisecond in NumPy/JAX).
- **Honest Failure Mode — 1-Step Impulse Delay:** Because $q_t$ is updated using the *causal* predictive mixture $\hat{p}_t^{(k)}$ **before** observing $y_t$'s effect on the state posterior, an isolated single-step extreme outlier at step $t$ cannot prevent branch $k=1$ ($\beta_1=0$) from collapsing at step $t$ itself; the mismatch is detected at step $t+1$ when $y_{t+1}$ disagrees with branch $1$'s biased state estimate. Persistent misspecification (heavy tails, scale inflation, burst, drift) is detected continuously over consecutive steps.
