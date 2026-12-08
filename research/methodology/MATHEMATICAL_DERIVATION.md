# Mathematical Derivation & Theoretical Analysis (`M2_asg_nis_dz`)

Last updated: 2026-12-08 (Synchronized with `src/filters/asg_filter.py` and `G12` implementation)

## 1. Causal State-Space Formulation & Predictive Belief
Consider a continuous POMDP with latent state $s_t \in \mathbb{R}^{d_s}$, action $a_t \in \mathbb{R}^{d_a}$, observation $y_t \in \mathbb{R}^D$, transition kernel $T(s_t \mid s_{t-1}, a_{t-1})$, and diagonal Gaussian nominal observation model:
$$p(y_t \mid s_t) = \mathcal{N}\big(y_t;\, \mu(s_t),\, R(s_t)\big), \qquad R(s_t) = \operatorname{diag}\big(\sigma_1^2(s_t), \dots, \sigma_D^2(s_t)\big), \quad \sigma_d(s_t) > 0.$$
At step $t$, after systematic resampling and propagation of $M$ particles from $t-1$, the **causal predictive belief** (prior to assimilating $y_t$) is:
$$\hat{p}_t(s_t) = \sum_{i=1}^M w_{t-1}^{(i)} \, \delta_{\tilde{s}_t^{(i)}}(s_t), \qquad \tilde{s}_t^{(i)} \sim T(\cdot \mid s_{t-1}^{(i)}, a_{t-1}).$$

Let $\mu_i = \mu(\tilde{s}_t^{(i)})$ and $\sigma_i = \sigma(\tilde{s}_t^{(i)})$. Using prior weights $w_{t-1}^{(i)}$, the predictive mean and total predictive variance (by the Law of Total Variance) are:
$$\hat{\mu}_t = \sum_{i=1}^M w_{t-1}^{(i)} \mu_i, \qquad \hat{V}_{t,d} = \underbrace{\sum_{i=1}^M w_{t-1}^{(i)} \sigma_{i,d}^2}_{\bar{\sigma}_{t,d}^2 \text{ (aleatoric)}} + \underbrace{\sum_{i=1}^M w_{t-1}^{(i)} (\mu_{i,d} - \hat{\mu}_{t,d})^2}_{v_{t,d}^{\text{state}} \text{ (state dispersion)}} + \epsilon,$$
with $\epsilon = 10^{-8}$. The causal Normalized Predictive Innovation (NIS) statistic is:
$$z_t^2 = \frac{1}{D} \sum_{d=1}^D \frac{(y_{t,d} - \hat{\mu}_{t,d})^2}{\hat{V}_{t,d}}.$$

## 2. Locked `M2_asg_nis_dz` Update Equations
1. **Asymmetric Slow Scale Tracker** ($\hat{s}_0 = 1.0$, $\gamma_{\text{up}} = 0.20$, $\gamma_{\text{down}} = 0.50$, $C = 25.0$):
   $$\tilde{z}_t^2 = \operatorname{clip}(z_t^2,\, 1.0,\, C), \qquad \hat{s}_t = \begin{cases}
   (1 - \gamma_{\text{up}})\,\hat{s}_{t-1} + \gamma_{\text{up}}\,\tilde{z}_t^2, & z_t^2 > \hat{s}_{t-1}, \\
   (1 - \gamma_{\text{down}})\,\hat{s}_{t-1} + \gamma_{\text{down}}\,\tilde{z}_t^2, & z_t^2 \le \hat{s}_{t-1}.
   \end{cases}$$
2. **Fast Gate & Deadzone-Gated Slow Scale** ($\tau_{\text{fast}} = 3.0$, $\tau_{\text{slow}} = 1.8$, $\alpha_{\min} = 0.05$):
   $$\alpha_t^{\text{fast}} = \operatorname{clip}\left(\frac{\tau_{\text{fast}}}{\max(z_t^2, 10^{-6})},\, \alpha_{\min},\, 1.0\right), \qquad \alpha_t^{\text{slow}} = \begin{cases}
   1.0, & \hat{s}_t \le \tau_{\text{slow}}, \\
   \operatorname{clip}\left(\frac{1.0}{\hat{s}_t},\, \alpha_{\min},\, 1.0\right), & \hat{s}_t > \tau_{\text{slow}},
   \end{cases}$$
   $$\alpha_t = \min\big(\alpha_t^{\text{fast}},\, \alpha_t^{\text{slow}}\big).$$
3. **Particle Weight Update** ($\ell_{\text{quad}}(y_t, s) = \frac{1}{2}\sum_{d=1}^D ((y_{t,d}-\mu_d(s))/\sigma_d(s))^2$, $\ell_{\text{det}}(s) = \sum_{d=1}^D \log\sigma_d(s)$):
   $$\log \tilde{w}_t^{(i)} = \log w_{t-1}^{(i)} - \alpha_t \, \ell_{\text{quad}}(y_t, \tilde{s}_t^{(i)}) - \ell_{\text{det}}(\tilde{s}_t^{(i)}), \qquad w_t^{(i)} = \frac{\tilde{w}_t^{(i)}}{\sum_{j=1}^M \tilde{w}_t^{(j)}}.$$

---

## 3. Theoretical Propositions & Proofs

### Proposition 1 (Exact Nominal Bayes Recovery & Algebraic Equivalence to Covariance Inflation)
*(a) Exact Recovery:* `M2_asg_nis_dz` yields identical posterior particle weights to standard Bayesian filtering ($w_t^{(i)} = w_t^{(i),\text{Bayes}}$ for all $i=1,\dots,M$) if and only if:
$$z_t^2 \le \tau_{\text{fast}} \quad \text{and} \quad \hat{s}_t \le \tau_{\text{slow}}.$$
*(b) Covariance-Inflation Equivalence:* For any $\alpha_t \in [\alpha_{\min}, 1]$, the `M2_asg_nis_dz` posterior weights are algebraically identical to standard Bayesian updating under scalar-inflated observation covariance $R_t(s) = R(s)/\alpha_t$.

**Proof.**
*(a)* Since $\alpha_t = \min(\alpha_t^{\text{fast}}, \alpha_t^{\text{slow}})$ and both factors lie in $[\alpha_{\min}, 1]$, we have $\alpha_t = 1$ iff $\alpha_t^{\text{fast}} = 1$ (i.e., $z_t^2 \le \tau_{\text{fast}}$) and $\alpha_t^{\text{slow}} = 1$ (i.e., $\hat{s}_t \le \tau_{\text{slow}}$). Setting $\alpha_t = 1$ recovers $\log \tilde{w}_t^{(i)} = \log w_{t-1}^{(i)} + \log p(y_t \mid \tilde{s}_t^{(i)}) + \frac{D}{2}\log(2\pi)$, whose softmax normalization equals $w_t^{(i),\text{Bayes}}$.  
*(b)* Under $R_t(s) = R(s)/\alpha_t$, each std scales to $\sigma_d(s)/\sqrt{\alpha_t}$, giving log-likelihood $-\alpha_t \ell_{\text{quad}}(y_t, s) - \ell_{\text{det}}(s) + \frac{D}{2}\log\alpha_t - \frac{D}{2}\log(2\pi)$. Both constant terms $\frac{D}{2}\log\alpha_t$ and $-\frac{D}{2}\log(2\pi)$ are independent of particle index $i$ and cancel identically in softmax normalization. $\square$

---

### Proposition 2 (ESS Normalization Invariance & Blindness to Uniform Likelihood Shifts)
Let $\operatorname{ESS}(w_t) = \big(\sum_{i=1}^M (w_t^{(i)})^2\big)^{-1}$. If an observation misspecification shifts every particle's log-likelihood by a particle-independent constant $c_t \in \mathbb{R}$ (i.e., $\log p_{\text{corrupt}}(y_t \mid \tilde{s}_t^{(i)}) = \log p_{\text{nom}}(y_t \mid \tilde{s}_t^{(i)}) + c_t$), then $w_t^{(i)}$ and $\operatorname{ESS}(w_t)$ remain **strictly invariant**, regardless of how large $|c_t|$ is.

**Proof.**
Because $w_t^{(i)} = \frac{w_{t-1}^{(i)} \exp(\ell_i + c_t)}{\sum_{j=1}^M w_{t-1}^{(j)} \exp(\ell_j + c_t)} = \frac{w_{t-1}^{(i)} \exp(\ell_i)}{\sum_{j=1}^M w_{t-1}^{(j)} \exp(\ell_j)}$, the additive constant $c_t$ cancels identically before $\operatorname{ESS}(w_t)$ is computed. Consequently, $\operatorname{ESS}$ measures **only relative weight dispersion across particles**, not absolute predictive model fit against $y_t$. $\square$

---

### Proposition 3 (Predictive NIS Expectation & Epistemic Dilution under Scale Mismatch)
Assume the predictive belief $\hat{p}_t(s_t)$ matches the true prior state distribution at step $t$, with finite predictive moments $\hat{\mu}_t, \hat{V}_t$. Suppose observations are generated under a true sensor scale multiplier $c > 0$: $y_t \mid s_t \sim \mathcal{N}(\mu(s_t),\, c^2 \operatorname{diag}(\sigma^2(s_t)))$. Define the per-dimension aleatoric variance fraction $\rho_{t,d} = \frac{\bar{\sigma}_{t,d}^2}{\hat{V}_{t,d}} \in (0, 1)$ and mean fraction $\bar{\rho}_t = \frac{1}{D}\sum_{d=1}^D \rho_{t,d}$. Then:
$$\mathbb{E}\big[z_t^2\big] = \frac{1}{D}\sum_{d=1}^D \frac{\hat{V}_{t,d} - \epsilon + (c^2 - 1)\bar{\sigma}_{t,d}^2}{\hat{V}_{t,d}} = 1 + (c^2 - 1)\bar{\rho}_t - \frac{\epsilon}{D}\sum_{d=1}^D \frac{1}{\hat{V}_{t,d}}.$$
In particular, when $\epsilon \to 0$:
1. Under the **nominal model** ($c = 1$), $\mathbb{E}[z_t^2] = 1$ regardless of particle dispersion $v_{t,d}^{\text{state}}$.
2. Under **scale mismatch** ($c > 1$), $\mathbb{E}[z_t^2] = 1 + (c^2 - 1)\bar{\rho}_t < c^2$ whenever state dispersion $v_{t,d}^{\text{state}} > 0$ (**Epistemic Dilution**).

**Proof.**
By the Law of Total Variance over $(s_t, y_t)$ with $s_t \sim \hat{p}_t$:
$$\mathbb{E}[(y_{t,d} - \hat{\mu}_{t,d})^2] = \mathbb{E}\big[\operatorname{Var}(y_{t,d} \mid s_t)\big] + \operatorname{Var}\big(\mathbb{E}[y_{t,d} \mid s_t]\big) = c^2 \bar{\sigma}_{t,d}^2 + v_{t,d}^{\text{state}} = (\hat{V}_{t,d} - \epsilon) + (c^2 - 1)\bar{\sigma}_{t,d}^2.$$
Dividing by $\hat{V}_{t,d}$ and averaging over $d=1,\dots,D$ yields the exact identity. Since $\bar{\sigma}_{t,d}^2 > 0$ and $v_{t,d}^{\text{state}} > 0$, we have $\rho_{t,d} < 1$, so $1 + (c^2 - 1)\bar{\rho}_t < c^2$ for all $c > 1$. $\square$

*Implication:* Proposition 3 explains both why `M2` preserves nominal calibration ($\mathbb{E}[z_t^2] \approx 1$) and why `M2` under-estimates severe persistent scale mismatch $c^2$ (e.g., $3^2=9$) whenever state dispersion $v_t^{\text{state}}$ is non-negligible.

---

### Proposition 4 (Covariance Scaling vs. Full Likelihood Tempering under Heteroscedasticity)
Let $w_t^{\text{cov}}$ denote particle weights from scalar covariance scaling ($\alpha_t \ell_{\text{quad}} + \ell_{\text{det}}$) and $w_t^{\text{full}}$ denote weights from full likelihood tempering ($\alpha_t (\ell_{\text{quad}} + \ell_{\text{det}})$). For any particle pair $(i, j)$:
$$\log\frac{w_t^{(i),\text{cov}}}{w_t^{(j),\text{cov}}} - \log\frac{w_t^{(i),\text{full}}}{w_t^{(j),\text{full}}} = -(1 - \alpha_t) \log\frac{\prod_{d=1}^D \sigma_d(\tilde{s}_t^{(i)})}{\prod_{d=1}^D \sigma_d(\tilde{s}_t^{(j)})}.$$
Consequently:
1. For **homoscedastic** observation models ($\sigma_d(s) \equiv \sigma_d$ constant over $s$), the two updates produce **identical** normalized weights for all $\alpha_t$.
2. For **heteroscedastic** active-perception models ($\sigma_d(s)$ varies with $s$) and $\alpha_t < 1$, full likelihood tempering attenuates the exact Bayes log-determinant preference for low-noise states ($\sigma(\tilde{s}^{(i)}) < \sigma(\tilde{s}^{(j)})$) by factor $\alpha_t$, whereas covariance scaling preserves the full log-determinant ratio.

**Proof.**
Subtracting the two log-odds expressions cancels $\log(w_{t-1}^{(i)}/w_{t-1}^{(j)}) - \alpha_t(\ell_{\text{quad}}(i)-\ell_{\text{quad}}(j))$ identically, leaving $-(1 - \alpha_t)(\ell_{\text{det}}(\tilde{s}_t^{(i)}) - \ell_{\text{det}}(\tilde{s}_t^{(j)}))$. $\square$

---

### Proposition 5 (Asymmetric Recovery Rate & Tail-Influence Boundary)
*(a) Recovery Time Bound:* Suppose the slow tracker satisfies $\hat{s}_{t_0} \in [1, C]$ after a transient shock, and subsequent observations satisfy $z_t^2 \le \hat{s}_{t-1}$ with $\tilde{z}_t^2 = 1$ for $t > t_0$. Then for all $k \ge 0$:
$$\hat{s}_{t_0 + k} - 1 = (1 - \gamma_{\text{down}})^k (\hat{s}_{t_0} - 1) \le (1 - \gamma_{\text{down}})^k (C - 1).$$
With locked parameters ($\gamma_{\text{down}} = 0.50, C = 25.0, \tau_{\text{slow}} = 1.8$), the tracker returns inside the clean deadzone ($\hat{s}_{t_0+k} \le 1.8$) within at most $k = \lceil \log(0.8/24) / \log(0.5) \rceil = 5$ steps (versus $16$ steps if $\gamma_{\text{down}} = \gamma_{\text{up}} = 0.20$).

*(b) Tail-Influence Boundary (Honest Limitation):* Because `M2_asg_nis_dz` clamps $\alpha_t \ge \alpha_{\min} = 0.05 > 0$, the effective quadratic penalty for extreme outliers grows as $\frac{\alpha_{\min}}{2}\|R_i^{-1/2}(y_t - \mu_i)\|_2^2 \to \infty$ as $\|y_t\|_2 \to \infty$. Thus, unlike unbounded-suppression `WoLF` with $\alpha_{\min} = 0$ (`DuranMartin2024`, Theorem 3.2), `M2_asg_nis_dz` achieves **20× variance-inflation damping** ($\alpha_{\min}^{-1}=20$) in the asymptotic tail rather than strictly bounded $\sup_{y_t} \operatorname{PIF}(y_t) < \infty$.

**Proof.**
*(a)* Direct induction on $\hat{s}_{t+1} - 1 = (1 - \gamma_{\text{down}})(\hat{s}_t - 1)$ when $\tilde{z}_{t+1}^2 = 1$. Setting $(0.5)^k \cdot 24 \le 0.8 \iff 2^k \ge 30$ gives $k = 5$.  
*(b)* For $\|y_t\|_2$ large enough that $\tau_{\text{fast}}/z_t^2 \le \alpha_{\min}$, $\alpha_t \equiv \alpha_{\min} > 0$, reducing `M2` to a fixed-tempered Gaussian update with variance $R/\alpha_{\min}$, whose KL Posterior Influence Function grows quadratically in $\|y_t\|_2$. $\square$

---

### Proposition 6 (Epistemic-Compensated Scale Estimator — Candidate Theoretical Extension)
By Proposition 3, under scale mismatch $c > 1$ with $\bar{\rho}_t > 0$ and $\epsilon \ll \hat{V}_{t,d}$, the bias-corrected scale estimator:
$$\hat{c}_t^2 = 1 + \frac{z_t^2 - 1}{\max(\bar{\rho}_t, \rho_{\min})}$$
satisfies $\mathbb{E}[\hat{c}_t^2] = c^2$ whenever $\bar{\rho}_t \ge \rho_{\min}$ and $\epsilon \to 0$.

*(Note: $\hat{c}_t^2$ is derived here as a mathematically motivated future extension to address `M2`'s under-estimation on persistent `scale_mismatch_3x/4x`; it is **not** part of the locked `G0–G12` `M2_asg_nis_dz` method.)*
