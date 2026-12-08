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
*(a) Sufficient Recovery Condition:* `M2_asg_nis_dz` attains learning rate $\alpha_t = 1$ if and only if:
$$z_t^2 \le \tau_{\text{fast}} \quad \text{and} \quad \hat{s}_t \le \tau_{\text{slow}},$$
and $\alpha_t = 1$ is **sufficient** to recover identical posterior particle weights to standard Bayesian filtering ($w_t^{(i)} = w_t^{(i),\text{Bayes}}$ for all $i=1,\dots,M$). *(Note: equality can also hold trivially on degenerate particle sets where $\ell_{\text{quad}}(y_t, \tilde{s}_t^{(i)})$ is constant across all $i$, so the condition is necessary and sufficient for $\alpha_t = 1$, and sufficient for $w_t = w_t^{\text{Bayes}}$.)*
*(b) Covariance-Inflation Equivalence:* For any $\alpha_t \in [\alpha_{\min}, 1]$, the `M2_asg_nis_dz` posterior weights are algebraically identical to standard Bayesian updating under scalar-inflated observation covariance $R_t(s) = R(s)/\alpha_t$.

**Proof.**
*(a)* Since $\alpha_t = \min(\alpha_t^{\text{fast}}, \alpha_t^{\text{slow}})$ and both factors lie in $[\alpha_{\min}, 1]$, $\alpha_t = 1$ holds iff $\alpha_t^{\text{fast}} = 1$ ($z_t^2 \le \tau_{\text{fast}}$) and $\alpha_t^{\text{slow}} = 1$ ($\hat{s}_t \le \tau_{\text{slow}}$). When $\alpha_t = 1$, $\log \tilde{w}_t^{(i)} = \log w_{t-1}^{(i)} + \log p(y_t \mid \tilde{s}_t^{(i)}) + \frac{D}{2}\log(2\pi)$, whose softmax normalization equals $w_t^{(i),\text{Bayes}}$.  
*(b)* Under $R_t(s) = R(s)/\alpha_t$, each std scales to $\sigma_d(s)/\sqrt{\alpha_t}$, giving log-likelihood $-\alpha_t \ell_{\text{quad}}(y_t, s) - \ell_{\text{det}}(s) + \frac{D}{2}\log\alpha_t - \frac{D}{2}\log(2\pi)$. Both constant terms cancel identically in softmax normalization. $\square$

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

*(b) Tail-Influence Boundary (Finite-Particle SMC vs. Continuous Gaussian Posterior):* Because `M2_asg_nis_dz` clamps $\alpha_t \ge \alpha_{\min} = 0.05 > 0$, for sufficiently large $\|y_t\|_2$ where $\tau_{\text{fast}}/z_t^2 \le \alpha_{\min}$, `M2` reduces to a fixed-tempered update with effective variance $R(s)/\alpha_{\min}$ ($20\times$ damping).
- On a **continuous** state space with Gaussian prior/likelihood, the KL Posterior Influence Function $\operatorname{KL}(p(s|y^c) \| p(s|y))$ grows quadratically in $\|y^c\|_2$ because $\alpha_{\min} > 0$, unlike `WoLF` with $\alpha_{\min} = 0$ (`DuranMartin2024`, Theorem 3.2).
- On a **finite-support SMC** particle set $\{\tilde{s}_t^{(i)}\}_{i=1}^M$, softmax normalization concentrates on the nearest particle(s) as $\|y^c\|_2 \to \infty$, so the discrete $\operatorname{KL}(w(y^c) \| w(y))$ is trivially bounded by $\log(1/\min_j w(y)_j) < \infty$, while the **log-likelihood ratio slope** remains proportional to $\alpha_{\min} = 0.05$ rather than decaying to $0$.

**Proof.**
*(a)* Direct induction on $\hat{s}_{t+1} - 1 = (1 - \gamma_{\text{down}})(\hat{s}_t - 1)$ when $\tilde{z}_{t+1}^2 = 1$. Setting $(0.5)^k \cdot 24 \le 0.8 \iff 2^k \ge 30$ gives $k = 5$.  
*(b)* For $\|y_t\|_2$ large enough that $\tau_{\text{fast}}/z_t^2 \le \alpha_{\min}$, $\alpha_t \equiv \alpha_{\min} > 0$. On continuous Gaussian posteriors, the posterior mean shifts linearly with $\alpha_{\min} K_t y^c$, yielding quadratic KL growth; on finite discrete support, weights saturate onto $\arg\min_i \|R_i^{-1/2}(y^c - \mu_i)\|_2$, bounding discrete KL by $-\log \min_j w(y)_j$. $\square$

---

### Proposition 6 (Epistemic-Compensated Scale Estimator, Literature Equivalence & Failure Analysis)
By Proposition 3, under scale mismatch $c > 1$ with $\bar{\rho}_t > 0$ and $\epsilon \to 0$, the bias-corrected scale estimator:
$$\hat{c}_t^2 = 1 + \frac{z_t^2 - 1}{\bar{\rho}_t}$$
satisfies $\mathbb{E}[\hat{c}_t^2] = c^2$.

**Literature Equivalence (`Mohamed1999`, `Akhlaghi2017` Eq. 9):**
For $D=1$ ($\epsilon = 0$), substituting $\bar{\rho}_t = \bar{\sigma}_t^2 / \hat{V}_t$ and $z_t^2 = (y_t - \hat{\mu}_t)^2 / \hat{V}_t$ into Proposition 6 gives:
$$\hat{c}_t^2 = \frac{(y_t - \hat{\mu}_t)^2 - v_t^{\text{state}}}{\bar{\sigma}_t^2},$$
which is the exact dimensionless scalar particle analog of classical innovation-based covariance matching $\hat{R}_k = \hat{C}_{v,k} - H_k P_k^- H_k^T$ (`Mohamed1999`; `Akhlaghi2017` Eq. 9). Unlike matrix $\hat{R}_k$ estimation (which assumes homoscedastic $R_k$), $\hat{c}_t^2$ scales state-dependent $R(s_t) = c^2 R_{\text{nom}}(s_t)$ by a dimensionless multiplier.

**Bias, Variance, Identifiability & Failure-Mode Analysis:**
1. **Variance Explosion ($\propto \bar{\rho}_t^{-2}$):** $\operatorname{Var}(\hat{c}_t^2) = \operatorname{Var}(z_t^2)/\bar{\rho}_t^2$. When state dispersion dominates ($v_t^{\text{state}} \gg \bar{\sigma}_t^2$, e.g. $\bar{\rho}_t = 0.05$), variance amplifies by $400\times$.
2. **Non-Positivity & Clamping Bias:** Whenever $z_t^2 < 1 - \bar{\rho}_t$ (frequent on nominal data), $\hat{c}_t^2 < 0$ (the exact positive-definiteness failure noted in `Akhlaghi2017`, Sec. III-1). Clamping $\tilde{c}_t^2 = \operatorname{clip}(\hat{c}_t^2, 1.0, C)$ creates an upward Jensen bias $\mathbb{E}[\tilde{c}_t^2] > 1$ on clean data ($c=1$), risking clean non-inferiority violations when $\bar{\rho}_t$ is small.
3. **Prior-Bias Amplification & Non-Identifiability:** If the predictive mean has bias $\delta_t = \mathbb{E}[y_t] - \hat{\mu}_t \ne 0$, then $\mathbb{E}[\hat{c}_t^2] = c^2 + \frac{1}{\bar{\rho}_t D}\sum_d \delta_{t,d}^2/\hat{V}_{t,d}$; single-step $y_t$ cannot distinguish scale mismatch $c > 1$, prior bias $\delta_t$, and impulse outliers.

---

## 4. Candidate Formulation: `M4_decision_aware` (Policy-Sensitivity & EIG-Modulated Tempering)

*(Investigated strictly under the Decision-Aware Research Track; `M2_asg_nis_dz` remains locked for coursework.)*

### 4.1 Causal Information & Decision-Relevant Signals
At step $t$, using only causal quantities available prior to updating ($w_{t-1}^{(i)}, \tilde{s}_t^{(i)}, y_t, \pi$):
1. **Expected Information Gain Proxy (EIG):**
   $$I_t^{\text{EIG}} = \frac{1}{2D}\sum_{d=1}^D \log\left(\frac{\hat{V}_{t,d}}{\bar{\sigma}_{t,d}^2 + \epsilon}\right) \ge 0.$$
2. **Downstream Action Sensitivity:** Let $\hat{b}_t = \sum_i w_{t-1}^{(i)} \tilde{s}_t^{(i)}$ and $b_t^{\text{Bayes}} = \sum_i w_t^{(i),\text{Bayes}} \tilde{s}_t^{(i)}$ be the prior and nominal-Bayes posterior particle means, with policy action displacement:
   $$\Delta a_t(y_t) = \|\pi(b_t^{\text{Bayes}}) - \pi(\hat{b}_t)\|_2.$$
3. **Bounded Decision-Relevance Factor:**
   $$\psi_t = \tanh\Big(\lambda_{\text{dec}} \cdot \min(I_t^{\text{EIG}}, 2.0) \cdot \min(\Delta a_t(y_t), 2.0)\Big) \in [0, 1).$$

### 4.2 Decision-Modulated Thresholds & Posterior Update
Using $\psi_t$ to modulate the clean recovery thresholds within bounded multipliers ($\kappa_{\text{fast}} = 0.50, \kappa_{\text{slow}} = 0.25$):
$$\tau_{\text{fast},t}^{\text{eff}} = \tau_{\text{fast}}(1 + \kappa_{\text{fast}}\psi_t) \in [3.0, 4.5], \qquad \tau_{\text{slow},t}^{\text{eff}} = \tau_{\text{slow}}(1 + \kappa_{\text{slow}}\psi_t) \in [1.8, 2.25],$$
followed by the same bounded `M2` covariance-scaling update ($\log \tilde{w}_t^{(i)} = \log w_{t-1}^{(i)} - \alpha_t \ell_{\text{quad}}(i) - \ell_{\text{det}}(i)$).

### 4.3 Distinction & Mathematical Limitations
- **Bayesian vs. Decision-Dependent Approximate Inference:** Unlike standard Bayes and `M2` (which are policy-agnostic), `M4_decision_aware` is a **decision-dependent approximate inference rule** (`LacosteJulien2011`, `Kusmierczyk2019`): its acceptance region $[\alpha_t = 1]$ expands iff $y_t$ carries both high expected information gain and high downstream action leverage.
- **Conditions Recovering Standard Bayes:** $z_t^2 \le \tau_{\text{fast},t}^{\text{eff}}$ and $\hat{s}_t \le \tau_{\text{slow},t}^{\text{eff}}$.
- **Complexity:** $O(M \cdot D + C_\pi)$, adding one policy evaluation on $b_t^{\text{Bayes}}$ per step.
- **Fundamental Non-Identifiability Failure Mode:** A large $\Delta a_t(y_t)$ can be caused by *either* (i) a genuine high-precision observation at the light strip *or* (ii) a moderate corrupted outlier ($z_t^2 \in [3.0, 4.5]$) pulling $b_t^{\text{Bayes}}$ away from $\hat{b}_t$. Thus, modulating $\tau$ by $\Delta a_t$ risks admitting moderate outliers when state dispersion is high.
