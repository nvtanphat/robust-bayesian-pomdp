# Mathematical Derivation — Final Locked Method (`M2_asg_nis_dz`) & Equivalence Analysis

Last updated: 2026-12-08 (Synchronized with `src/asg_filter.py` and G10/G11 implementation)

## 1. Causal State-Space Formulation & Predictive Belief
Consider a continuous POMDP with latent state $s_t \in \mathbb{R}^{d_s}$, action $a_t \in \mathbb{R}^{d_a}$, observation $y_t \in \mathbb{R}^D$, transition kernel $T(s_t \mid s_{t-1}, a_{t-1})$, and nominal observation model:
$$p(y_t \mid s_t) = \mathcal{N}\big(y_t;\, \mu(s_t),\, \operatorname{diag}(\sigma^2(s_t))\big).$$

At step $t$, after systematic resampling and propagation of $M$ particles from $t-1$, the **causal predictive belief** (strictly prior to assimilating $y_t$) is:
$$\hat{p}(s_t \mid y_{1:t-1}, a_{1:t-1}) = \sum_{i=1}^M w_{t-1}^{(i)} \, \delta_{\tilde{s}_t^{(i)}}(s_t), \qquad \tilde{s}_t^{(i)} \sim T(\cdot \mid s_{t-1}^{(i)}, a_{t-1}).$$

## 2. Law-of-Total-Variance Normalized Predictive Innovation (NIS)
Let $\mu_i = \mu(\tilde{s}_t^{(i)})$ and $\sigma_i = \sigma(\tilde{s}_t^{(i)})$. Using prior weights $w_{t-1}^{(i)}$, the predictive mean and total predictive variance (by the Law of Total Variance) are:
$$\hat{\mu}_t = \sum_{i=1}^M w_{t-1}^{(i)} \mu_i, \qquad \hat{V}_t = \underbrace{\sum_{i=1}^M w_{t-1}^{(i)} \sigma_i^2}_{\text{aleatoric obs. variance}} + \underbrace{\sum_{i=1}^M w_{t-1}^{(i)} (\mu_i - \hat{\mu}_t)^2}_{\text{epistemic state variance}} + \epsilon,$$
with $\epsilon = 10^{-8}$. The causal Normalized Predictive Innovation (NIS) statistic is:
$$z_t^2 = \frac{1}{D} \sum_{d=1}^D \frac{(y_{t,d} - \hat{\mu}_{t,d})^2}{\hat{V}_{t,d}}.$$
Under the well-specified model, $\mathbb{E}[z_t^2] = 1$ regardless of particle count $M$ or prior spread. (This directly resolves both the $M$-dependent shrinkage of $\min_i r_i$ observed in G8 and the diffuse-prior over-inflation of $\bar{r}_t$ observed in `B4_iae_scale`.)

## 3. Two-Timescale Deadzone Gating & Asymmetric Recovery (`M2_asg_nis_dz`)
1. **Asymmetric Slow Scale Tracker ($\hat{s}_0 = 1.0$, $\gamma_{\text{up}} = 0.20$, $\gamma_{\text{down}} = 0.50$, $C = 25.0$):**
   $$\tilde{z}_t^2 = \operatorname{clip}(z_t^2,\, 1.0,\, C), \qquad \hat{s}_t = \begin{cases}
   (1 - \gamma_{\text{up}})\,\hat{s}_{t-1} + \gamma_{\text{up}}\,\tilde{z}_t^2, & z_t^2 > \hat{s}_{t-1}, \\
   (1 - \gamma_{\text{down}})\,\hat{s}_{t-1} + \gamma_{\text{down}}\,\tilde{z}_t^2, & z_t^2 \le \hat{s}_{t-1}.
   \end{cases}$$
2. **Fast Gate & Deadzone-Gated Slow Learning Rate ($\tau_{\text{fast}} = 3.0$, $\tau_{\text{slow}} = 1.8$, $\alpha_{\min} = 0.05$):**
   $$\alpha_t^{\text{fast}} = \operatorname{clip}\left(\frac{\tau_{\text{fast}}}{\max(z_t^2, 10^{-6})},\, \alpha_{\min},\, 1.0\right), \qquad \alpha_t^{\text{slow}} = \begin{cases}
   1.0, & \hat{s}_t \le \tau_{\text{slow}}, \\
   \operatorname{clip}\left(\frac{1.0}{\hat{s}_t},\, \alpha_{\min},\, 1.0\right), & \hat{s}_t > \tau_{\text{slow}},
   \end{cases}$$
   $$\alpha_t = \min\big(\alpha_t^{\text{fast}},\, \alpha_t^{\text{slow}}\big).$$

## 4. Generalized-Bayes / Scaled Particle Weight Update
Decompose the nominal negative log-likelihood into $\ell_{\text{quad}}(y_t, s) = \frac{1}{2}\sum_{d=1}^D ((y_{t,d} - \mu_d(s))/\sigma_d(s))^2$ and $\ell_{\text{det}}(s) = \sum_{d=1}^D \log \sigma_d(s)$. The `M2_asg_nis_dz` posterior weight update leaves $\ell_{\text{det}}$ unscaled:
$$\log \tilde{w}_t^{(i)} = \log w_{t-1}^{(i)} - \alpha_t \, \ell_{\text{quad}}(y_t, \tilde{s}_t^{(i)}) - \ell_{\text{det}}(\tilde{s}_t^{(i)}), \qquad w_t^{(i)} = \frac{\tilde{w}_t^{(i)}}{\sum_{j=1}^M \tilde{w}_t^{(j)}}.$$

## 5. Mathematical Equivalence Disclosure (Exact)
Let $\tilde{\sigma}(s) = \sigma(s) / \sqrt{\alpha_t}$ denote scalar observation covariance inflation $\Sigma_t(s) = \Sigma(s)/\alpha_t$. Under standard Bayes with $\tilde{\sigma}(s)$:
$$-\frac{1}{2}\sum_{d=1}^D \frac{(y_{t,d}-\mu_d(s))^2}{\sigma_d(s)^2/\alpha_t} - \sum_{d=1}^D \log\frac{\sigma_d(s)}{\sqrt{\alpha_t}} = -\alpha_t \ell_{\text{quad}}(y_t, s) - \ell_{\text{det}}(s) + \frac{D}{2}\log \alpha_t.$$
Because $\frac{D}{2}\log \alpha_t$ is independent of particle $s^{(i)}$, it cancels identically in softmax normalization! **Therefore, `M2_asg_nis_dz` is algebraically identical to causal NIS-gated adaptive scalar covariance inflation $\Sigma_t(s) = \Sigma(s)/\alpha_t$** (verified numerically to $10^{-12}$ in `tests/test_asg_filter.py`). We explicitly disclose this equivalence and do **not** claim `M2_asg_nis_dz` as a new generalized-Bayes divergence distinct from adaptive covariance scaling; rather, its distinction from naive `B4_iae_scale` and `B8_nis_iae_simple` lies in (i) epistemic-variance-normalized $z_t^2$, (ii) deadzone $\tau_{\text{slow}}=1.8$ preserving clean active perception, (iii) fast gate $\tau_{\text{fast}}=3.0$ + asymmetric recovery $\gamma_{\text{down}}=0.50$, and (iv) keeping $\ell_{\text{det}}(s)$ unscaled unlike naive full-likelihood tempering.
