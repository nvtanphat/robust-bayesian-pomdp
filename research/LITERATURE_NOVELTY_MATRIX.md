# Literature Novelty Matrix & Prior-Art Audit

Last updated: 2026-12-08

## 1. Verified Core Papers & Official Repositories

| ID | Title | Authors | Year | Venue | Identifier | Official Repo |
|---|---|---|---|---|---|---|
| **P1** | *Sequential Monte Carlo for Policy Optimization in Continuous POMDPs* (`P3O`) | Hany Abdulsamad, Sahel Iqbal, Simo Särkkä | 2025 | NeurIPS 2025 | `arXiv:2505.16732` | `Sahel13/particle-pomdp` |
| **P2** | *From POMDP Theory to Deep RL with Particle Filters* (`PF-MCTQ`) | Kevin Tan, Ziping Xu | 2026 | NeurIPS 2026 | `arXiv:2610.27575` | `pypomp/pf_control` |
| **P3** | *Generalised Bayesian Filtering via Sequential Monte Carlo* | Ayman Boustati, Ömer Deniz Akyildiz, Theodoros Damoulas, Adam M. Johansen | 2020 | NeurIPS 2020 | `arXiv:2002.09998` | `aboustati/robust-smc` |
| **P4** | *Outlier-robust Kalman Filtering through Generalised Bayes* (`WoLF`) | Gerardo Duran-Martin, Matias Altamirano, Alexander Y. Shestopaloff, Leandro Sánchez-Betancourt, Jeremias Knoblauch, Matt Jones, François-Xavier Briol, Kevin Murphy | 2024 | ICML 2024 | `arXiv:2405.05646` | `gerdm/weighted-likelihood-filter` |
| **P5** | *Adaptive, Robust and Scalable Bayesian Filtering for Online Learning* | Gerardo Durán-Martín | 2025 | PhD Thesis (QMUL) | `arXiv:2505.07267` | `Dynamax` ecosystem |
| **P6** | *A General Framework for Updating Belief Distributions* | Pier Giovanni Bissiri, Chris Holmes, Stephen G. Walker | 2016 | JRSS-B | `10.1111/rssb.12158` | N/A |
| **P7** | *Inconsistency of Bayesian Inference for Misspecified Linear Models, and a Proposal for Repairing It* (`SafeBayes`) | Peter Grünwald, Thijs van Ommen | 2017 | Bayesian Analysis | `10.1214/17-BA1085` | N/A |
| **P8** | *An Adaptive Sequential Monte Carlo Method* | Pierre Del Moral, Arnaud Doucet, Ajay Jasra | 2012 | Bernoulli | `10.3150/10-BEJ335` | N/A |

## 2. Comprehensive Novelty Matrix (12 Required Columns)

| Paper | Problem | Bayesian Update | Robustness Mechanism | Adaptive Mechanism | Observation Model | Active Perception | POMDP Control | Calibration | Code | Overlap with ASG | Remaining Gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Boustati et al. (NeurIPS 2020)** | State estimation in HMMs under outliers | Generalized SMC ($\beta$-BPF, $\beta$-APF) | $\beta$-divergence loss | Fixed $\beta$ (manual) | Known parametric (homoscedastic) | No | No | Partial (state RMSE) | `aboustati/robust-smc` | Generalized Bayes SMC particle reweighting | Fixed $\beta$, no online adaptation, no heteroscedastic active perception or POMDP policy |
| **Duran-Martin et al. (ICML 2024)** | Online Kalman filtering under outliers | Weighted-likelihood generalized Bayes | IMQ / Mahalanobis weight $w(y_t, \hat{y}_t)$ | Predictive distance-gated weight | Gaussian linear/nonlinear KF | No | No | Evaluated via RMSE/NLL | `gerdm/weighted-likelihood-filter` | **High overlap** on predictive-distance gating of likelihood | Formulated for Gaussian KF/EKF (not SMC belief clouds or multimodal POMDP policies); no active perception |
| **Durán-Martín (2025 Thesis)** | Adaptive, robust, scalable online Bayesian filtering | Generalized Bayes + WoLF / subspace filters | Weighted likelihood + forgetting | Adaptive learning rates / forgetting | State-space & online NN | No | No | Online log-loss / calibration | `Dynamax` | High overlap on adaptive generalized Bayes filtering | No POMDP active perception or state-dependent $\sigma(s)$ trade-off analysis |
| **Grünwald & van Ommen (2017)** | Misspecified model selection / linear regression | Fractional Bayes $\eta \in (0, 1]$ | $\eta$-tempering prevents hypercompression | SafeBayes cumulative log-loss selection | Misspecified linear / heteroscedastic | No | No | Pre-quential / mixability | N/A | Conceptual foundation for $\alpha_t \in (0, 1]$ | Batch/online regression, not SMC state-space or POMDP control |
| **Del Moral et al. (2012)** | Static / sequential SMC sampling without degeneracy | Tempered SMC bridges | Annealing / ESS target | ESS-driven $\phi_t$ selection | Known target | No | No | Asymptotic CLT | N/A | Adaptive tempering via particle weights | ESS-based tempering fails when all particles are uniformly shocked (misspecified obs scale) |
| **IAE-AKF / VB-AKF (Control/SP Lit.)** | Unknown or time-varying $R_t$ in KF/PF | Variational Bayes / Innovation covariance matching | Inv-Gamma / Student-$t$ scale inflation | Sliding-window innovation covariance | Gaussian / Student-$t$ $R_t$ | No | Rarely | Innovation consistency | Various | **High mathematical overlap** on homoscedastic scale inflation | Equivalent to covariance inflation when $R$ is state-independent; does not analyze $\log\det R(s)$ distortion in active perception |
| **P3O (Abdulsamad et al., NeurIPS 2025)** | Continuous POMDP policy optimization | Nested Feynman–Kac SMC | None (exact oracle likelihood) | None | Known heteroscedastic / nonlinear | **Yes** (`LightDark2D`, `Triangulation`) | **Yes** | Not evaluated | `Sahel13/particle-pomdp` | Testbed & baseline policy optimizer | Collapses under observation misspecification; ESS blind to collapse |
| **PF-MCTQ (Tan & Xu, NeurIPS 2026)** | Deep RL in continuous POMDPs | Bootstrap SIR PF + learned dynamics | None (exact / learned Gaussian) | None | Learned / oracle | Appendix F diagnostic only | **Yes** (`MuJoCo`, `CartPole`) | Notes silent PF collapse | `pypomp/pf_control` | Cross-framework target + silent PF collapse evidence | Uses $d=0$ QMDP in deep RL; lacks misspecification-robust SMC |

## 3. Critical Answers to Novelty Audit Questions

1. **How far has adaptive tempering been studied?**  
   Extensively in static/annealed SMC (Del Moral et al., 2006, 2012) using ESS targets, and in offline/online regression via SafeBayes (Grünwald & van Ommen, 2017) and generalized Bayes calibration (Bissiri et al., 2016). However, ESS-based adaptive tempering fails under uniform observation misspecification because ESS only measures *relative* weight dispersion after normalization.

2. **Does predictive surprise gating overlap with existing methods?**  
   **Yes.** Gating or down-weighting observations using predictive Mahalanobis distance or innovation is the core mechanism of Duran-Martin et al. (ICML 2024, *Outlier-robust Kalman Filtering through Generalised Bayes*, `WoLF`) and classical Innovation-based Adaptive Kalman Filters (IAE-AKF). Therefore, we must **not** claim "predictive surprise gating" as a brand-new invention in isolation; we must compare directly against WoLF-style / adaptive-scale / $\beta$-divergence baselines in G7.

3. **Is two-timescale adaptation truly new?**  
   **No.** Separating fast outlier rejection (instantaneous gating) from slow noise-scale adaptation (EMA/sliding-window innovation variance) is well-established in robust signal processing and adaptive Kalman filtering. We will **not** claim two-timescale adaptation as a standalone novelty.

4. **Has any work combined robust generalized Bayesian SMC with preserving heteroscedastic information gain for active perception in continuous POMDPs?**  
   No verified prior work in our literature audit (`2020–2026`) investigates how generalized-Bayes SMC ($\beta$-divergence, Student-$t$, or full-likelihood tempering) interacts with **state-dependent observation uncertainty** ($\sigma(s)$) in dual-effect active perception POMDPs (`P3O`, `PF-MCTQ`). Our G3/G4 diagnostics show that static robustifiers (`student_t_nu2.5` and `tempered_a0.25`) *degrade* `LightDark2D` even on clean and 10–20% outlier regimes (`-13.16/-14.36/-15.78` and `-13.20/-13.19/-13.15` vs `-11.17/-11.89/-12.74`).

5. **Is the proposed method mathematically equivalent to adaptive observation noise estimation?**  
   - **Homoscedastic Gaussian case ($\sigma$ independent of $s$):** Tempering the quadratic term $\alpha_t \left(-\frac{1}{2}\|(y - \mu(s))/\sigma\|^2\right)$ is **algebraically identical** to inflating the observation variance $\sigma^2 \mapsto \sigma^2 / \alpha_t$, because $-\sum_d \log \sigma$ is constant across particles $s^{(i)}$ and cancels in softmax weight normalization!
   - **Heteroscedastic case ($\sigma(s)$ depends on state $s$, e.g., `LightDark2D`):** Full-likelihood tempering $\alpha_t \log p(y \mid s)$ scales $-\alpha_t \sum_d \log \sigma_d(s)$, which **is NOT equivalent** to covariance inflation $\sigma(s) \mapsto \sigma(s)/\sqrt{\alpha_t}$ (where $-\sum_d \log \sigma_d(s)$ stays unscaled!). Conversely, quadratic-only tempering `asg_quad` **is** mathematically equivalent to instantaneous/adaptive covariance inflation $\Sigma(s) \mapsto \Sigma(s)/\alpha_t$! This distinction must be tested explicitly in G7 (`B4: Adaptive Observation Noise-Scale SMC` vs `asg_full` vs `asg_quad`).

6. **What contribution is genuinely distinct from prior art?**  
   1. **Empirical & Diagnostic Finding (Strongest if ASG v2 ties B4):** Demonstrating and explaining (a) silent ESS blindness under misspecification in continuous POMDPs (`P3O`), and (b) the **heteroscedastic robustness–active-perception trade-off**, where static robustifiers (`Student-t`, static tempering) distort spatial information gathering on `LightDark2D`.
   2. **Methodological Upside (Only if validated in G7–G10):** A causal, predictive-innovation-driven Generalized-Bayes / adaptive-scale SMC filter (`ASG v2`) that preserves clean active-perception performance while outperforming `B0–B7` (`Student-t`, $\beta$-divergence, `WoLF`-style IMQ, `ESS`-tempering, and `IAE` scale estimation) across corruption regimes and Bayesian calibration metrics.
