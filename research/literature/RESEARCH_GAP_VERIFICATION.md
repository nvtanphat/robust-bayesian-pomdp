# Research gap and contribution positioning — revised

**Date:** 2026-12-08. Read with the synchronized 61-paper matrix (`LITERATURE_REVIEW.csv`) and `PRIOR_ART_AUDIT.md`. Includes `M3` (`20`-seed) and `M4` (`30`-seed) negative CPU pilot confirmations.

## Revised research question

How does robust observation reweighting affect the trade-off between nominal decision performance and robustness to observation misspecification in continuous particle-belief active-perception policies, and can a shared innovation-gated covariance scaling rule provide a useful operating point within P3O?

## Evidence-supported gap

Robust Bayesian filtering, adaptive noise estimation, innovation-based gating, and robust POMDP planning have independent and overlapping literatures. P3O demonstrates deliberate information gathering in location-dependent sensing and triangulation. The selected robust-filtering studies mostly provide evidence on estimation or online learning, whereas the selected POMDP robustness studies investigate policy verification or robust planning. In the specific sources inspected, we did not identify the same controlled comparison of shared scalar innovation-gated covariance scaling and multiple robustification baselines within the P3O active-perception evaluation setting. This is a bounded literature observation, not a claim that nobody has studied related questions.

Key evidence: [Boustati 2020](https://proceedings.neurips.cc/paper/2020/file/04ecb1fa28506ccb6f72b12c0245ddbc-Paper.pdf), [WoLF 2024](https://arxiv.org/abs/2405.05646), [MAPF 2013](https://doi.org/10.1016/j.automatica.2013.02.046), [RAUKF 2018](https://doi.org/10.3390/s18030808), [P3O 2025](https://arxiv.org/abs/2505.16732), [EMU-AMCPF 2026](https://doi.org/10.3390/info17121247), [Kraske 2026](https://arxiv.org/abs/2604.21256), [Kalif & Indelman 2026](https://arxiv.org/abs/2612.05173).

## Existing evidence and limitations (not literature results)

| Claim | Current project evidence | Boundary |
|---|---|---|
| ESS is not an observation model-fit statistic | Weight-normalization invariance; G5/G6 diagnostics | Do not infer statistical independence or universal failure. |
| M2 can preserve nominal Bayesian particle reweighting | Algebra and unit tests when both gates equal 1 | Not guaranteed for every clean observation or for all clean policies. |
| Robust return improves vs standard Bayes under several mismatch conditions | G12 LightDark2D Student-t, 3x/4x scale, burst and drift; 10 training seeds | M2 loses to B0 for LD2D outlier20 and to robust baselines in some conditions. |
| Nominal clean return remains near B0 under frozen policy | LD2D -11.5673 vs -11.8279; 5% relative margin test reported | Not equivalence; 5% margin is tied to observed B0 mean. |
| Retraining exposes an active-sensing trade-off | 3 LD2D seeds: clean return -10.63 vs -11.52; strip visits 17.61% vs 8.95% | Does not establish preservation of active perception. Protocol originally planned both environments/10 seeds; only reduced retraining scope available. |
| Comparisons with robust baselines | G12 comprehensive Holm-adjusted family, 88 tests per environment | Do not call all 88 tests preregistered without dated supporting protocol. |

Source: [G12 summary JSON](https://github.com/nvtanphat/robust-bayesian-pomdp/blob/a2562ddbec6e1235c84244ea8123de31fb9964f3/results/g12_stats_summary.json). Raw data and method remain unchanged. Descriptive values and existing reported tests are not new results from this literature audit.

## Suggested contribution wording (for later manuscript use)

We study how observation-likelihood misspecification affects particle-belief decision making in continuous active-perception POMDPs. We investigate the limitations of particle-weight degeneracy diagnostics as indicators of predictive mismatch and evaluate an innovation-gated shared covariance scaling rule that combines a bounded immediate response with asymmetric persistent adaptation. By comparing standard and robust filtering variants in LightDark2D and Triangulation, we characterize the trade-off between nominal performance and robustness under several forms of observation corruption. Our results establish neither a new Bayesian divergence nor universal robustness; they identify useful regimes and limitations of the proposed adaptation within the tested policy framework.

## Decision

GO coursework; GO development of a scoped methodological/empirical paper; HOLD any claim of first-of-kind robust particle filtering, first NIS gating, first thresholded covariance adaptation, or first robust continuous POMDP. Remaining literature work is targeted: obtain complete algorithms for recent dual robust/adaptive filters and search specifically for joint thresholded predictive-innovation adaptation inside learned particle-belief active sensing. Do not inflate paper count or claim full-text completion from abstracts. If a directly equivalent method is found, emphasize comparative/diagnostic contribution rather than rename the same mechanism. No new training or method changes are warranted from the current review alone.


---

## Addendum: Verified Research Gap for `PS-GB-SMC`

| Existing Method | Gap / Failure Mechanism Verified from Primary Text | How `PS-GB-SMC` Addresses the Gap |
|---|---|---|
| `Boustati2020_BetaSMC` | Fixed $\beta > 0$ introduces $-\frac{1}{1+\beta}\int p(y \mid s)^{1+\beta}\,\mathrm{d}y \propto -|\Sigma(s)|^{-\beta/2}$, penalizing low-noise active-sensing states on clean data (`G12` LD2D clean `-13.79` vs `-11.57`). | Places a Markov prior $\Pi$ over $\beta_t \in \{0, \beta_2, \dots, \beta_K\}$ (including exact Bayes $\beta_1 = 0$) and infers $q_t(\beta_t \mid y_{1:t})$ online. |
| `Lee2025_LearningRate` | Unnormalized $\beta$-loss cannot be evaluated in-sample to select $\beta$ without collapse; `Lee2025` requires batch held-out ELPPD. | Uses **causal 1-step-ahead prequential** predictive mixtures $\hat{p}_t^{(k)}(y_t \mid y_{1:t-1})$—each $y_t$ is strictly out-of-sample before updating $q_t$. |
| `Tanaka2024_GPC_SMC` / `LoaizaMaya2021_FBP` | Static batch $\eta$ or static parameter class; no dynamic regime-switching latent-state filtering. | Sequential Markov transition $\Pi^\top q_{t-1}$ + BMA over $K$ parallel particle filters. |
| Standard Switching Bayes (`IMM-PF` / Log-Score BMA) | Predictive log-score $-\log \hat{p}_t^{(k)}(y_t)$ is unbounded under a single large outlier. | Bounded strictly proper scoring rule (Energy Score / CRPS, `Gneiting2007`): $\sup_y |S_k(y) - S_j(y)| < \infty$ while preserving clean Fisher consistency ($q_t(0) \to 1$). |
