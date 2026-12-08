# LITERATURE_REVIEW.md — Bayesian Online Conformal Prediction & Sequential Decision-Making

## 1. Core Papers Reviewed

| Paper | Venue / Year | Method | Key Strength | Key Limitation / Research Gap |
|---|---|---|---|---|
| **Zhiyu Zhang et al.** (*The Benefit of Being Bayesian in Online Conformal Prediction*, `arXiv:2410.02561`) | 2024–2025 | `BayesianQuantilePredictor` (uniform prior + `1/sqrt(t)` regularized CDF) & `DiscountedBayesian` (`discount=0.99`) | Exact/quantized Bayesian posterior over quantile thresholds; sublinear regret under exchangeability and discounted adaptation | Uses fixed `discount=0.99` and `n_bins=50`; assumes bounded `[0, 1]` scores; does not adapt discount rate online when shift speed changes (abrupt vs gradual) |
| **Gibbs & Candès** (*Adaptive Conformal Inference Under Distribution Shift*, NeurIPS 2021) | NeurIPS 2021 | `ACI`: $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ | Model-free, guarantees long-term $1-\alpha$ coverage under arbitrary shift | Fixed step size $\gamma$ trades off adaptation speed vs interval stability; no Bayesian uncertainty over shift rate |
| **Gibbs & Candès** (*Conformal Inference for Online Prediction with Anti-Shrinkage / AgACI / DtACI*) | JMLR 2024 | Expert aggregation over multiple $\gamma_k$ | Adapts to unknown shift rate via online expert weighting | Frequentist exponential weights; no explicit Bayesian regime-switching prior |
| **Bastani et al.** (*Practical Adversarial Multivalid Conformal Prediction*, NeurIPS 2022) | NeurIPS 2022 | `MVP`: bucketed multivalid threshold selection | Strong adversarial multivalidity guarantees | Higher variance / slower adaptation on small-sample non-stationary streams |

## 2. Falsifiable Research Hypothesis

- **Gap:** `DiscountedBayesian` (`discount = 0.99` fixed) uses a single static forgetting factor, which under-reacts during abrupt regime shifts (e.g., volatility spikes) and over-forgets during stationary regimes. Meanwhile, `ACI` with a well-chosen constant step size $\gamma$ is a strong, simple frequentist competitor that `Bayesian-Conformal` did not benchmark against with matched causal normalization.
- **Hypothesis:** An **Adaptive-Discount Bayesian Online Conformal Predictor** (maintaining a Bayesian posterior / expert mixture over multiple discount factors $\rho_k \in \{0.90, 0.95, 0.99, 0.999\}$ via exact Bayesian Model Averaging on sequential log-likelihoods) will achieve lower cumulative pinball/quantile loss and tighter coverage-width trade-off than both fixed-discount `DiscountedBayesian` (`0.99`) and single-$\gamma$ `ACI` across both abrupt regime-switching streams and real financial volatility (`AMD`, `NVDA`).
