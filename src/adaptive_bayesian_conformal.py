"""Adaptive-Discount Bayesian Model Averaging (BMA) Online Conformal Predictor."""
from __future__ import annotations

import numpy as np


class AdaptiveDiscountBayesianConformal:
    """Bayesian Model Averaging over a bank of discounted histogram experts rho_k in (0, 1).

    Each expert k maintains discounted Dirichlet-multinomial histogram counts over n_bins in [0, 1].
    At each step t, the posterior probability w_{t,k} = P(expert k | s_{1:t-1}) is updated via
    exact Bayes rule with a small mixing/switching prior (1 - eps) * w_{t,k} + eps / K,
    allowing rapid adaptation between abrupt regime shifts and stationary regimes.
    """

    def __init__(
        self,
        n_bins: int = 100,
        discounts: tuple[float, ...] = (0.90, 0.95, 0.99, 0.999),
        prior_alpha: float = 0.5,
        switch_eps: float = 0.01,
    ) -> None:
        self.n_bins = int(n_bins)
        self.discounts = tuple(float(d) for d in discounts)
        self.K = len(self.discounts)
        self.prior_alpha = float(prior_alpha)
        self.switch_eps = float(switch_eps)

        self.edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.counts = np.full((self.K, self.n_bins), self.prior_alpha / self.n_bins, dtype=np.float64)
        self.weights = np.full(self.K, 1.0 / self.K, dtype=np.float64)

    def _predictive_probs(self) -> np.ndarray:
        # [K, n_bins] normalized predictive bin probabilities
        totals = np.sum(self.counts, axis=1, keepdims=True)
        return self.counts / np.maximum(totals, 1e-12)

    def output(self, quantile: float) -> float:
        """Return BMA predictive quantile by inverting the mixture CDF."""
        probs_k = self._predictive_probs()  # [K, B]
        mix_probs = self.weights @ probs_k  # [B]
        cdf = np.cumsum(mix_probs)
        idx = int(np.searchsorted(cdf, quantile, side="left"))
        if idx >= self.n_bins:
            return 1.0
        prev_cdf = 0.0 if idx == 0 else float(cdf[idx - 1])
        bin_p = max(float(mix_probs[idx]), 1e-12)
        frac = np.clip((quantile - prev_cdf) / bin_p, 0.0, 1.0)
        return float(self.edges[idx] + frac * (self.edges[idx + 1] - self.edges[idx]))

    def update(self, new_data: float) -> None:
        x = float(np.clip(new_data, 0.0, 1.0))
        b = self.n_bins - 1 if x >= 1.0 else int(np.digitize(x, self.edges) - 1)
        b = max(0, min(self.n_bins - 1, b))

        # 1. Bayesian posterior weight update using predictive likelihood of bin b
        probs_k = self._predictive_probs()
        lik = np.maximum(probs_k[:, b], 1e-12)
        post = self.weights * lik
        post /= np.sum(post)
        # Fixed-share / regime-switching mixing
        self.weights = (1.0 - self.switch_eps) * post + (self.switch_eps / self.K)

        # 2. Discounted sufficient-statistics update for each expert
        for k, rho in enumerate(self.discounts):
            self.counts[k] *= rho
            self.counts[k, b] += 1.0


class ACIBaseline:
    """Gibbs & Candes (NeurIPS 2021) Adaptive Conformal Inference on empirical window."""

    def __init__(self, target_tau: float = 0.90, gamma: float = 0.05, window: int = 200) -> None:
        self.target_tau = float(target_tau)
        self.alpha = 1.0 - float(target_tau)
        self.alpha_t = self.alpha
        self.gamma = float(gamma)
        self.window = int(window)
        self.hist: list[float] = []

    def output(self, quantile: float | None = None) -> float:
        if not self.hist:
            return self.target_tau
        q_level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        return float(np.quantile(self.hist[-self.window :], q_level))

    def update(self, new_data: float) -> None:
        q_pred = self.output()
        err = 1.0 if new_data > q_pred else 0.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err), 0.0, 1.0))
        self.hist.append(float(new_data))
