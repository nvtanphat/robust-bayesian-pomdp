"""Prequential Scoring-Rule Generalized Bayesian SMC (PS-GB-SMC).

Maintains a joint Bayesian posterior p(s_t, beta_t | y_{1:t}, a_{1:t-1}) over
continuous latent states s_t and discrete beta-divergence orders
beta_t in {0.0, beta_2, ..., beta_K}, updating regime weights q_t(k) via a
bounded strictly proper scoring rule (closed-form Gaussian-mixture CRPS) on
the causal 1-step-ahead predictive observation mixture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Literal

import numpy as np
from scipy.special import erf


def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if axis is None:
        return float(np.squeeze(res))
    return np.squeeze(res, axis=axis)


def gaussian_mixture_crps(
    y: np.ndarray,
    mu: np.ndarray,
    sig: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Exact closed-form dimension-wise CRPS for a diagonal Gaussian mixture.

    Computes sum_d CRPS(sum_i w_i N(mu_{i,d}, sig_{i,d}^2), y_d) using the
    identity A(m, v) = E|Z - 0| for Z ~ N(m, v).

    Args:
        y: Observed vector of shape (D,).
        mu: Particle predictive means of shape (M, D).
        sig: Particle predictive stds of shape (M, D), positive.
        weights: Normalized non-negative particle weights of shape (M,).

    Returns:
        Scalar CRPS value (lower is better).
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-8)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(np.sum(w), 1e-12)

    def _expected_abs_normal(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(var, 1e-16))
        z = mean / std
        return mean * erf(z / math.sqrt(2.0)) + std * math.sqrt(2.0 / math.pi) * np.exp(-0.5 * z * z)

    # First term: sum_i w_i A(y - mu_i, sig_i^2)
    diff_y = y[None, :] - mu  # (M, D)
    term1 = np.sum(w[:, None] * _expected_abs_normal(diff_y, sig * sig))

    # Second term: 0.5 * sum_{i,j} w_i w_j A(mu_i - mu_j, sig_i^2 + sig_j^2)
    diff_mu = mu[:, None, :] - mu[None, :, :]  # (M, M, D)
    var_sum = (sig[:, None, :] ** 2) + (sig[None, :, :] ** 2)  # (M, M, D)
    w_pair = w[:, None] * w[None, :]  # (M, M)
    pair_mat = _expected_abs_normal(diff_mu, var_sum)  # (M, M, D)
    term2 = 0.5 * np.sum(w_pair[:, :, None] * pair_mat)

    return float(term1 - term2)


def gaussian_mixture_neg_log_score(
    y: np.ndarray,
    mu: np.ndarray,
    sig: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Predictive negative log-likelihood -log sum_i w_i N(y; mu_i, sig_i^2)."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-8)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-300)
    w = w / np.sum(w)

    log_comp = -0.5 * np.sum(
        np.log(2.0 * math.pi * (sig * sig)) + ((y[None, :] - mu) / sig) ** 2,
        axis=-1,
    )
    return float(-_logsumexp(np.log(w) + log_comp))


def beta_divergence_log_weights(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Compute unnormalized log-weights for beta-divergence generalized Bayes.

    Matches standard Bayes exactly when beta == 0.0 and Boustati et al. (2020)
    Beta-SMC for beta > 0.
    """
    y = np.asarray(y, dtype=np.float64)
    mu_p = np.asarray(mu_p, dtype=np.float64)
    sig_p = np.maximum(np.asarray(sig_p, dtype=np.float64), 1e-8)
    prior_lw = np.asarray(prior_lw, dtype=np.float64)

    obs_dim = y.shape[0]
    nom_ll = -0.5 * np.sum(
        np.log(2.0 * math.pi * (sig_p * sig_p)) + ((y[None, :] - mu_p) / sig_p) ** 2,
        axis=-1,
    )
    if beta <= 0.0:
        return prior_lw + nom_ll

    p_beta = np.exp(np.clip(beta * nom_ll, -500.0, 500.0))
    int_term = (
        ((2.0 * math.pi) ** (-0.5 * beta * obs_dim))
        * ((1.0 + beta) ** (-0.5 * obs_dim))
        * np.prod(sig_p ** (-beta), axis=-1)
    )
    return prior_lw + (p_beta / beta) - (int_term / (1.0 + beta))


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-variance systematic resampling indices for normalized weights."""
    n = len(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n)
    u = u0 + np.arange(n) / n
    return np.searchsorted(cdf, u)


@dataclass
class PSGBSMCConfig:
    """Configuration for Prequential Scoring-Rule Generalized Bayesian SMC."""

    betas: tuple[float, ...] = (0.0, 0.05, 0.20, 0.50)
    prior_q0: tuple[float, ...] = (0.7, 0.1, 0.1, 0.1)
    eta_score: float = 2.0
    epsilon_switch: float = 0.05
    ess_threshold: float = 0.5
    scoring_rule: Literal["crps", "log_score"] = "crps"

    def __post_init__(self) -> None:
        if len(self.betas) < 1 or len(self.betas) != len(self.prior_q0):
            raise ValueError("betas and prior_q0 must have equal non-zero length.")
        if any(b < 0.0 for b in self.betas):
            raise ValueError("All betas must be non-negative.")
        if not (0.0 <= self.epsilon_switch < 1.0):
            raise ValueError("epsilon_switch must be in [0, 1).")
        if self.eta_score < 0.0:
            raise ValueError("eta_score must be non-negative.")


@dataclass
class PSGBSMCState:
    """Filter state for K parallel beta-SMC branches and regime posterior q_t."""

    particles: np.ndarray  # (K, M, state_dim)
    log_weights: np.ndarray  # (K, M)
    q: np.ndarray  # (K,)
    step_count: int = 0
    history_e_beta: list[float] = field(default_factory=list)


class PSGBSMCFilter:
    """Prequential Scoring-Rule Generalized Bayesian SMC Filter."""

    def __init__(self, config: PSGBSMCConfig | None = None) -> None:
        self.cfg = config or PSGBSMCConfig()
        k = len(self.cfg.betas)
        if k == 1:
            self.transition = np.ones((1, 1), dtype=np.float64)
        else:
            off = self.cfg.epsilon_switch / (k - 1)
            self.transition = np.full((k, k), off, dtype=np.float64)
            np.fill_diagonal(self.transition, 1.0 - self.cfg.epsilon_switch)

    def init_state(self, s0_particles: np.ndarray) -> PSGBSMCState:
        """Initialize K identical particle banks from initial state particles (M, state_dim)."""
        s0 = np.asarray(s0_particles, dtype=np.float64)
        k = len(self.cfg.betas)
        m, d = s0.shape
        particles = np.broadcast_to(s0[None, :, :], (k, m, d)).copy()
        log_weights = np.full((k, m), -math.log(m), dtype=np.float64)
        q = np.asarray(self.cfg.prior_q0, dtype=np.float64)
        q = q / np.sum(q)
        return PSGBSMCState(particles=particles, log_weights=log_weights, q=q)

    def step(
        self,
        state: PSGBSMCState,
        action: np.ndarray,
        obs: np.ndarray,
        transition_fn: Callable[[np.ndarray, np.ndarray, np.random.Generator], np.ndarray],
        obs_model_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        rng: np.random.Generator,
    ) -> tuple[PSGBSMCState, dict[str, float]]:
        """Execute one predict-score-update-resample step.

        Args:
            state: Current PSGBSMCState.
            action: Control action taken at t-1.
            obs: Realized observation y_t of shape (D,).
            transition_fn: Callable (particles (M, d_s), action, rng) -> next_particles (M, d_s).
            obs_model_fn: Callable (particles (M, d_s)) -> (mu (M, D), sig (M, D)).
            rng: NumPy random generator.

        Returns:
            Updated PSGBSMCState and step diagnostics dictionary.
        """
        k_branches, m_particles, _ = state.particles.shape
        new_particles = np.empty_like(state.particles)
        new_log_weights = np.empty_like(state.log_weights)
        scores = np.empty(k_branches, dtype=np.float64)

        for k, beta in enumerate(self.cfg.betas):
            # 1. Propagate particles through transition model
            prop = transition_fn(state.particles[k], action, rng)
            new_particles[k] = prop

            # Prior normalized weights w_{t-1}^{(i,k)}
            prior_lw = state.log_weights[k]
            prior_w = np.exp(prior_lw - _logsumexp(prior_lw))

            # 2. Causal 1-step-ahead predictive mixture & proper scoring rule
            mu_p, sig_p = obs_model_fn(prop)
            if self.cfg.scoring_rule == "crps":
                scores[k] = gaussian_mixture_crps(obs, mu_p, sig_p, prior_w)
            else:
                scores[k] = gaussian_mixture_neg_log_score(obs, mu_p, sig_p, prior_w)

            # 3. Within-branch beta-divergence particle weight update
            lw = beta_divergence_log_weights(obs, mu_p, sig_p, prior_lw, beta)
            lw = lw - _logsumexp(lw)
            w = np.exp(lw)

            # 4. Systematic resampling if ESS < threshold * M
            ess = 1.0 / np.maximum(np.sum(w * w), 1e-12)
            if ess < self.cfg.ess_threshold * m_particles:
                idx = systematic_resample(w, rng)
                new_particles[k] = prop[idx]
                new_log_weights[k] = np.full(m_particles, -math.log(m_particles), dtype=np.float64)
            else:
                new_log_weights[k] = lw

        # 5. Markov prior propagation + prequential Gibbs update on q_t
        q_pred = self.transition.T @ state.q
        log_q = np.log(np.maximum(q_pred, 1e-300)) - self.cfg.eta_score * (scores - np.min(scores))
        q_new = np.exp(log_q - _logsumexp(log_q))

        e_beta = float(np.sum(q_new * np.asarray(self.cfg.betas, dtype=np.float64)))
        hist = list(state.history_e_beta)
        hist.append(e_beta)

        next_state = PSGBSMCState(
            particles=new_particles,
            log_weights=new_log_weights,
            q=q_new,
            step_count=state.step_count + 1,
            history_e_beta=hist,
        )
        info = {
            "e_beta": e_beta,
            "q0_bayes": float(q_new[0]),
            "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)),
        }
        return next_state, info

    @staticmethod
    def bma_particles_and_weights(state: PSGBSMCState) -> tuple[np.ndarray, np.ndarray]:
        """Return flattened BMA particle cloud (K*M, d_s) and normalized weights (K*M,)."""
        k, m, d = state.particles.shape
        flat_p = state.particles.reshape(k * m, d)
        branch_w = np.empty((k, m), dtype=np.float64)
        for j in range(k):
            lw = state.log_weights[j]
            branch_w[j] = state.q[j] * np.exp(lw - _logsumexp(lw))
        flat_w = branch_w.reshape(k * m)
        flat_w = flat_w / np.maximum(np.sum(flat_w), 1e-12)
        return flat_p, flat_w

    @staticmethod
    def posterior_mean_and_cov(state: PSGBSMCState) -> tuple[np.ndarray, np.ndarray]:
        """Compute BMA posterior mean (d_s,) and diagonal variance (d_s,)."""
        pts, w = PSGBSMCFilter.bma_particles_and_weights(state)
        mean = np.sum(w[:, None] * pts, axis=0)
        var = np.sum(w[:, None] * ((pts - mean[None, :]) ** 2), axis=0)
        return mean, var
