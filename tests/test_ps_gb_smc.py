"""Unit tests for PS-GB-SMC filter and mathematical invariants."""

from __future__ import annotations

import numpy as np
import pytest

from src.filters.ps_gb_smc import (
    PSGBSMCConfig,
    PSGBSMCFilter,
    beta_divergence_log_weights,
    gaussian_mixture_crps,
    gaussian_mixture_neg_log_score,
)


def test_crps_matches_monte_carlo_ground_truth():
    rng = np.random.default_rng(42)
    mu = np.array([[0.0, 1.0], [1.5, -0.5], [-1.0, 0.2]])
    sig = np.array([[0.5, 0.8], [0.4, 0.6], [0.7, 0.3]])
    w = np.array([0.5, 0.3, 0.2])
    y = np.array([0.4, 0.1])

    exact = gaussian_mixture_crps(y, mu, sig, w)

    # Monte Carlo estimate of sum_d (E|X_d - y_d| - 0.5 E|X_d - X'_d|)
    n_mc = 40000
    comp1 = rng.choice(3, size=n_mc, p=w)
    comp2 = rng.choice(3, size=n_mc, p=w)
    x1 = mu[comp1] + sig[comp1] * rng.standard_normal((n_mc, 2))
    x2 = mu[comp2] + sig[comp2] * rng.standard_normal((n_mc, 2))
    mc = float(np.sum(np.mean(np.abs(x1 - y[None, :]), axis=0) - 0.5 * np.mean(np.abs(x1 - x2), axis=0)))

    assert abs(exact - mc) < 0.02


def test_beta_divergence_recovers_standard_bayes_limit():
    y = np.array([0.3, -0.4])
    mu = np.array([[0.0, 0.0], [0.5, -0.2], [-1.0, 1.0]])
    sig = np.array([[0.2, 0.5], [0.4, 0.3], [0.8, 0.8]])
    prior_lw = np.log(np.array([0.4, 0.35, 0.25]))

    lw_exact = beta_divergence_log_weights(y, mu, sig, prior_lw, beta=0.0)
    w_exact = np.exp(lw_exact - np.max(lw_exact))
    w_exact /= np.sum(w_exact)

    lw_tiny = beta_divergence_log_weights(y, mu, sig, prior_lw, beta=1e-5)
    w_tiny = np.exp(lw_tiny - np.max(lw_tiny))
    w_tiny /= np.sum(w_tiny)

    np.testing.assert_allclose(w_tiny, w_exact, atol=1e-4)


def test_crps_bounded_difference_under_extreme_outlier():
    mu1 = np.array([[0.0, 0.0], [0.1, -0.1]])
    sig1 = np.array([[0.2, 0.2], [0.2, 0.2]])
    mu2 = np.array([[0.5, 0.5], [0.6, 0.4]])
    sig2 = np.array([[0.8, 0.8], [0.8, 0.8]])
    w = np.array([0.5, 0.5])

    diffs_crps = [
        abs(gaussian_mixture_crps(np.array([z, z]), mu1, sig1, w) - gaussian_mixture_crps(np.array([z, z]), mu2, sig2, w))
        for z in (10.0, 100.0, 1000.0)
    ]
    diffs_log = [
        abs(gaussian_mixture_neg_log_score(np.array([z, z]), mu1, sig1, w) - gaussian_mixture_neg_log_score(np.array([z, z]), mu2, sig2, w))
        for z in (10.0, 100.0)
    ]
    # CRPS difference saturates to a finite bound while log-score difference diverges quadratically
    assert max(diffs_crps) < 3.0
    assert diffs_log[1] > 10.0 * diffs_log[0]


def test_ps_gb_smc_clean_concentration_and_bma_shapes():
    rng = np.random.default_rng(7)
    cfg = PSGBSMCConfig(betas=(0.0, 0.20, 0.50), prior_q0=(0.7, 0.15, 0.15), eta_score=3.0)
    flt = PSGBSMCFilter(cfg)
    s0 = rng.normal(0.0, 0.5, size=(64, 2))
    state = flt.init_state(s0)

    def trans(p, a, r):
        return p + a[None, :] + r.normal(0.0, 0.05, size=p.shape)

    def obs_mod(p):
        return p, np.full_like(p, 0.15)

    true_s = np.array([0.0, 0.0])
    for _ in range(15):
        a = np.array([0.1, 0.0])
        true_s = true_s + a + rng.normal(0.0, 0.05, size=2)
        y = true_s + rng.normal(0.0, 0.15, size=2)
        state, info = flt.step(state, a, y, trans, obs_mod, rng)

    pts, w = flt.bma_particles_and_weights(state)
    mean, var = flt.posterior_mean_and_cov(state)
    assert pts.shape == (3 * 64, 2)
    assert abs(np.sum(w) - 1.0) < 1e-6
    assert mean.shape == (2,) and var.shape == (2,)
    assert info["q0_bayes"] > 1.0 / 3.0
    assert 0.0 <= info["e_beta"] <= 0.50


def test_config_validation():
    with pytest.raises(ValueError):
        PSGBSMCConfig(betas=(0.0, 0.2), prior_q0=(1.0,))
    with pytest.raises(ValueError):
        PSGBSMCConfig(betas=(-0.1, 0.2), prior_q0=(0.5, 0.5))
