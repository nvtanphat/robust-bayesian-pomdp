"""Unit tests for AdaptiveDiscountBayesianConformal and ACIBaseline."""
from __future__ import annotations

import numpy as np
from src.adaptive_bayesian_conformal import ACIBaseline, AdaptiveDiscountBayesianConformal


def test_bma_weights_and_quantile_bounds():
    bma = AdaptiveDiscountBayesianConformal(n_bins=50)
    rng = np.random.default_rng(0)
    for x in rng.uniform(0.0, 1.0, size=100):
        q = bma.output(0.9)
        assert 0.0 <= q <= 1.0
        bma.update(float(x))
    assert np.isclose(np.sum(bma.weights), 1.0)
    assert np.all(bma.weights > 0.0)


def test_aci_coverage_adaptation():
    aci = ACIBaseline(target_tau=0.9, gamma=0.05, window=100)
    rng = np.random.default_rng(1)
    for x in rng.beta(2, 10, size=200):
        q = aci.output()
        assert 0.0 <= q <= 1.0
        aci.update(float(x))
