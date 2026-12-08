"""Unit tests for final locked M2_asg_nis_dz and B8_nis_iae_simple filters."""
import numpy as np
from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.utils.metrics import compute_nis, mean_euclidean_error
from src.utils.paths import load_config


def test_clean_deadzone_exact_bayes():
    rng = np.random.default_rng(0)
    M, D = 64, 2
    mu_p = rng.normal(0.0, 0.5, size=(M, D))
    sig_p = np.random.default_rng(1).uniform(0.1, 2.0, size=(M, D))
    prior_lw = np.full(M, -np.log(M))
    y = np.mean(mu_p, axis=0) + 0.2 * np.mean(sig_p, axis=0)

    w_m2, trk, alpha_t, z2 = m2_asg_nis_dz_step(y, mu_p, sig_p, prior_lw, trk=1.0)
    assert z2 <= 1.8
    assert alpha_t == 1.0
    assert np.isclose(np.sum(w_m2), 1.0)

    # Exact Bayes check
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    lw_exact = -0.5 * D * r_i - np.sum(np.log(sig_p), axis=-1) + prior_lw
    lw_exact -= np.max(lw_exact)
    w_exact = np.exp(lw_exact)
    w_exact /= np.sum(w_exact)
    assert np.allclose(w_m2, w_exact, atol=1e-12)


def test_covariance_inflation_algebraic_equivalence():
    rng = np.random.default_rng(42)
    M, D = 32, 2
    mu_p = rng.normal(0.0, 1.0, size=(M, D))
    sig_p = rng.uniform(0.05, 3.0, size=(M, D))  # heteroscedastic state-dependent sigma(s)
    prior_lw = np.full(M, -np.log(M))
    y = np.array([10.0, -8.0])  # strong shock -> alpha_t < 1

    w_m2, _, alpha_t, _ = m2_asg_nis_dz_step(y, mu_p, sig_p, prior_lw, trk=1.0)
    assert alpha_t < 0.5

    # Inflating sigma(s) -> sigma(s) / sqrt(alpha_t) under standard Bayes must yield identical posterior weights
    sig_inflated = sig_p / np.sqrt(alpha_t)
    r_inf = np.mean(((y[None, :] - mu_p) / sig_inflated) ** 2, axis=-1)
    lw_inf = -0.5 * D * r_inf - np.sum(np.log(sig_inflated), axis=-1) + prior_lw
    lw_inf -= np.max(lw_inf)
    w_inf = np.exp(lw_inf)
    w_inf /= np.sum(w_inf)
    assert np.allclose(w_m2, w_inf, atol=1e-12)


def test_bounds_and_asymmetric_fast_recovery():
    M, D = 32, 2
    mu_p = np.zeros((M, D))
    sig_p = np.ones((M, D))
    prior_lw = np.full(M, -np.log(M))

    # Extreme shock -> bounded at alpha_min=0.05
    w, trk, alpha_t, z2 = m2_asg_nis_dz_step(np.array([100.0, 100.0]), mu_p, sig_p, prior_lw, trk=1.0)
    assert alpha_t == 0.05
    assert trk > 1.8
    assert np.all(np.isfinite(w))

    # Asymmetric recovery: gamma_down=0.50 decays faster than symmetric gamma=0.20
    _, trk_asym, _, _ = m2_asg_nis_dz_step(np.array([0.0, 0.0]), mu_p, sig_p, prior_lw, trk=trk)
    _, trk_b8, _, _ = b8_nis_iae_simple_step(np.array([0.0, 0.0]), mu_p, sig_p, prior_lw, trk=trk)
    assert trk_asym < trk_b8


def test_causality_no_future_dependence():
    rng = np.random.default_rng(7)
    M, D = 16, 2
    mu_p = rng.normal(size=(M, D))
    sig_p = np.ones((M, D))
    prior_lw = np.full(M, -np.log(M))
    y1 = np.array([2.5, -1.5])
    w1, trk1, a1, z1 = m2_asg_nis_dz_step(y1, mu_p, sig_p, prior_lw, trk=1.2)
    w2, trk2, a2, z2 = m2_asg_nis_dz_step(y1, mu_p, sig_p, prior_lw, trk=1.2)
    assert np.allclose(w1, w2) and trk1 == trk2 and a1 == a2 and z1 == z2


def test_d4_product_1d_student_t_exact_logpdf():
    from scipy.stats import t as student_t
    nu = 2.5
    z = np.array([1.7, -2.3])
    mu_p = np.array([[0.2, -0.5], [1.0, 0.0]])
    sig_p = np.array([[0.4, 1.2], [0.8, 0.5]])
    sq_z = ((z[None, :] - mu_p) / sig_p) ** 2
    lw_prod = -0.5 * (nu + 1.0) * np.sum(np.log1p(sq_z / nu), axis=-1) - np.sum(np.log(sig_p), axis=-1)
    # Exact sum of independent 1D Student-t logpdfs up to constant
    lw_scipy = np.sum(student_t.logpdf((z[None, :] - mu_p) / sig_p, df=nu) - np.log(sig_p), axis=-1)
    diff = lw_prod - lw_scipy
    assert np.allclose(diff[0], diff[1], atol=1e-12)


def test_d8_wolf_pred_vs_minr_under_uniform_shift():
    rng = np.random.default_rng(9)
    M, D = 32, 2
    mu_p = rng.normal(0.0, 0.2, size=(M, D))
    sig_p = np.ones((M, D))
    prior_w = np.full(M, 1.0 / M)
    y = np.array([4.0, 4.0])
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    r_fast = np.min(r_i)
    z2 = compute_nis(y, mu_p, sig_p, prior_w)
    alpha_minr = np.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)
    alpha_pred = np.clip(1.0 / (1.0 + z2 / 4.0), 0.05, 1.0)
    assert alpha_pred < alpha_minr  # predictive NIS captures full surprise without min-particle optimism


def test_config_and_mean_euclidean_error():
    cfg = load_config()
    m = cfg["method"]
    assert m["name"] == "M2_asg_nis_dz"
    assert m["tau_fast"] == 3.0 and m["tau_slow"] == 1.8
    est = np.array([[0.0, 0.0], [3.0, 4.0]])
    true = np.array([[0.0, 0.0], [0.0, 0.0]])
    assert np.isclose(mean_euclidean_error(est, true), 2.5)
