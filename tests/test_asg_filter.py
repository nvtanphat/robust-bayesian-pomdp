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


def test_numpy_m2_matches_kaggle_jax_formula_and_constants():
    """Verify NumPy M2 matches the exact algebraic formula & constants in kaggle/p3o_g12_ld2d/run.py."""
    from src.utils.paths import PROJECT_ROOT
    kaggle_src = (PROJECT_ROOT / "kaggle" / "p3o_g12_ld2d" / "run.py").read_text(encoding="utf-8")
    assert "0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)" in kaggle_src
    assert "0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)" in kaggle_src
    assert "jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)" in kaggle_src
    assert "jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)" in kaggle_src

    rng = np.random.default_rng(123)
    for trk_init in (1.0, 2.4, 8.0):
        M, D = 32, 2
        mu_p = rng.normal(size=(M, D))
        sig_p = rng.uniform(0.1, 2.5, size=(M, D))
        prior_lw = rng.normal(-3.0, 0.4, size=(M,))
        y = rng.normal(2.0, 1.5, size=(D,))

        # Reference inline translation of the JAX kernel snippet
        prior_w = np.exp(prior_lw - np.max(prior_lw))
        prior_w /= np.sum(prior_w)
        mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
        obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
        epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
        z2_ref = float(np.mean(((y - mu_bar) ** 2) / (obs_var + epi_var + 1e-8)))
        s_up = 0.80 * trk_init + 0.20 * np.clip(z2_ref, 1.0, 25.0)
        s_dn = 0.50 * trk_init + 0.50 * np.clip(z2_ref, 1.0, 25.0)
        trk_ref = float(s_up if z2_ref > trk_init else s_dn)
        a_fast = float(np.clip(3.0 / max(z2_ref, 1e-6), 0.05, 1.0))
        a_slow = float(np.clip(1.0 / trk_ref, 0.05, 1.0)) if trk_ref > 1.8 else 1.0
        a_ref = min(a_fast, a_slow)
        r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
        lw_ref = a_ref * (-0.5 * D * r_i) - np.sum(np.log(sig_p), axis=-1) + prior_lw
        w_ref = np.exp(lw_ref - np.max(lw_ref))
        w_ref /= np.sum(w_ref)

        w_np, trk_np, a_np, z2_np = m2_asg_nis_dz_step(y, mu_p, sig_p, prior_lw, trk_init)
        assert np.allclose(w_np, w_ref, atol=1e-12)
        assert np.isclose(trk_np, trk_ref, atol=1e-12)
        assert np.isclose(a_np, a_ref, atol=1e-12)
        assert np.isclose(z2_np, z2_ref, atol=1e-12)


def test_input_validation_errors():
    import pytest
    mu_p = np.zeros((8, 2))
    sig_p = np.ones((8, 2))
    prior_lw = np.full(8, -np.log(8))

    with pytest.raises(ValueError):
        m2_asg_nis_dz_step(np.array([0.0, 0.0, 0.0]), mu_p, sig_p, prior_lw, 1.0)
    with pytest.raises(ValueError):
        m2_asg_nis_dz_step(np.array([0.0, 0.0]), mu_p, -sig_p, prior_lw, 1.0)
    with pytest.raises(ValueError):
        m2_asg_nis_dz_step(np.array([np.nan, 0.0]), mu_p, sig_p, prior_lw, 1.0)
    with pytest.raises(ValueError):
        b8_nis_iae_simple_step(np.array([0.0, 0.0]), mu_p, sig_p, np.zeros(4), 1.0)


def test_statistical_edge_cases():
    from src.utils.metrics import extract_belief_error, holm_bonferroni, paired_ci_and_p
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.0])
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[3] == 0.0 and adj[0] == 0.03 and adj[2] == 0.06 and adj[1] == 0.06

    a = np.array([1.0, 1.0, 1.0])
    mean_d, lo, hi, p = paired_ci_and_p(a, a)
    assert mean_d == 0.0 and lo == 0.0 and hi == 0.0 and p == 1.0

    assert extract_belief_error({"mean_euclidean_error": 1.25}) == 1.25
    assert extract_belief_error({"mean_belief_rmse": 2.5}) == 2.5


def test_demo_and_eval_integration_smoke():
    from demo.visual_comparison import simulate_regime
    b0_e, m2_e, alphas, z2s = simulate_regime("scale_mismatch_3x", seed=0, T=6, M=16)
    assert b0_e.shape == (6,) and m2_e.shape == (6,)
    assert np.all(np.isfinite(alphas)) and np.all(alphas <= 1.0) and np.all(alphas >= 0.05)
    assert np.all(np.isfinite(z2s))
