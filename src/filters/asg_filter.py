"""Reference NumPy implementation of locked M2_asg_nis_dz and B8_nis_iae_simple."""
import numpy as np
from src.utils.metrics import compute_nis

DEFAULT_TAU_FAST: float = 3.0
DEFAULT_TAU_SLOW: float = 1.8
DEFAULT_GAMMA_UP: float = 0.20
DEFAULT_GAMMA_DOWN: float = 0.50
DEFAULT_C_CAP: float = 25.0
DEFAULT_ALPHA_MIN: float = 0.05
DEFAULT_B8_GAMMA: float = 0.15
EPS_DENOM: float = 1e-6


def _normalize_log_weights(lw: np.ndarray) -> np.ndarray:
    shifted = lw - np.max(lw)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def _apply_covariance_scaling(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    alpha_t: float,
) -> np.ndarray:
    """Scale quadratic Mahalanobis term by alpha_t while preserving log_det(sig_p)."""
    obs_dim = y.shape[-1]
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * obs_dim * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    lw = alpha_t * quad_ll + log_det + prior_lw
    return _normalize_log_weights(lw)


def m2_asg_nis_dz_step(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    trk: float,
    tau_fast: float = DEFAULT_TAU_FAST,
    tau_slow: float = DEFAULT_TAU_SLOW,
    gamma_up: float = DEFAULT_GAMMA_UP,
    gamma_down: float = DEFAULT_GAMMA_DOWN,
    c_cap: float = DEFAULT_C_CAP,
    alpha_min: float = DEFAULT_ALPHA_MIN,
) -> tuple[np.ndarray, float, float, float]:
    """Execute one M2_asg_nis_dz particle reweighting step.

    Returns (posterior_weights, new_trk, alpha_t, z2).
    """
    prior_w = _normalize_log_weights(prior_lw)
    z2 = compute_nis(y, mu_p, sig_p, prior_w)
    z2_clipped = float(np.clip(z2, 1.0, c_cap))

    if z2 > trk:
        new_trk = (1.0 - gamma_up) * trk + gamma_up * z2_clipped
    else:
        new_trk = (1.0 - gamma_down) * trk + gamma_down * z2_clipped

    alpha_fast = float(np.clip(tau_fast / max(z2, EPS_DENOM), alpha_min, 1.0))
    alpha_slow = float(np.clip(1.0 / new_trk, alpha_min, 1.0)) if new_trk > tau_slow else 1.0
    alpha_t = min(alpha_fast, alpha_slow)

    weights = _apply_covariance_scaling(y, mu_p, sig_p, prior_lw, alpha_t)
    return weights, new_trk, alpha_t, z2


def b8_nis_iae_simple_step(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    trk: float,
    gamma: float = DEFAULT_B8_GAMMA,
    c_cap: float = DEFAULT_C_CAP,
    alpha_min: float = DEFAULT_ALPHA_MIN,
) -> tuple[np.ndarray, float, float, float]:
    """Simple NIS-based adaptive covariance scaling baseline (no fast gate, no deadzone)."""
    prior_w = _normalize_log_weights(prior_lw)
    z2 = compute_nis(y, mu_p, sig_p, prior_w)
    new_trk = (1.0 - gamma) * trk + gamma * float(np.clip(z2, 1.0, c_cap))
    alpha_t = float(np.clip(1.0 / max(new_trk, 1.0), alpha_min, 1.0))

    weights = _apply_covariance_scaling(y, mu_p, sig_p, prior_lw, alpha_t)
    return weights, new_trk, alpha_t, z2
