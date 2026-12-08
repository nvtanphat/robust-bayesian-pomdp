"""Reference NumPy implementation of locked M2_asg_nis_dz and strong baseline B8_nis_iae_simple."""
import numpy as np


def compute_nis(y: np.ndarray, mu_p: np.ndarray, sig_p: np.ndarray, prior_w: np.ndarray) -> float:
    """Law-of-Total-Variance Normalized Predictive Innovation z_t^2 (causal pre-assimilation)."""
    mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
    obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
    epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
    return float(np.mean(((y - mu_bar) ** 2) / (obs_var + epi_var + 1e-8)))


def m2_asg_nis_dz_step(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    trk: float,
    tau_fast: float = 3.0,
    tau_slow: float = 1.8,
    gamma_up: float = 0.20,
    gamma_down: float = 0.50,
    c_cap: float = 25.0,
    alpha_min: float = 0.05,
) -> tuple[np.ndarray, float, float, float]:
    """Exact M2_asg_nis_dz particle reweighting step.

    Returns (posterior_weights, new_trk, alpha_t, z2).
    """
    obs_dim = y.shape[-1]
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)

    z2 = compute_nis(y, mu_p, sig_p, prior_w)
    z2_clipped = float(np.clip(z2, 1.0, c_cap))
    if z2 > trk:
        new_trk = (1.0 - gamma_up) * trk + gamma_up * z2_clipped
    else:
        new_trk = (1.0 - gamma_down) * trk + gamma_down * z2_clipped

    alpha_fast = float(np.clip(tau_fast / max(z2, 1e-6), alpha_min, 1.0))
    alpha_slow = float(np.clip(1.0 / new_trk, alpha_min, 1.0)) if new_trk > tau_slow else 1.0
    alpha_t = min(alpha_fast, alpha_slow)

    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * obs_dim * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    lw = alpha_t * quad_ll + log_det + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    return w, new_trk, alpha_t, z2


def b8_nis_iae_simple_step(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    trk: float,
    gamma: float = 0.15,
    c_cap: float = 25.0,
    alpha_min: float = 0.05,
) -> tuple[np.ndarray, float, float, float]:
    """Simple NIS-based adaptive covariance scaling baseline (no fast gate, no deadzone, symmetric EMA)."""
    obs_dim = y.shape[-1]
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)

    z2 = compute_nis(y, mu_p, sig_p, prior_w)
    new_trk = (1.0 - gamma) * trk + gamma * float(np.clip(z2, 1.0, c_cap))
    alpha_t = float(np.clip(1.0 / max(new_trk, 1.0), alpha_min, 1.0))

    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * obs_dim * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    lw = alpha_t * quad_ll + log_det + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    return w, new_trk, alpha_t, z2
