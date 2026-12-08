"""Shared mathematical, error, and statistical utilities."""
import math
import numpy as np
from scipy import stats

EPS_VAR: float = 1e-8


def compute_nis(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_w: np.ndarray,
    eps_var: float = EPS_VAR,
) -> float:
    """Compute Law-of-Total-Variance Normalized Predictive Innovation z_t^2 (causal pre-assimilation)."""
    mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
    obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
    epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
    return float(np.mean(((y - mu_bar) ** 2) / (obs_var + epi_var + eps_var)))


def mean_euclidean_error(estimated_means: np.ndarray, true_states: np.ndarray) -> float:
    """Compute mean Euclidean distance ||mu_t - s_t||_2 across timesteps/trajectories.

    Note: Historical G0-G12 raw JSON files store this quantity under the key
    `mean_belief_rmse`; this helper clarifies the exact geometric definition.
    """
    return float(np.mean(np.linalg.norm(estimated_means - true_states, axis=-1)))


def extract_belief_error(record: dict) -> float:
    """Read belief error from JSON record, supporting both new and historical G0-G12 keys."""
    if "mean_euclidean_error" in record:
        return float(record["mean_euclidean_error"])
    return float(record["mean_belief_rmse"])


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni multiple-testing correction."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def paired_ci_and_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci95_low, ci95_high, two_sided_paired_t_p)."""
    diff = a - b
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_lo, ci_hi = mean - t_crit * se, mean + t_crit * se
    if sd == 0.0:
        p = 1.0
    else:
        _, p_raw = stats.ttest_rel(a, b)
        p = float(p_raw)
    return mean, ci_lo, ci_hi, p
