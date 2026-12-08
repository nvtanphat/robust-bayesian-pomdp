"""Minimum Decisive CPU Pilot for M3_epistemic_comp (Proposition 6) vs M2, B4, B8, B0.
Protocol locked in research/protocols/M3_CPU_PILOT_PROTOCOL.md before execution.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.utils.metrics import compute_nis
from src.utils.paths import RESULTS_DIR


def obs_model(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.stack([s[..., 0] + 0.3 * np.sin(s[..., 1]), s[..., 1] + 0.3 * np.cos(s[..., 0])], axis=-1)
    sig = 0.08 + 0.40 * (np.abs(s[..., 0] - 4.0) ** 2)
    return mu, np.stack([sig, sig], axis=-1)


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    M = len(weights)
    pos = (rng.random() + np.arange(M)) / M
    cs = np.cumsum(weights)
    cs[-1] = 1.0
    return np.searchsorted(cumsum := cs, pos)


def b4_iae_step(y, mu_p, sig_p, prior_lw, trk):
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    r_mean = float(np.sum(prior_w * r_i))
    new_trk = 0.85 * trk + 0.15 * float(np.clip(r_mean, 1.0, 25.0))
    alpha_t = float(np.clip(1.0 / max(new_trk, 1.0), 0.05, 1.0))
    lw = alpha_t * (-0.5 * y.shape[0] * r_i) - np.sum(np.log(sig_p), axis=-1) + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w), new_trk, alpha_t


def m3_epistemic_comp_step(y, mu_p, sig_p, prior_lw, trk, rho_min: float = 0.25):
    obs_dim = y.shape[0]
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)
    mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
    obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
    epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
    tot_var = obs_var + epi_var + 1e-8
    z2 = float(np.mean(((y - mu_bar) ** 2) / tot_var))
    rho_bar = float(np.mean(obs_var / tot_var))
    c2_hat = 1.0 + (z2 - 1.0) / max(rho_bar, rho_min)
    c2_clip = float(np.clip(c2_hat, 1.0, 25.0))
    new_trk = 0.80 * trk + 0.20 * c2_clip if c2_hat > trk else 0.50 * trk + 0.50 * c2_clip
    alpha_fast = float(np.clip(3.0 / max(z2, 1e-6), 0.05, 1.0))
    alpha_slow = float(np.clip(1.0 / new_trk, 0.05, 1.0)) if new_trk > 1.8 else 1.0
    alpha_t = min(alpha_fast, alpha_slow)
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    lw = alpha_t * (-0.5 * obs_dim * r_i) - np.sum(np.log(sig_p), axis=-1) + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w), new_trk, alpha_t


def run_episode(regime: str, filt: str, seed: int, T: int = 40, M: int = 64):
    rng_data = np.random.default_rng(seed * 100 + 7)
    rng_pf = np.random.default_rng(seed * 1000 + 13)
    x = np.array([0.0, 1.0])
    parts = rng_pf.normal(loc=x, scale=0.8, size=(M, 2))
    lw = np.full(M, -np.log(M))
    trk = 1.0

    errs, covs, alphas = [], [], []
    for t in range(T):
        a = np.array([0.18, -0.02]) if t < 22 else np.array([-0.15, -0.03])
        x = x + a + rng_data.normal(0.0, 0.06, size=2)
        mu_t, sig_t = obs_model(x)
        if regime == "clean":
            y = mu_t + sig_t * rng_data.normal(size=2)
        elif regime == "scale_2.5x":
            y = mu_t + (2.5 * sig_t) * rng_data.normal(size=2)
        elif regime == "scale_5x":
            y = mu_t + (5.0 * sig_t) * rng_data.normal(size=2)
        elif regime == "step_shift_1x_to_3.5x_t15":
            mult = 3.5 if t >= 15 else 1.0
            y = mu_t + (mult * sig_t) * rng_data.normal(size=2)
        elif regime == "impulse_outlier_15pct":
            if rng_data.random() < 0.15:
                y = mu_t + 8.0 * rng_data.normal(size=2)
            else:
                y = mu_t + sig_t * rng_data.normal(size=2)
        else:
            raise ValueError(regime)

        parts = parts + a + rng_pf.normal(0.0, 0.08, size=(M, 2))
        mu_p, sig_p = obs_model(parts)
        if filt == "B0_standard_bayes":
            r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
            lw_u = lw - r_i - np.sum(np.log(sig_p), axis=-1)
            lw_u -= np.max(lw_u)
            w = np.exp(lw_u)
            w /= np.sum(w)
            alpha_t = 1.0
        elif filt == "B4_iae_scale":
            w, trk, alpha_t = b4_iae_step(y, mu_p, sig_p, lw, trk)
        elif filt == "B8_nis_iae_simple":
            w, trk, alpha_t, _ = b8_nis_iae_simple_step(y, mu_p, sig_p, lw, trk)
        elif filt == "M2_asg_nis_dz":
            w, trk, alpha_t, _ = m2_asg_nis_dz_step(y, mu_p, sig_p, lw, trk)
        elif filt == "M3_epistemic_comp":
            w, trk, alpha_t = m3_epistemic_comp_step(y, mu_p, sig_p, lw, trk)
        else:
            raise ValueError(filt)

        lw = np.log(np.maximum(w, 1e-30))
        mean_est = np.sum(w[:, None] * parts, axis=0)
        var_est = np.sum(w[:, None] * ((parts - mean_est[None, :]) ** 2), axis=0) + 1e-8
        errs.append(float(np.linalg.norm(mean_est - x)))
        z_state = np.abs(x - mean_est) / np.sqrt(var_est)
        covs.append(float(np.mean(z_state <= 1.645)))
        alphas.append(alpha_t)

        if 1.0 / np.sum(w ** 2) < 0.5 * M:
            idx = systematic_resample(w, rng_pf)
            parts = parts[idx]
            lw = np.full(M, -np.log(M))

    return {
        "mean_euclidean_error": float(np.mean(errs)),
        "cov90": float(np.mean(covs)),
        "trigger_rate": float(np.mean(np.array(alphas) < 0.999)),
    }


def main():
    regimes = ["clean", "scale_2.5x", "scale_5x", "step_shift_1x_to_3.5x_t15", "impulse_outlier_15pct"]
    filters = ["B0_standard_bayes", "B4_iae_scale", "B8_nis_iae_simple", "M2_asg_nis_dz", "M3_epistemic_comp"]
    seeds = list(range(100, 120))
    rows = []
    for reg in regimes:
        for f in filters:
            for s in seeds:
                rows.append({"regime": reg, "filter": f, "seed": s, **run_episode(reg, f, s)})

    print("=== M3 CPU PILOT (20 independent seeds 100..119) ===")
    for reg in regimes:
        parts = []
        for f in filters:
            sub = [r for r in rows if r["regime"] == reg and r["filter"] == f]
            err = np.mean([r["mean_euclidean_error"] for r in sub])
            cov = np.mean([r["cov90"] for r in sub])
            trg = np.mean([r["trigger_rate"] for r in sub])
            parts.append(f"{f[:9]}={err:.3f}(c={cov:.2f},t={trg:.2f})")
        print(f"  {reg:26s} | " + " | ".join(parts))

    # Pre-registered GO/NO-GO checks
    b0_c = np.array([r["mean_euclidean_error"] for r in rows if r["regime"] == "clean" and r["filter"] == "B0_standard_bayes"])
    m2_c = np.array([r["mean_euclidean_error"] for r in rows if r["regime"] == "clean" and r["filter"] == "M2_asg_nis_dz"])
    m3_c = np.array([r["mean_euclidean_error"] for r in rows if r["regime"] == "clean" and r["filter"] == "M3_epistemic_comp"])
    margin = 0.05 * float(np.mean(b0_c))
    diff_m3_b0 = m3_c - b0_c
    _, p_ni_2 = stats.ttest_1samp(diff_m3_b0, margin)
    p_ni = float(p_ni_2 / 2.0) if np.mean(diff_m3_b0) < margin else float(1.0 - p_ni_2 / 2.0)
    print(f"\nClean NI (5% margin={margin:.4f}): M3-B0={np.mean(diff_m3_b0):+.4f}, p_ni={p_ni:.4e}; M3-M2={np.mean(m3_c - m2_c):+.4f}")

    for reg in regimes[1:]:
        m2_r = np.array([r["mean_euclidean_error"] for r in rows if r["regime"] == reg and r["filter"] == "M2_asg_nis_dz"])
        m3_r = np.array([r["mean_euclidean_error"] for r in rows if r["regime"] == reg and r["filter"] == "M3_epistemic_comp"])
        rel = 100.0 * (np.mean(m3_r) - np.mean(m2_r)) / np.mean(m2_r)
        _, p_t = stats.ttest_rel(m3_r, m2_r)
        print(f"  {reg:26s}: M3 vs M2 = {rel:+.2f}% (p={p_t:.4e})")

    out_p = RESULTS_DIR / "m3_cpu_pilot_results.json"
    out_p.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print("Saved", out_p)


if __name__ == "__main__":
    main()
