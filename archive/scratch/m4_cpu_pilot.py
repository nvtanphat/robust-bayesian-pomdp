"""Minimum Decisive CPU Pilot for M4_decision_aware vs M2, M4_eig_only, B8, B2, B0.
Protocol locked in research/protocols/M4_CPU_PILOT_PROTOCOL.md before execution.
"""
import json
import time
import numpy as np
from scipy import stats

from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.utils.metrics import compute_nis
from src.utils.paths import RESULTS_DIR


def obs_sigma(pos: np.ndarray) -> np.ndarray:
    sig = 0.08 + 0.35 * (np.abs(pos[..., 0] - 5.0) ** 2)
    return np.stack([sig, sig], axis=-1)


def belief_policy(mean: np.ndarray, cov_trace_sqrt: float, t: int) -> np.ndarray:
    """Closed-loop active-sensing dual-control policy."""
    if cov_trace_sqrt > 0.45 and t < 16:
        target = np.array([5.0, mean[1]])
    else:
        target = np.array([0.0, 0.0])
    delta = target - mean
    norm = float(np.linalg.norm(delta))
    if norm > 0.50:
        delta = delta * (0.50 / norm)
    return delta


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    M = len(weights)
    pos = (rng.random() + np.arange(M)) / M
    cs = np.cumsum(weights)
    cs[-1] = 1.0
    return np.searchsorted(cs, pos)


def m4_step(
    y: np.ndarray,
    mu_p: np.ndarray,
    sig_p: np.ndarray,
    prior_lw: np.ndarray,
    trk: float,
    t: int,
    use_action_sens: bool = True,
    lam_dec: float = 1.0,
    k_fast: float = 0.50,
    k_slow: float = 0.25,
):
    D = y.shape[0]
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)

    mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
    obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
    epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
    tot_var = obs_var + epi_var + 1e-8
    z2 = float(np.mean(((y - mu_bar) ** 2) / tot_var))

    # Expected information gain proxy
    eig = float(0.5 * np.mean(np.log(tot_var / (obs_var + 1e-8))))

    # Nominal Bayes posterior for action sensitivity (if enabled)
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * D * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    if use_action_sens:
        lw_b = quad_ll + log_det + prior_lw
        lw_b -= np.max(lw_b)
        w_b = np.exp(lw_b)
        w_b /= np.sum(w_b)
        prior_mean = mu_bar
        prior_std = float(np.sqrt(np.sum(epi_var) + 1e-8))
        post_mean = np.sum(w_b[:, None] * mu_p, axis=0)
        post_var = np.sum(w_b[:, None] * ((mu_p - post_mean[None, :]) ** 2))
        post_std = float(np.sqrt(post_var + 1e-8))
        a_prior = belief_policy(prior_mean, prior_std, t)
        a_post = belief_policy(post_mean, post_std, t)
        da = float(np.linalg.norm(a_post - a_prior))
    else:
        da = 1.0

    psi = float(np.tanh(lam_dec * min(eig, 2.0) * min(da, 2.0)))
    tau_fast_eff = 3.0 * (1.0 + k_fast * psi)
    tau_slow_eff = 1.8 * (1.0 + k_slow * psi)

    z2_clip = float(np.clip(z2, 1.0, 25.0))
    new_trk = 0.80 * trk + 0.20 * z2_clip if z2 > trk else 0.50 * trk + 0.50 * z2_clip
    alpha_fast = float(np.clip(tau_fast_eff / max(z2, 1e-6), 0.05, 1.0))
    alpha_slow = float(np.clip(1.0 / new_trk, 0.05, 1.0)) if new_trk > tau_slow_eff else 1.0
    alpha_t = min(alpha_fast, alpha_slow)

    lw = alpha_t * quad_ll + log_det + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w), new_trk, alpha_t


def run_episode(regime: str, filt: str, seed: int, T: int = 30, M: int = 64):
    rng_env = np.random.default_rng(seed * 31 + 5)
    rng_pf = np.random.default_rng(seed * 97 + 11)
    s = np.array([1.5, 2.0]) + rng_env.normal(0.0, 0.8, size=2)
    parts = rng_pf.normal(loc=np.array([1.5, 2.0]), scale=0.8, size=(M, 2))
    lw = np.full(M, -np.log(M))
    trk = 1.0

    total_ret = 0.0
    errs, covs, info_gains = [], [], []
    strip_visits, strip_rejects = 0, 0
    t_start = time.perf_counter()

    for t in range(T):
        w_cur = np.exp(lw - np.max(lw))
        w_cur /= np.sum(w_cur)
        b_mean = np.sum(w_cur[:, None] * parts, axis=0)
        b_var = np.sum(w_cur[:, None] * ((parts - b_mean[None, :]) ** 2), axis=0) + 1e-8
        a = belief_policy(b_mean, float(np.sqrt(np.sum(b_var))), t)

        s = s + a + rng_env.normal(0.0, 0.05, size=2)
        total_ret += float(-np.sum(s ** 2) - 0.1 * np.sum(a ** 2))

        sig_true = obs_sigma(s)
        if regime == "clean":
            y = s + sig_true * rng_env.normal(size=2)
        elif regime == "outlier_20pct":
            y = s + (4.0 * rng_env.normal(size=2) if rng_env.random() < 0.20 else sig_true * rng_env.normal(size=2))
        elif regime == "scale_mismatch_2.5x":
            y = s + (2.5 * sig_true) * rng_env.normal(size=2)
        elif regime == "student_t_df3":
            df = 3.0
            y = s + sig_true * (rng_env.normal(size=2) / np.sqrt(2.0 * rng_env.gamma(df / 2.0, size=2) / df))
        elif regime == "skewed_burst_t5_12":
            if 5 <= t <= 12:
                y = s + 2.0 + (3.5 * sig_true) * rng_env.normal(size=2)
            else:
                y = s + sig_true * rng_env.normal(size=2)
        else:
            raise ValueError(regime)

        parts = parts + a + rng_pf.normal(0.0, 0.06, size=(M, 2))
        sig_p = obs_sigma(parts)

        # Prior variance for info gain
        w_p = np.exp(lw - np.max(lw))
        w_p /= np.sum(w_p)
        m_p = np.sum(w_p[:, None] * parts, axis=0)
        v_prior = np.sum(w_p[:, None] * ((parts - m_p[None, :]) ** 2), axis=0) + 1e-8

        if filt == "B0_standard_bayes":
            r_i = np.mean(((y[None, :] - parts) / sig_p) ** 2, axis=-1)
            lw_u = lw - r_i - np.sum(np.log(sig_p), axis=-1)
            lw_u -= np.max(lw_u)
            w = np.exp(lw_u)
            w /= np.sum(w)
            alpha_t = 1.0
        elif filt == "B2_student_t":
            nu = 2.5
            sq_z = ((y[None, :] - parts) / sig_p) ** 2
            lw_u = -0.5 * (nu + 1.0) * np.sum(np.log1p(sq_z / nu), axis=-1) - np.sum(np.log(sig_p), axis=-1) + lw
            lw_u -= np.max(lw_u)
            w = np.exp(lw_u)
            w /= np.sum(w)
            alpha_t = 1.0
        elif filt == "B8_nis_iae_simple":
            w, trk, alpha_t, _ = b8_nis_iae_simple_step(y, parts, sig_p, lw, trk)
        elif filt == "M2_asg_nis_dz":
            w, trk, alpha_t, _ = m2_asg_nis_dz_step(y, parts, sig_p, lw, trk)
        elif filt == "M4_eig_only":
            w, trk, alpha_t = m4_step(y, parts, sig_p, lw, trk, t, use_action_sens=False)
        elif filt == "M4_decision_aware":
            w, trk, alpha_t = m4_step(y, parts, sig_p, lw, trk, t, use_action_sens=True)
        else:
            raise ValueError(filt)

        lw = np.log(np.maximum(w, 1e-30))
        m_post = np.sum(w[:, None] * parts, axis=0)
        v_post = np.sum(w[:, None] * ((parts - m_post[None, :]) ** 2), axis=0) + 1e-8

        info_gains.append(float(0.5 * np.sum(np.log(v_prior / v_post))))
        errs.append(float(np.linalg.norm(m_post - s)))
        covs.append(float(np.mean(np.abs(s - m_post) / np.sqrt(v_post) <= 1.645)))

        if abs(s[0] - 5.0) < 0.8:
            strip_visits += 1
            if alpha_t < 0.999:
                strip_rejects += 1

        if 1.0 / np.sum(w ** 2) < 0.5 * M:
            idx = systematic_resample(w, rng_pf)
            parts = parts[idx]
            lw = np.full(M, -np.log(M))

    wall = time.perf_counter() - t_start
    return {
        "mean_return": total_ret,
        "mean_euclidean_error": float(np.mean(errs)),
        "info_gain": float(np.sum(info_gains)),
        "light_strip_visit_rate": strip_visits / float(T),
        "frr_strip": (strip_rejects / float(strip_visits)) if strip_visits > 0 else 0.0,
        "cov90": float(np.mean(covs)),
        "success_rate": float(np.linalg.norm(s) < 0.8),
        "wall_sec": wall,
    }


def main():
    regimes = ["clean", "outlier_20pct", "scale_mismatch_2.5x", "student_t_df3", "skewed_burst_t5_12"]
    filters = ["B0_standard_bayes", "B2_student_t", "B8_nis_iae_simple", "M2_asg_nis_dz", "M4_eig_only", "M4_decision_aware"]
    seeds = list(range(200, 230))
    rows = []
    for reg in regimes:
        for f in filters:
            for s in seeds:
                rows.append({"regime": reg, "filter": f, "seed": s, **run_episode(reg, f, s)})

    print("=== M4 DECISION-AWARE CPU PILOT (30 seeds 200..229) ===")
    for reg in regimes:
        print(f"\n[{reg}]")
        for f in filters:
            sub = [r for r in rows if r["regime"] == reg and r["filter"] == f]
            ret = np.mean([r["mean_return"] for r in sub])
            err = np.mean([r["mean_euclidean_error"] for r in sub])
            ig = np.mean([r["info_gain"] for r in sub])
            sv = np.mean([r["light_strip_visit_rate"] for r in sub])
            frr = np.mean([r["frr_strip"] for r in sub])
            cov = np.mean([r["cov90"] for r in sub])
            suc = np.mean([r["success_rate"] for r in sub])
            print(f"  {f:18s} | ret={ret:7.2f} | err={err:.3f} | ig={ig:5.2f} | strip={sv:.3f} | frr={frr:.3f} | cov={cov:.2f} | suc={suc:.2f}")

    # Pre-registered comparisons: M4_decision_aware vs M2 and M4_eig_only
    b0_c = np.array([r["mean_return"] for r in rows if r["regime"] == "clean" and r["filter"] == "B0_standard_bayes"])
    m4_c = np.array([r["mean_return"] for r in rows if r["regime"] == "clean" and r["filter"] == "M4_decision_aware"])
    margin = 0.05 * abs(float(np.mean(b0_c)))
    _, p_ni_2 = stats.ttest_1samp(m4_c - b0_c, -margin)
    p_ni = float(p_ni_2 / 2.0) if np.mean(m4_c - b0_c) > -margin else float(1.0 - p_ni_2 / 2.0)
    print(f"\nClean 5% NI (margin={margin:.2f}): M4-B0={np.mean(m4_c - b0_c):+.2f}, p_ni={p_ni:.3e}")

    print("\n=== PAIRED M4_decision_aware vs M2_asg_nis_dz & M4_eig_only ===")
    for reg in regimes:
        m2_r = np.array([r["mean_return"] for r in rows if r["regime"] == reg and r["filter"] == "M2_asg_nis_dz"])
        m4_r = np.array([r["mean_return"] for r in rows if r["regime"] == reg and r["filter"] == "M4_decision_aware"])
        e4_r = np.array([r["mean_return"] for r in rows if r["regime"] == reg and r["filter"] == "M4_eig_only"])
        m2_ig = np.array([r["info_gain"] for r in rows if r["regime"] == reg and r["filter"] == "M2_asg_nis_dz"])
        m4_ig = np.array([r["info_gain"] for r in rows if r["regime"] == reg and r["filter"] == "M4_decision_aware"])
        _, p_ret = stats.ttest_rel(m4_r, m2_r)
        _, p_eig = stats.ttest_rel(m4_r, e4_r)
        _, p_ig = stats.ttest_rel(m4_ig, m2_ig)
        print(f"  {reg:22s} | ret(M4-M2)={np.mean(m4_r-m2_r):+.2f} (p={p_ret:.3e}) | ret(M4-EIG)={np.mean(m4_r-e4_r):+.2f} (p={p_eig:.3e}) | ig(M4-M2)={np.mean(m4_ig-m2_ig):+.2f} (p={p_ig:.3e})")

    out_p = RESULTS_DIR / "m4_cpu_pilot_results.json"
    out_p.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print("Saved", out_p)


if __name__ == "__main__":
    main()
