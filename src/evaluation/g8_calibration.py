"""G8 Bayesian Posterior Quality & Calibration Benchmark (Synthetic Heteroscedastic & Nonlinear SSM)."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "g8_calibration"
FIG_DIR = ROOT / "research" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def systematic_resample(rng, weights):
    M = len(weights)
    pos = (rng.uniform() + np.arange(M)) / M
    cs = np.cumsum(weights)
    cs[-1] = 1.0
    return np.searchsorted(cs, pos)


def weighted_crps_1d(samples, weights, truth):
    # CRPS(F, y) = E|X - y| - 0.5 E|X - X'|
    term1 = np.sum(weights * np.abs(samples - truth))
    diff = np.abs(samples[:, None] - samples[None, :])
    term2 = 0.5 * np.sum((weights[:, None] * weights[None, :]) * diff)
    return float(term1 - term2)


def weighted_energy_score(samples, weights, truth):
    # ES(F, y) = E||X - y|| - 0.5 E||X - X'||
    term1 = np.sum(weights * np.linalg.norm(samples - truth[None, :], axis=-1))
    diff = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=-1)
    term2 = 0.5 * np.sum((weights[:, None] * weights[None, :]) * diff)
    return float(term1 - term2)


def weighted_w1_1d(s1, w1, s2, w2):
    # Empirical 1D Wasserstein-1 via quantile grid
    qs = np.linspace(0.01, 0.99, 50)
    o1, o2 = np.argsort(s1), np.argsort(s2)
    q1 = np.interp(qs, np.cumsum(w1[o1]), s1[o1])
    q2 = np.interp(qs, np.cumsum(w2[o2]), s2[o2])
    return float(np.mean(np.abs(q1 - q2)))


def step_ssm(rng, s, t):
    # 2D nonlinear heteroscedastic SSM
    # s: (..., 2)
    x0 = 0.92 * s[..., 0] + 0.25 * np.sin(0.3 * t) + 0.15 * np.tanh(s[..., 1])
    x1 = 0.90 * s[..., 1] - 0.15 * np.cos(0.25 * t) + 0.10 * s[..., 0]
    nxt = np.stack([x0, x1], axis=-1)
    return nxt + rng.normal(0.0, 0.15, size=nxt.shape)


def obs_params(s):
    # Heteroscedastic observation model: high precision near x0 = 2.0, noisy elsewhere
    mu = s
    sig = np.sqrt(0.6 * (s[..., 0:1] - 2.0) ** 2 + 0.04)
    return mu, np.concatenate([sig, sig], axis=-1)


def ess_bisect(nom_ll, prior_lw, M):
    target = 0.50 * M
    def ess_at(a):
        lw = a * nom_ll + prior_lw
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
        return 1.0 / np.sum(w ** 2)
    if ess_at(1.0) >= target:
        return 1.0
    lo, hi = 0.05, 1.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if ess_at(mid) >= target:
            lo = mid
        else:
            hi = mid
    return lo


def filter_update(filter_name, y, parts, prior_lw, trk, regime):
    M = len(parts)
    D = 2
    mu_p, sig_p = obs_params(parts)
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * D * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    nom_ll = quad_ll + log_det - 0.5 * D * np.log(2.0 * np.pi)
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)
    r_fast = float(np.min(r_i))
    r_mean = float(np.sum(prior_w * r_i))

    if filter_name == "B0_standard_bayes":
        lw = quad_ll + log_det + prior_lw
        new_trk = trk
    elif filter_name == "B1_fixed_tempered":
        lw = 0.25 * (quad_ll + log_det) + prior_lw
        new_trk = trk
    elif filter_name == "B2_student_t":
        nu = 2.5
        lw = -0.5 * (nu + D) * np.log1p((D * r_i) / nu) + log_det + prior_lw
        new_trk = trk
    elif filter_name == "B3_beta_div":
        beta = 0.2
        p_beta = np.exp(beta * nom_ll)
        int_term = ((2.0 * np.pi) ** (-0.5 * beta * D)) * ((1.0 + beta) ** (-0.5 * D)) * np.prod(sig_p ** (-beta), axis=-1)
        lw = (p_beta / beta) - (int_term / (1.0 + beta)) + prior_lw
        new_trk = trk
    elif filter_name == "B4_iae_scale":
        s_new = 0.85 * trk + 0.15 * np.clip(r_mean, 1.0, 25.0)
        alpha_t = 1.0 / max(s_new, 1.0)
        lw = alpha_t * quad_ll + log_det + prior_lw
        new_trk = s_new
    elif filter_name == "B5_ess_tempering":
        alpha_t = ess_bisect(quad_ll + log_det, prior_lw, M)
        lw = alpha_t * (quad_ll + log_det) + prior_lw
        new_trk = trk
    elif filter_name == "B7_wolf_imq":
        alpha_t = np.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)
        lw = alpha_t * quad_ll + log_det + prior_lw
        new_trk = trk
    elif filter_name == "M1_asg_v2":
        if r_fast > trk:
            s_new = 0.80 * trk + 0.20 * min(r_fast, 16.0)
        else:
            s_new = 0.50 * trk + 0.50 * max(1.0, r_fast)
        S_t = max(r_fast, s_new)
        alpha_t = np.clip(2.0 / max(S_t, 1e-6), 0.05, 1.0)
        lw = alpha_t * quad_ll + log_det + prior_lw
        new_trk = s_new
    elif filter_name.startswith("Oracle"):
        if regime == "scale_mismatch_3x":
            lw = (1.0 / 9.0) * quad_ll + log_det + prior_lw
        elif regime == "student_t_df2.5":
            nu = 2.5
            lw = -0.5 * (nu + D) * np.log1p((D * r_i) / nu) + log_det + prior_lw
        else:
            lw = quad_ll + log_det + prior_lw
        new_trk = trk
    else:
        raise ValueError(filter_name)

    lw = lw - np.max(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    return w, new_trk


def run_g8(n_seeds=5, n_episodes=15, T=20, M=128, M_ref=2048):
    regimes = ["clean", "outlier_15pct", "student_t_df2.5", "scale_mismatch_3x"]
    filters = [
        "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",
        "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "M1_asg_v2", "Oracle_M128"
    ]
    cov_levels = [0.50, 0.80, 0.90, 0.95]
    summary = {}

    for reg in regimes:
        summary[reg] = {}
        # Accumulators per filter across seeds
        seed_metrics = {f: [] for f in filters}
        for seed in range(n_seeds):
            rng_data = np.random.default_rng(1000 * seed + 7)
            acc = {f: {"rmse": [], "mae": [], "crps": [], "es": [], "w1": [], "std": [], "err_dim0": [], "cov": {c: [] for c in cov_levels}, "width90": [], "ms": 0.0, "steps": 0} for f in filters}
            for ep in range(n_episodes):
                s = rng_data.normal(0.0, 0.5, size=2)
                # Init particles for all filters + Oracle_ref
                parts_map = {f: rng_data.normal(0.0, 0.5, size=(M, 2)) for f in filters}
                w_map = {f: np.full(M, 1.0 / M) for f in filters}
                trk_map = {f: 1.0 for f in filters}
                ref_parts = rng_data.normal(0.0, 0.5, size=(M_ref, 2))
                ref_w = np.full(M_ref, 1.0 / M_ref)

                for t in range(1, T + 1):
                    s = step_ssm(rng_data, s, t)
                    mu_t, sig_t = obs_params(s)
                    if reg == "clean":
                        y = mu_t + sig_t * rng_data.normal(size=2)
                    elif reg == "outlier_15pct":
                        y = mu_t + (3.0 * rng_data.normal(size=2) if rng_data.uniform() < 0.15 else sig_t * rng_data.normal(size=2))
                    elif reg == "student_t_df2.5":
                        y = mu_t + sig_t * rng_data.standard_t(2.5, size=2)
                    elif reg == "scale_mismatch_3x":
                        y = mu_t + (3.0 * sig_t) * rng_data.normal(size=2)

                    # Reference posterior Oracle_M_ref
                    ref_idx = systematic_resample(rng_data, ref_w)
                    ref_parts = step_ssm(rng_data, ref_parts[ref_idx], t)
                    ref_w, _ = filter_update("Oracle_ref", y, ref_parts, np.full(M_ref, -np.log(M_ref)), 1.0, reg)

                    for f in filters:
                        f_rng = np.random.default_rng(seed * 100000 + ep * 100 + t)
                        t0 = time.perf_counter()
                        idx = systematic_resample(f_rng, w_map[f])
                        parts_map[f] = step_ssm(f_rng, parts_map[f][idx], t)
                        w_map[f], trk_map[f] = filter_update(f, y, parts_map[f], np.full(M, -np.log(M)), trk_map[f], reg)
                        acc[f]["ms"] += (time.perf_counter() - t0) * 1000.0
                        acc[f]["steps"] += 1

                        p = parts_map[f]
                        w = w_map[f]
                        mean_p = np.sum(w[:, None] * p, axis=0)
                        std_p = np.sqrt(np.sum(w[:, None] * ((p - mean_p) ** 2), axis=0) + 1e-12)
                        acc[f]["rmse"].append(float(np.linalg.norm(mean_p - s)))
                        acc[f]["mae"].append(float(np.mean(np.abs(mean_p - s))))
                        acc[f]["crps"].append(0.5 * (weighted_crps_1d(p[:, 0], w, s[0]) + weighted_crps_1d(p[:, 1], w, s[1])))
                        acc[f]["es"].append(weighted_energy_score(p, w, s))
                        acc[f]["w1"].append(0.5 * (weighted_w1_1d(p[:, 0], w, ref_parts[:, 0], ref_w) + weighted_w1_1d(p[:, 1], w, ref_parts[:, 1], ref_w)))
                        acc[f]["std"].append(float(np.mean(std_p)))
                        acc[f]["err_dim0"].append(float(np.abs(mean_p[0] - s[0])))

                        # Weighted quantile coverage across both marginals
                        for c in cov_levels:
                            alpha_q = (1.0 - c) / 2.0
                            cov_d = []
                            w90 = []
                            for d in range(2):
                                ord_d = np.argsort(p[:, d])
                                cw = np.cumsum(w[ord_d])
                                lo = np.interp(alpha_q, cw, p[ord_d, d])
                                hi = np.interp(1.0 - alpha_q, cw, p[ord_d, d])
                                cov_d.append(float(lo <= s[d] <= hi))
                                if c == 0.90:
                                    w90.append(float(hi - lo))
                            acc[f]["cov"][c].append(float(np.mean(cov_d)))
                            if c == 0.90:
                                acc[f]["width90"].append(float(np.mean(w90)))

            for f in filters:
                covs = {str(int(c * 100)): float(np.mean(acc[f]["cov"][c])) for c in cov_levels}
                cal_err = float(np.mean([abs(covs[str(int(c * 100))] - c) for c in cov_levels]))
                rho, _ = stats.spearmanr(acc[f]["std"], acc[f]["err_dim0"])
                seed_metrics[f].append({
                    "rmse": float(np.mean(acc[f]["rmse"])),
                    "mae": float(np.mean(acc[f]["mae"])),
                    "crps": float(np.mean(acc[f]["crps"])),
                    "energy_score": float(np.mean(acc[f]["es"])),
                    "w1_to_ref": float(np.mean(acc[f]["w1"])),
                    "sharpness_w90": float(np.mean(acc[f]["width90"])),
                    "cal_error": cal_err,
                    "unc_err_spearman": float(rho),
                    "ms_per_step": float(acc[f]["ms"] / acc[f]["steps"]),
                    **{f"cov_{k}": v for k, v in covs.items()},
                })

        for f in filters:
            keys = seed_metrics[f][0].keys()
            summary[reg][f] = {
                k: {
                    "mean": float(np.mean([m[k] for m in seed_metrics[f]])),
                    "sd": float(np.std([m[k] for m in seed_metrics[f]], ddof=1)),
                }
                for k in keys
            }

    # Plot G8 Calibration & Sharpness Figure
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)
    plot_filters = ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div", "B4_iae_scale", "B7_wolf_imq", "M1_asg_v2", "Oracle_M128"]
    levels = [50, 80, 90, 95]
    for f in plot_filters:
        ys = [summary["scale_mismatch_3x"][f][f"cov_{c}"]["mean"] for c in levels]
        axes[0].plot([l / 100.0 for l in levels], ys, marker="o", label=f)
    axes[0].plot([0.5, 0.95], [0.5, 0.95], "k--", label="Ideal")
    axes[0].set_xlabel("Nominal Credible Level")
    axes[0].set_ylabel("Empirical Coverage")
    axes[0].set_title("G8 Calibration Under Scale Mismatch 3x")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    # Panel B: Energy Score across regimes
    x = np.arange(len(plot_filters))
    w_bar = 0.20
    for i, reg in enumerate(regimes):
        es_vals = [summary[reg][f]["energy_score"]["mean"] for f in plot_filters]
        axes[1].bar(x + (i - 1.5) * w_bar, es_vals, w_bar, label=reg)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plot_filters, rotation=28, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Energy Score (lower is better)")
    axes[1].set_title("G8 Multivariate Energy Score Across Regimes")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "g8_calibration_energy.png")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    t0 = time.monotonic()
    res = run_g8()
    out = {"wall_sec": round(time.monotonic() - t0, 2), "summary": res}
    (OUT_DIR / "g8_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("G8 DONE in", out["wall_sec"], "s")
    for reg, fms in res.items():
        print(f"\n=== {reg} ===")
        for f, m in fms.items():
            print(f"  {f:18s}: RMSE={m['rmse']['mean']:.3f} CRPS={m['crps']['mean']:.3f} ES={m['energy_score']['mean']:.3f} W1={m['w1_to_ref']['mean']:.3f} cov90={m['cov_90']['mean']:.3f} w90={m['sharpness_w90']['mean']:.3f} calErr={m['cal_error']['mean']:.3f}")
