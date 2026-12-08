"""G11 Calibration Benchmark (Local CPU): Exact M2_asg_nis_dz + B8_nis_iae_simple + B0..B7 + Oracle (10 seeds)."""
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.evaluation.g8_calibration import (
    ess_bisect, obs_params, step_ssm, systematic_resample, weighted_crps_1d, weighted_energy_score, weighted_w1_1d
)
from src.utils.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "g11_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_filter_step(filter_name, y, parts, prior_lw, trk, regime):
    M, D = len(parts), 2
    mu_p, sig_p = obs_params(parts)
    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * D * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    nom_ll = quad_ll + log_det - 0.5 * D * np.log(2.0 * np.pi)
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)
    r_fast = float(np.min(r_i))
    r_mean = float(np.sum(prior_w * r_i))

    if filter_name == "M2_asg_nis_dz":
        w, new_trk, _, _ = m2_asg_nis_dz_step(y, mu_p, sig_p, prior_lw, trk)
        return w, new_trk
    elif filter_name == "B8_nis_iae_simple":
        w, new_trk, _, _ = b8_nis_iae_simple_step(y, mu_p, sig_p, prior_lw, trk)
        return w, new_trk

    if filter_name == "B0_standard_bayes":
        lw, new_trk = quad_ll + log_det + prior_lw, trk
    elif filter_name == "B1_fixed_tempered":
        lw, new_trk = 0.25 * (quad_ll + log_det) + prior_lw, trk
    elif filter_name == "B2_student_t":
        nu = 2.5
        lw, new_trk = -0.5 * (nu + D) * np.log1p((D * r_i) / nu) + log_det + prior_lw, trk
    elif filter_name == "B3_beta_div":
        beta = 0.2
        p_beta = np.exp(beta * nom_ll)
        int_term = ((2.0 * np.pi) ** (-0.5 * beta * D)) * ((1.0 + beta) ** (-0.5 * D)) * np.prod(sig_p ** (-beta), axis=-1)
        lw, new_trk = (p_beta / beta) - (int_term / (1.0 + beta)) + prior_lw, trk
    elif filter_name == "B4_iae_scale":
        s_new = 0.85 * trk + 0.15 * np.clip(r_mean, 1.0, 25.0)
        alpha_t = 1.0 / max(s_new, 1.0)
        lw, new_trk = alpha_t * quad_ll + log_det + prior_lw, s_new
    elif filter_name == "B5_ess_tempering":
        alpha_t = ess_bisect(quad_ll + log_det, prior_lw, M)
        lw, new_trk = alpha_t * (quad_ll + log_det) + prior_lw, trk
    elif filter_name == "B7_wolf_imq":
        alpha_t = np.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)
        lw, new_trk = alpha_t * quad_ll + log_det + prior_lw, trk
    elif filter_name.startswith("Oracle"):
        if regime == "scale_mismatch_3x":
            lw = (1.0 / 9.0) * quad_ll + log_det + prior_lw
        elif regime == "unseen_scale_mismatch_4x":
            lw = (1.0 / 16.0) * quad_ll + log_det + prior_lw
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


def run_g11_calibration(n_seeds=10, n_episodes=15, T=20, M=128, M_ref=2048):
    regimes = ["clean", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x", "unseen_scale_mismatch_4x", "unseen_burst_4x_t6_12"]
    filters = [
        "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",
        "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B8_nis_iae_simple", "M2_asg_nis_dz", "Oracle_M128"
    ]
    cov_levels = [0.50, 0.80, 0.90, 0.95]
    seed_results = {reg: {f: [] for f in filters} for reg in regimes}

    for reg in regimes:
        for seed in range(n_seeds):
            # Shared ground-truth trajectories per (reg, seed)
            rng_gt = np.random.default_rng(2000 * seed + 13)
            # Separate per-filter RNG streams so filters do not share particle random draws
            rng_filters = {f: np.random.default_rng(500000 + seed * 1000 + idx) for idx, f in enumerate(filters)}
            rng_ref = np.random.default_rng(900000 + seed)
            acc = {f: {"rmse": [], "mae": [], "crps": [], "es": [], "w1": [], "cov": {c: [] for c in cov_levels}, "w90": [], "ms": 0.0, "steps": 0} for f in filters}

            for ep in range(n_episodes):
                s = rng_gt.normal(0.0, 0.5, size=2)
                init_cloud = rng_gt.normal(0.0, 0.5, size=(M, 2))
                parts_map = {f: init_cloud.copy() for f in filters}
                w_map = {f: np.full(M, 1.0 / M) for f in filters}
                trk_map = {f: 1.0 for f in filters}
                ref_parts = rng_ref.normal(0.0, 0.5, size=(M_ref, 2))
                ref_w = np.full(M_ref, 1.0 / M_ref)

                for t in range(1, T + 1):
                    s = step_ssm(rng_gt, s, t)
                    mu_t, sig_t = obs_params(s)
                    if reg == "clean":
                        y = mu_t + sig_t * rng_gt.normal(size=2)
                    elif reg == "outlier_20pct":
                        y = mu_t + (3.0 * rng_gt.normal(size=2) if rng_gt.uniform() < 0.20 else sig_t * rng_gt.normal(size=2))
                    elif reg == "student_t_df2.5":
                        y = mu_t + sig_t * rng_gt.standard_t(2.5, size=2)
                    elif reg == "scale_mismatch_3x":
                        y = mu_t + (3.0 * sig_t) * rng_gt.normal(size=2)
                    elif reg == "unseen_scale_mismatch_4x":
                        y = mu_t + (4.0 * sig_t) * rng_gt.normal(size=2)
                    elif reg == "unseen_burst_4x_t6_12":
                        mult = 4.0 if (6 <= t <= 12) else 1.0
                        y = mu_t + (mult * sig_t) * rng_gt.normal(size=2)

                    ref_idx = systematic_resample(rng_ref, ref_w)
                    ref_parts = step_ssm(rng_ref, ref_parts[ref_idx], t)
                    ref_w, _ = run_filter_step("Oracle_ref", y, ref_parts, np.full(M_ref, -np.log(M_ref)), 1.0, reg)

                    for f in filters:
                        fr = rng_filters[f]
                        t0 = time.perf_counter()
                        idx = systematic_resample(fr, w_map[f])
                        parts_map[f] = step_ssm(fr, parts_map[f][idx], t)
                        w_map[f], trk_map[f] = run_filter_step(f, y, parts_map[f], np.full(M, -np.log(M)), trk_map[f], reg)
                        acc[f]["ms"] += (time.perf_counter() - t0) * 1000.0
                        acc[f]["steps"] += 1

                        p, w = parts_map[f], w_map[f]
                        mean_p = np.sum(w[:, None] * p, axis=0)
                        acc[f]["rmse"].append(float(np.linalg.norm(mean_p - s)))
                        acc[f]["mae"].append(float(np.mean(np.abs(mean_p - s))))
                        acc[f]["crps"].append(0.5 * (weighted_crps_1d(p[:, 0], w, s[0]) + weighted_crps_1d(p[:, 1], w, s[1])))
                        acc[f]["es"].append(weighted_energy_score(p, w, s))
                        acc[f]["w1"].append(0.5 * (weighted_w1_1d(p[:, 0], w, ref_parts[:, 0], ref_w) + weighted_w1_1d(p[:, 1], w, ref_parts[:, 1], ref_w)))
                        for c in cov_levels:
                            aq = (1.0 - c) / 2.0
                            cov_d, w90 = [], []
                            for d in range(2):
                                od = np.argsort(p[:, d])
                                cw = np.cumsum(w[od])
                                lo = np.interp(aq, cw, p[od, d])
                                hi = np.interp(1.0 - aq, cw, p[od, d])
                                cov_d.append(float(lo <= s[d] <= hi))
                                if c == 0.90:
                                    w90.append(float(hi - lo))
                            acc[f]["cov"][c].append(float(np.mean(cov_d)))
                            if c == 0.90:
                                acc[f]["w90"].append(float(np.mean(w90)))

            for f in filters:
                covs = {str(int(c * 100)): float(np.mean(acc[f]["cov"][c])) for c in cov_levels}
                cal_err = float(np.mean([abs(covs[str(int(c * 100))] - c) for c in cov_levels]))
                seed_results[reg][f].append({
                    "seed": seed,
                    "rmse": float(np.mean(acc[f]["rmse"])),
                    "mae": float(np.mean(acc[f]["mae"])),
                    "crps": float(np.mean(acc[f]["crps"])),
                    "energy_score": float(np.mean(acc[f]["es"])),
                    "w1_to_ref": float(np.mean(acc[f]["w1"])),
                    "sharpness_w90": float(np.mean(acc[f]["w90"])),
                    "cal_error": cal_err,
                    "ms_per_step": float(acc[f]["ms"] / acc[f]["steps"]),
                    **{f"cov_{k}": v for k, v in covs.items()},
                })

    summary = {}
    for reg in regimes:
        summary[reg] = {}
        for f in filters:
            keys = [k for k in seed_results[reg][f][0] if k != "seed"]
            summary[reg][f] = {}
            for k in keys:
                vals = np.array([m[k] for m in seed_results[reg][f]])
                sd = float(np.std(vals, ddof=1))
                summary[reg][f][k] = {
                    "mean": float(np.mean(vals)),
                    "sd": sd,
                    "ci95": float(2.262 * sd / np.sqrt(n_seeds)),
                }
    return {"seed_results": seed_results, "summary": summary}


if __name__ == "__main__":
    t0 = time.monotonic()
    res = run_g11_calibration()
    out = {"wall_sec": round(time.monotonic() - t0, 2), **res}
    (OUT_DIR / "g11_calibration_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("G11 CALIBRATION DONE in", out["wall_sec"], "s")
    for reg, fms in res["summary"].items():
        print(f"\n=== {reg} ===")
        for f, m in fms.items():
            print(f"  {f:18s}: RMSE={m['rmse']['mean']:.3f}±{m['rmse']['ci95']:.3f} CRPS={m['crps']['mean']:.3f} ES={m['energy_score']['mean']:.3f} cov90={m['cov_90']['mean']:.3f} w90={m['sharpness_w90']['mean']:.3f} calErr={m['cal_error']['mean']:.3f}")
