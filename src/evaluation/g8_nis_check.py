"""Exploratory G8 check: Total-Variance-Normalized Predictive Innovation (NIS) z_t^2 vs M1_asg_v2 and B4_iae_scale."""
import json
import time
from pathlib import Path
import numpy as np
from src.evaluation.g8_calibration import (
    filter_update, obs_params, step_ssm, systematic_resample, weighted_crps_1d, weighted_energy_score, weighted_w1_1d
)
from src.utils.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "g8_calibration"


def nis_asg_update(y, parts, prior_lw, trk):
    D = 2
    mu_p, sig_p = obs_params(parts)
    prior_w = np.exp(prior_lw - np.max(prior_lw))
    prior_w /= np.sum(prior_w)

    mu_bar = np.sum(prior_w[:, None] * mu_p, axis=0)
    obs_var = np.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
    epi_var = np.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
    tot_var = obs_var + epi_var + 1e-8
    z2 = float(np.mean(((y - mu_bar) ** 2) / tot_var))

    if z2 > trk:
        s_new = 0.80 * trk + 0.20 * min(z2, 16.0)
    else:
        s_new = 0.50 * trk + 0.50 * max(1.0, z2)
    S_t = max(z2, s_new)
    alpha_t = np.clip(2.0 / max(S_t, 1e-6), 0.05, 1.0)

    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
    quad_ll = -0.5 * D * r_i
    log_det = -np.sum(np.log(sig_p), axis=-1)
    lw = alpha_t * quad_ll + log_det + prior_lw
    lw -= np.max(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    return w, s_new


def main():
    regimes = ["clean", "outlier_15pct", "student_t_df2.5", "scale_mismatch_3x"]
    cov_levels = [0.50, 0.80, 0.90, 0.95]
    M, M_ref, n_seeds, n_episodes, T = 128, 2048, 5, 15, 20
    summary = {}

    for reg in regimes:
        seed_metrics = []
        for seed in range(n_seeds):
            rng_data = np.random.default_rng(1000 * seed + 7)
            acc = {"rmse": [], "crps": [], "es": [], "w1": [], "cov": {c: [] for c in cov_levels}, "width90": []}
            for ep in range(n_episodes):
                s = rng_data.normal(0.0, 0.5, size=2)
                parts = rng_data.normal(0.0, 0.5, size=(M, 2))
                w = np.full(M, 1.0 / M)
                trk = 1.0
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

                    ref_idx = systematic_resample(rng_data, ref_w)
                    ref_parts = step_ssm(rng_data, ref_parts[ref_idx], t)
                    ref_w, _ = filter_update("Oracle_ref", y, ref_parts, np.full(M_ref, -np.log(M_ref)), 1.0, reg)

                    f_rng = np.random.default_rng(seed * 100000 + ep * 100 + t)
                    idx = systematic_resample(f_rng, w)
                    parts = step_ssm(f_rng, parts[idx], t)
                    w, trk = nis_asg_update(y, parts, np.full(M, -np.log(M)), trk)

                    mean_p = np.sum(w[:, None] * parts, axis=0)
                    acc["rmse"].append(float(np.linalg.norm(mean_p - s)))
                    acc["crps"].append(0.5 * (weighted_crps_1d(parts[:, 0], w, s[0]) + weighted_crps_1d(parts[:, 1], w, s[1])))
                    acc["es"].append(weighted_energy_score(parts, w, s))
                    acc["w1"].append(0.5 * (weighted_w1_1d(parts[:, 0], w, ref_parts[:, 0], ref_w) + weighted_w1_1d(parts[:, 1], w, ref_parts[:, 1], ref_w)))
                    for c in cov_levels:
                        aq = (1.0 - c) / 2.0
                        cov_d, w90 = [], []
                        for d in range(2):
                            od = np.argsort(parts[:, d])
                            cw = np.cumsum(w[od])
                            lo = np.interp(aq, cw, parts[od, d])
                            hi = np.interp(1.0 - aq, cw, parts[od, d])
                            cov_d.append(float(lo <= s[d] <= hi))
                            if c == 0.90:
                                w90.append(float(hi - lo))
                        acc["cov"][c].append(float(np.mean(cov_d)))
                        if c == 0.90:
                            acc["width90"].append(float(np.mean(w90)))

            covs = {str(int(c * 100)): float(np.mean(acc["cov"][c])) for c in cov_levels}
            cal_err = float(np.mean([abs(covs[str(int(c * 100))] - c) for c in cov_levels]))
            seed_metrics.append({
                "rmse": float(np.mean(acc["rmse"])),
                "crps": float(np.mean(acc["crps"])),
                "es": float(np.mean(acc["es"])),
                "w1": float(np.mean(acc["w1"])),
                "cov90": covs["90"],
                "w90": float(np.mean(acc["width90"])),
                "cal_err": cal_err,
            })

        summary[reg] = {k: float(np.mean([m[k] for m in seed_metrics])) for k in seed_metrics[0]}
        print(f"  {reg:18s}: RMSE={summary[reg]['rmse']:.3f} CRPS={summary[reg]['crps']:.3f} ES={summary[reg]['es']:.3f} W1={summary[reg]['w1']:.3f} cov90={summary[reg]['cov90']:.3f} w90={summary[reg]['w90']:.3f} calErr={summary[reg]['cal_err']:.3f}")

    (OUT_DIR / "g8_nis_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
