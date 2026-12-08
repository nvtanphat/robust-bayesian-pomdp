"""Pre-registered 30-seed CPU pilot comparing PS-GB-SMC against 5 baselines."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.filters.ps_gb_smc import (
    PSGBSMCConfig,
    PSGBSMCFilter,
    _logsumexp,
    beta_divergence_log_weights,
    systematic_resample,
)
from src.utils.metrics import holm_bonferroni
from src.utils.paths import RESULTS_DIR


LIGHT_X = 2.0
GOAL = np.array([0.0, 0.0], dtype=np.float64)
START_MEAN = np.array([-1.5, 1.5], dtype=np.float64)
START_STD = 0.5
PROC_STD = 0.05
MAX_ACTION = 0.35
T_STEPS = 40
N_PARTICLES = 128
N_SEEDS = 30
REGIMES = ("clean", "student_t_df3", "scale_3x", "burst_5x", "outlier_20pct")


def obs_std(states: np.ndarray) -> np.ndarray:
    """Heteroscedastic LightDark2D-style noise: small near x=2.0."""
    x = states[..., 0]
    sig = 0.05 + 0.45 * np.minimum(np.abs(x - LIGHT_X), 2.0)
    return np.stack([sig, sig], axis=-1)


def obs_model_fn(particles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return particles, obs_std(particles)


def active_policy(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Belief-space active-sensing policy: visit light strip when uncertain, else goal."""
    total_var = float(np.sum(var))
    if total_var > 0.12 and abs(mean[0] - LIGHT_X) > 0.35:
        target = np.array([LIGHT_X, mean[1] * 0.5], dtype=np.float64)
    else:
        target = GOAL
    delta = target - mean
    norm = float(np.linalg.norm(delta))
    if norm > MAX_ACTION:
        delta = delta * (MAX_ACTION / norm)
    return delta


def weighted_quantile_cov90(pts: np.ndarray, w: np.ndarray, true_s: np.ndarray) -> float:
    """Check whether true_s falls inside weighted [5%, 95%] marginal credible intervals."""
    covered = 0
    for d in range(pts.shape[1]):
        order = np.argsort(pts[:, d])
        vals = pts[order, d]
        cdf = np.cumsum(w[order])
        lo = float(np.interp(0.05, cdf, vals))
        hi = float(np.interp(0.95, cdf, vals))
        if lo <= true_s[d] <= hi:
            covered += 1
    return covered / float(pts.shape[1])


def empirical_state_crps(pts: np.ndarray, w: np.ndarray, true_s: np.ndarray) -> float:
    """Weighted empirical CRPS across state dimensions (subsampled to <=128 for speed)."""
    if len(pts) > 128:
        idx = np.linspace(0, len(pts) - 1, 128, dtype=int)
        pts = pts[idx]
        w = w[idx]
        w = w / np.maximum(np.sum(w), 1e-12)
    term1 = np.sum(w[:, None] * np.abs(pts - true_s[None, :]))
    diff = np.abs(pts[:, None, :] - pts[None, :, :])
    term2 = 0.5 * np.sum((w[:, None] * w[None, :])[:, :, None] * diff)
    return float(term1 - term2)


def sample_observation_noise(regime: str, t: int, sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if regime == "clean":
        return sig * rng.standard_normal(2)
    if regime == "student_t_df3":
        return sig * rng.standard_t(df=3.0, size=2)
    if regime == "scale_3x":
        return (3.0 * sig) * rng.standard_normal(2)
    if regime == "burst_5x":
        mult = 5.0 if 10 <= t < 20 else 1.0
        return (mult * sig) * rng.standard_normal(2)
    if regime == "outlier_20pct":
        mult = 8.0 if rng.random() < 0.20 else 1.0
        return (mult * sig) * rng.standard_normal(2)
    raise ValueError(f"Unknown regime: {regime}")


def run_single_episode(method: str, regime: str, seed: int) -> dict[str, float]:
    # Separate RNGs so true trajectory & filter resampling are reproducible and paired
    env_rng = np.random.default_rng(10000 * REGIMES.index(regime) + seed)
    flt_rng = np.random.default_rng(50000 + seed)

    s_true = START_MEAN + START_STD * env_rng.standard_normal(2)
    s0_particles = START_MEAN[None, :] + START_STD * flt_rng.standard_normal((N_PARTICLES, 2))

    # Pre-draw true process & obs noise sequences? Observation depends on s_true(t),
    # so we draw per-step standard noise from env_rng for exact regime reproducibility.
    if method in ("PS_GB_SMC", "Abl_log_score_BMA"):
        scoring = "crps" if method == "PS_GB_SMC" else "log_score"
        cfg = PSGBSMCConfig(
            betas=(0.0, 0.05, 0.20, 0.50),
            prior_q0=(0.7, 0.1, 0.1, 0.1),
            eta_score=2.0,
            epsilon_switch=0.05,
            ess_threshold=0.5,
            scoring_rule=scoring,
        )
        flt = PSGBSMCFilter(cfg)
        state = flt.init_state(s0_particles)
    else:
        particles = s0_particles.copy()
        lw = np.full(N_PARTICLES, -math.log(N_PARTICLES), dtype=np.float64)
        trk = 1.0

    total_return = 0.0
    rmses: list[float] = []
    crpss: list[float] = []
    covs: list[float] = []
    ebetas: list[float] = []
    strip_visits = 0

    def trans_fn(p: np.ndarray, a: np.ndarray, r: np.random.Generator) -> np.ndarray:
        return p + a[None, :] + PROC_STD * r.standard_normal(p.shape)

    # Initial belief summary
    if method in ("PS_GB_SMC", "Abl_log_score_BMA"):
        mean, var = flt.posterior_mean_and_cov(state)
    else:
        w0 = np.exp(lw - _logsumexp(lw))
        mean = np.sum(w0[:, None] * particles, axis=0)
        var = np.sum(w0[:, None] * ((particles - mean[None, :]) ** 2), axis=0)

    for t in range(T_STEPS):
        action = active_policy(mean, var)
        s_true = s_true + action + PROC_STD * env_rng.standard_normal(2)
        sig_true = obs_std(s_true)
        y = s_true + sample_observation_noise(regime, t, sig_true, env_rng)

        total_return += -float(np.linalg.norm(s_true - GOAL)) - 0.05 * float(np.sum(action * action))
        if abs(s_true[0] - LIGHT_X) < 0.5:
            strip_visits += 1

        if method in ("PS_GB_SMC", "Abl_log_score_BMA"):
            state, info = flt.step(state, action, y, trans_fn, obs_model_fn, flt_rng)
            pts, w = flt.bma_particles_and_weights(state)
            mean, var = flt.posterior_mean_and_cov(state)
            ebetas.append(info["e_beta"])
        else:
            particles = trans_fn(particles, action, flt_rng)
            mu_p, sig_p = obs_model_fn(particles)
            if method == "B0_standard_bayes":
                lw = beta_divergence_log_weights(y, mu_p, sig_p, lw, beta=0.0)
                ebetas.append(0.0)
            elif method == "B3_beta_div":
                lw = beta_divergence_log_weights(y, mu_p, sig_p, lw, beta=0.20)
                ebetas.append(0.20)
            elif method == "B8_nis_iae_simple":
                lw, trk, _, _ = b8_nis_iae_simple_step(y, mu_p, sig_p, lw, trk)
                ebetas.append(0.0)
            elif method == "M2_asg_nis_dz":
                lw, trk, _, _ = m2_asg_nis_dz_step(y, mu_p, sig_p, lw, trk)
                ebetas.append(0.0)
            else:
                raise ValueError(f"Unknown method: {method}")

            lw = lw - _logsumexp(lw)
            w = np.exp(lw)
            ess = 1.0 / np.maximum(np.sum(w * w), 1e-12)
            if ess < 0.5 * N_PARTICLES:
                idx = systematic_resample(w, flt_rng)
                particles = particles[idx]
                lw = np.full(N_PARTICLES, -math.log(N_PARTICLES), dtype=np.float64)
                w = np.full(N_PARTICLES, 1.0 / N_PARTICLES, dtype=np.float64)
            pts = particles
            mean = np.sum(w[:, None] * pts, axis=0)
            var = np.sum(w[:, None] * ((pts - mean[None, :]) ** 2), axis=0)

        rmses.append(float(np.linalg.norm(mean - s_true)))
        crpss.append(empirical_state_crps(pts, w, s_true))
        covs.append(weighted_quantile_cov90(pts, w, s_true))

    return {
        "return": total_return,
        "RMSE": float(np.mean(rmses)),
        "CRPS": float(np.mean(crpss)),
        "cov90": float(np.mean(covs)),
        "E_beta": float(np.mean(ebetas)),
        "light_strip_visits": strip_visits / float(T_STEPS),
    }


def main() -> None:
    t0 = time.perf_counter()
    methods = (
        "B0_standard_bayes",
        "B3_beta_div",
        "PS_GB_SMC",
        "Abl_log_score_BMA",
        "B8_nis_iae_simple",
        "M2_asg_nis_dz",
    )
    raw: dict[str, dict[str, list[dict[str, float]]]] = {r: {m: [] for m in methods} for r in REGIMES}

    for regime in REGIMES:
        for seed in range(N_SEEDS):
            for method in methods:
                raw[regime][method].append(run_single_episode(method, regime, seed))

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for regime in REGIMES:
        summary[regime] = {}
        for method in methods:
            rows = raw[regime][method]
            summary[regime][method] = {
                k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()
            }

    # Statistical comparisons: PS_GB_SMC vs B0_standard_bayes across 5 regimes
    p_rmse = []
    p_crps = []
    p_ret = []
    for regime in REGIMES:
        ps = raw[regime]["PS_GB_SMC"]
        b0 = raw[regime]["B0_standard_bayes"]
        _, pr = stats.wilcoxon([x["RMSE"] for x in ps], [x["RMSE"] for x in b0])
        _, pc = stats.wilcoxon([x["CRPS"] for x in ps], [x["CRPS"] for x in b0])
        _, pret = stats.wilcoxon([x["return"] for x in ps], [x["return"] for x in b0])
        p_rmse.append(float(pr))
        p_crps.append(float(pc))
        p_ret.append(float(pret))

    adj_rmse = holm_bonferroni(p_rmse)
    adj_crps = holm_bonferroni(p_crps)
    adj_ret = holm_bonferroni(p_ret)

    # 5% relative non-inferiority test on clean return (PS_GB_SMC vs B0)
    ps_clean_ret = np.array([x["return"] for x in raw["clean"]["PS_GB_SMC"]])
    b0_clean_ret = np.array([x["return"] for x in raw["clean"]["B0_standard_bayes"]])
    margin = 0.05 * abs(float(np.mean(b0_clean_ret)))
    diff_ni = ps_clean_ret - b0_clean_ret + margin
    _, p_ni_two = stats.ttest_1samp(diff_ni, 0.0)
    p_ni = float(p_ni_two / 2.0) if np.mean(diff_ni) > 0 else float(1.0 - p_ni_two / 2.0)

    elapsed = time.perf_counter() - t0
    out = {
        "n_seeds": N_SEEDS,
        "elapsed_sec": elapsed,
        "summary": summary,
        "vs_B0_holm": {
            r: {
                "p_rmse_holm": adj_rmse[i],
                "p_crps_holm": adj_crps[i],
                "p_return_holm": adj_ret[i],
            }
            for i, r in enumerate(REGIMES)
        },
        "clean_5pct_noninferiority_p": p_ni,
    }

    out_path = RESULTS_DIR / "ps_gb_smc_cpu_pilot.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Completed {N_SEEDS}-seed CPU pilot in {elapsed:.1f}s -> {out_path}")
    print(f"Clean 5% non-inferiority p = {p_ni:.4g}")
    for regime in REGIMES:
        print(f"\n=== {regime} ===")
        for m in methods:
            s = summary[regime][m]
            print(
                f"  {m:18s} | ret={s['return']:7.2f} | RMSE={s['RMSE']:.3f} | "
                f"CRPS={s['CRPS']:.3f} | cov90={s['cov90']:.3f} | E[b]={s['E_beta']:.3f} | strip={s['light_strip_visits']:.2f}"
            )
        h = out["vs_B0_holm"][regime]
        print(f"  vs B0 (Holm p): RMSE={h['p_rmse_holm']:.3g}, CRPS={h['p_crps_holm']:.3g}, ret={h['p_return_holm']:.3g}")


if __name__ == "__main__":
    main()
