"""Independent 30-seed equal-budget (512 particles) Bayesian filtering CPU benchmark.

Fixes the probability-vs-log-weight bug in M2/B8, removes active-policy loop
confounders via an exogenous sweeping trajectory through dark and light regions,
enforces equal 512-particle budgets across all 7 methods, and saves complete
per-seed raw results.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy import stats

from src.filters.asg_filter import b8_nis_iae_simple_step, m2_asg_nis_dz_step
from src.filters.ps_gb_smc import (
    PSGBSMCConfig,
    PSGBSMCFilter,
    _logsumexp,
    beta_divergence_log_weights,
    gaussian_mixture_crps,
    gaussian_mixture_neg_log_score,
    systematic_resample,
)
from src.utils.metrics import holm_bonferroni
from src.utils.paths import RESULTS_DIR


LIGHT_X = 2.0
START_MEAN = np.array([-1.5, 1.5], dtype=np.float64)
START_STD = 0.5
PROC_STD = 0.05
T_STEPS = 40
TOTAL_PARTICLES = 512
N_SEEDS = 30
REGIMES = ("clean", "student_t_df3", "scale_3x", "burst_5x", "outlier_20pct")


def obs_std(states: np.ndarray) -> np.ndarray:
    """Heteroscedastic LightDark2D-style noise: small near x=2.0."""
    x = states[..., 0]
    sig = 0.05 + 0.45 * np.minimum(np.abs(x - LIGHT_X), 2.0)
    return np.stack([sig, sig], axis=-1)


def obs_model_fn(particles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return particles, obs_std(particles)


def exogenous_control(t: int) -> np.ndarray:
    """Deterministic control sweeping dark -> light strip -> goal."""
    if t < 18:
        return np.array([0.20, -0.04], dtype=np.float64)
    return np.array([-0.10, -0.04], dtype=np.float64)


def weighted_quantile_cov90(pts: np.ndarray, w: np.ndarray, true_s: np.ndarray) -> float:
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


def _downsample_weighted(
    pts: np.ndarray, w: np.ndarray, max_n: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic systematic subsample of weighted cloud for fast metric evaluation."""
    if len(pts) <= max_n:
        return pts, w / np.maximum(np.sum(w), 1e-12)
    w_norm = w / np.maximum(np.sum(w), 1e-12)
    cdf = np.cumsum(w_norm)
    cdf[-1] = 1.0
    u = (np.arange(max_n) + 0.5) / max_n
    idx = np.searchsorted(cdf, u)
    return pts[idx], np.full(max_n, 1.0 / max_n, dtype=np.float64)


def state_crps(pts: np.ndarray, w: np.ndarray, true_s: np.ndarray) -> float:
    sub_p, sub_w = _downsample_weighted(pts, w, max_n=128)
    term1 = np.sum(sub_w[:, None] * np.abs(sub_p - true_s[None, :]))
    diff = np.abs(sub_p[:, None, :] - sub_p[None, :, :])
    term2 = 0.5 * np.sum((sub_w[:, None] * sub_w[None, :])[:, :, None] * diff)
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
    env_rng = np.random.default_rng(10000 * REGIMES.index(regime) + seed)
    flt_rng = np.random.default_rng(50000 + seed)

    s_true = START_MEAN + START_STD * env_rng.standard_normal(2)
    s0_all = START_MEAN[None, :] + START_STD * flt_rng.standard_normal((TOTAL_PARTICLES, 2))
    s0_branch = s0_all[:128].copy()

    def trans_fn(p: np.ndarray, a: np.ndarray, r: np.random.Generator) -> np.ndarray:
        return p + a[None, :] + PROC_STD * r.standard_normal(p.shape)

    is_multi = method in ("PS_GB_SMC_512", "Abl_LogScore_DMA_512", "FixedEns_512")
    if is_multi:
        scoring = "log_score" if method == "Abl_LogScore_DMA_512" else "crps"
        eta = 0.0 if method == "FixedEns_512" else 2.0
        eps = 0.0 if method == "FixedEns_512" else 0.05
        cfg = PSGBSMCConfig(
            betas=(0.0, 0.05, 0.20, 0.50),
            prior_q0=(0.7, 0.1, 0.1, 0.1),
            eta_score=eta,
            epsilon_switch=eps,
            ess_threshold=0.5,
            scoring_rule=scoring,
        )
        flt = PSGBSMCFilter(cfg)
        state = flt.init_state(s0_branch)
    else:
        particles = s0_all.copy()
        lw = np.full(TOTAL_PARTICLES, -math.log(TOTAL_PARTICLES), dtype=np.float64)
        trk = 1.0

    rmses: list[float] = []
    state_crpss: list[float] = []
    pred_crpss: list[float] = []
    pred_logs: list[float] = []
    covs: list[float] = []
    ebetas: list[float] = []
    q0s: list[float] = []

    for t in range(T_STEPS):
        action = exogenous_control(t)
        s_true = s_true + action + PROC_STD * env_rng.standard_normal(2)
        sig_true = obs_std(s_true)
        y = s_true + sample_observation_noise(regime, t, sig_true, env_rng)

        if is_multi:
            # Compute causal 1-step-ahead BMA predictive mixture BEFORE seeing y effect
            q_pred = flt.transition.T @ state.q
            # Propagate a preview for predictive score using the same flt_rng order via step;
            # compute predictive score from state BEFORE step using identical deterministic propagation preview
            # Actually: compute pred metrics cleanly from state.particles + action (mean mu, sig with proc var)
            # OR extract predictive weights using flt.step's propagated cloud via helper:
            k_b, m_b, d_s = state.particles.shape
            # Peek rng state to evaluate predictive distribution on the exact propagated particles
            rng_state = flt_rng.bit_generator.state
            pred_pts = np.empty_like(state.particles)
            pred_w = np.empty((k_b, m_b), dtype=np.float64)
            for j in range(k_b):
                pred_pts[j] = trans_fn(state.particles[j], action, flt_rng)
                lw_j = state.log_weights[j]
                pred_w[j] = q_pred[j] * np.exp(lw_j - _logsumexp(lw_j))
            flt_rng.bit_generator.state = rng_state

            flat_pred_pts = pred_pts.reshape(k_b * m_b, d_s)
            flat_pred_w = pred_w.reshape(k_b * m_b)
            sub_p, sub_w = _downsample_weighted(flat_pred_pts, flat_pred_w, max_n=128)
            mu_sub, sig_sub = obs_model_fn(sub_p)
            pred_crpss.append(gaussian_mixture_crps(y, mu_sub, sig_sub, sub_w))
            pred_logs.append(gaussian_mixture_neg_log_score(y, mu_sub, sig_sub, sub_w))

            state, info = flt.step(state, action, y, trans_fn, obs_model_fn, flt_rng)
            pts, w = flt.bma_particles_and_weights(state)
            mean, _ = flt.posterior_mean_and_cov(state)
            ebetas.append(info["e_beta"])
            q0s.append(info["q0_bayes"])
        else:
            particles = trans_fn(particles, action, flt_rng)
            mu_p, sig_p = obs_model_fn(particles)
            prior_w = np.exp(lw - _logsumexp(lw))

            sub_p, sub_w = _downsample_weighted(particles, prior_w, max_n=128)
            mu_sub, sig_sub = obs_model_fn(sub_p)
            pred_crpss.append(gaussian_mixture_crps(y, mu_sub, sig_sub, sub_w))
            pred_logs.append(gaussian_mixture_neg_log_score(y, mu_sub, sig_sub, sub_w))

            if method == "B0_bayes_512":
                lw = beta_divergence_log_weights(y, mu_p, sig_p, lw, beta=0.0)
                lw = lw - _logsumexp(lw)
                w = np.exp(lw)
                ebetas.append(0.0)
                q0s.append(1.0)
            elif method == "B3_beta_512":
                lw = beta_divergence_log_weights(y, mu_p, sig_p, lw, beta=0.20)
                lw = lw - _logsumexp(lw)
                w = np.exp(lw)
                ebetas.append(0.20)
                q0s.append(0.0)
            elif method == "B8_nis_512":
                w, trk, _, _ = b8_nis_iae_simple_step(y, mu_p, sig_p, lw, trk)
                lw = np.log(np.maximum(w, 1e-300))
                ebetas.append(0.0)
                q0s.append(0.0)
            elif method == "M2_asg_512":
                w, trk, _, _ = m2_asg_nis_dz_step(y, mu_p, sig_p, lw, trk)
                lw = np.log(np.maximum(w, 1e-300))
                ebetas.append(0.0)
                q0s.append(0.0)
            else:
                raise ValueError(f"Unknown method: {method}")

            ess = 1.0 / np.maximum(np.sum(w * w), 1e-12)
            if ess < 0.5 * TOTAL_PARTICLES:
                idx = systematic_resample(w, flt_rng)
                particles = particles[idx]
                lw = np.full(TOTAL_PARTICLES, -math.log(TOTAL_PARTICLES), dtype=np.float64)
                w = np.full(TOTAL_PARTICLES, 1.0 / TOTAL_PARTICLES, dtype=np.float64)
            pts = particles
            mean = np.sum(w[:, None] * pts, axis=0)

        rmses.append(float(np.linalg.norm(mean - s_true)))
        state_crpss.append(state_crps(pts, w, s_true))
        covs.append(weighted_quantile_cov90(pts, w, s_true))

    return {
        "seed": float(seed),
        "RMSE": float(np.mean(rmses)),
        "state_CRPS": float(np.mean(state_crpss)),
        "pred_CRPS": float(np.mean(pred_crpss)),
        "pred_log_score": float(np.mean(pred_logs)),
        "cov90": float(np.mean(covs)),
        "E_beta": float(np.mean(ebetas)),
        "q0_bayes": float(np.mean(q0s)),
    }


def _noninferiority_5pct(ps_vals: np.ndarray, ref_vals: np.ndarray, lower_is_better: bool = True) -> float:
    ref_mean = abs(float(np.mean(ref_vals)))
    margin = 0.05 * ref_mean
    diff = (ref_vals - ps_vals + margin) if lower_is_better else (ps_vals - ref_vals + margin)
    _, p_two = stats.ttest_1samp(diff, 0.0)
    return float(p_two / 2.0) if np.mean(diff) > 0 else float(1.0 - p_two / 2.0)


def main() -> None:
    t0 = time.perf_counter()
    methods = (
        "B0_bayes_512",
        "B3_beta_512",
        "M2_asg_512",
        "B8_nis_512",
        "FixedEns_512",
        "Abl_LogScore_DMA_512",
        "PS_GB_SMC_512",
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
            keys = [k for k in rows[0].keys() if k != "seed"]
            summary[regime][method] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    # Paired comparisons across 5 regimes vs B0_bayes_512, FixedEns_512, M2_asg_512
    comparisons: dict[str, dict[str, dict[str, float]]] = {}
    for ref in ("B0_bayes_512", "FixedEns_512", "M2_asg_512", "B3_beta_512"):
        p_rmse, p_scrps, p_pcrps = [], [], []
        for regime in REGIMES:
            ps_r = raw[regime]["PS_GB_SMC_512"]
            rf_r = raw[regime][ref]
            _, pr = stats.wilcoxon([x["RMSE"] for x in ps_r], [x["RMSE"] for x in rf_r])
            _, psc = stats.wilcoxon([x["state_CRPS"] for x in ps_r], [x["state_CRPS"] for x in rf_r])
            _, ppc = stats.wilcoxon([x["pred_CRPS"] for x in ps_r], [x["pred_CRPS"] for x in rf_r])
            p_rmse.append(float(pr))
            p_scrps.append(float(psc))
            p_pcrps.append(float(ppc))
        h_rmse = holm_bonferroni(p_rmse)
        h_scrps = holm_bonferroni(p_scrps)
        h_pcrps = holm_bonferroni(p_pcrps)
        comparisons[ref] = {
            r: {
                "p_rmse_holm": h_rmse[i],
                "p_state_crps_holm": h_scrps[i],
                "p_pred_crps_holm": h_pcrps[i],
            }
            for i, r in enumerate(REGIMES)
        }

    ni_clean = {
        "RMSE": _noninferiority_5pct(
            np.array([x["RMSE"] for x in raw["clean"]["PS_GB_SMC_512"]]),
            np.array([x["RMSE"] for x in raw["clean"]["B0_bayes_512"]]),
            lower_is_better=True,
        ),
        "state_CRPS": _noninferiority_5pct(
            np.array([x["state_CRPS"] for x in raw["clean"]["PS_GB_SMC_512"]]),
            np.array([x["state_CRPS"] for x in raw["clean"]["B0_bayes_512"]]),
            lower_is_better=True,
        ),
        "pred_CRPS": _noninferiority_5pct(
            np.array([x["pred_CRPS"] for x in raw["clean"]["PS_GB_SMC_512"]]),
            np.array([x["pred_CRPS"] for x in raw["clean"]["B0_bayes_512"]]),
            lower_is_better=True,
        ),
    }

    elapsed = time.perf_counter() - t0
    out = {
        "n_seeds": N_SEEDS,
        "total_particles": TOTAL_PARTICLES,
        "elapsed_sec": elapsed,
        "summary": summary,
        "comparisons_holm": comparisons,
        "clean_5pct_noninferiority_vs_B0": ni_clean,
        "raw_per_seed": raw,
    }
    out_path = RESULTS_DIR / "ps_gb_smc_filtering_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Completed 512-particle Bayesian filtering benchmark in {elapsed:.1f}s -> {out_path}")
    print(f"Clean 5% NI vs B0_512: {ni_clean}")
    for regime in REGIMES:
        print(f"\n=== {regime} ===")
        for m in methods:
            s = summary[regime][m]
            print(
                f"  {m:21s} | RMSE={s['RMSE']:.4f} | sCRPS={s['state_CRPS']:.4f} | "
                f"pCRPS={s['pred_CRPS']:.4f} | logS={s['pred_log_score']:.3f} | "
                f"cov90={s['cov90']:.3f} | E[b]={s['E_beta']:.3f} | q0={s['q0_bayes']:.3f}"
            )
        for ref in ("B0_bayes_512", "FixedEns_512", "M2_asg_512"):
            c = comparisons[ref][regime]
            print(
                f"  vs {ref:12s} (Holm p): RMSE={c['p_rmse_holm']:.3g}, "
                f"sCRPS={c['p_state_crps_holm']:.3g}, pCRPS={c['p_pred_crps_holm']:.3g}"
            )


if __name__ == "__main__":
    main()
