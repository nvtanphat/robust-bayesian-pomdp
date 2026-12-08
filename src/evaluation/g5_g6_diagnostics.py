"""G5 Failure Mechanism Analysis & G6 Predictive Surprise Diagnostic Benchmark (Local CPU)."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "g5_g6_diagnostics"
FIG_DIR = ROOT / "research" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def audit_p3o_artifacts():
    """Analyze existing P3O G3/G4 Kaggle artifacts for H1 (ESS blindness) & H2 (trade-off)."""
    g3 = json.loads((ROOT / "results" / "p3o_g1_g3_screen" / "p3o_g1_g3_results.json").read_text(encoding="utf-8"))
    g4 = json.loads((ROOT / "results" / "p3o_g4_asg_pilot" / "p3o_g4_asg_results.json").read_text(encoding="utf-8"))

    # Collect standard_bayes rows across G3 and G4
    sb_rows = [r for r in g3["g3_misspec_evals"] if r.get("filter") == "standard_bayes"]
    sb_rows += [r for r in g4["g4_evals"] if r.get("filter") == "standard_bayes"]

    ess = np.array([r["mean_ess_ratio"] for r in sb_rows])
    b_rmse = np.array([r["mean_belief_rmse"] for r in sb_rows])
    col = np.array([r.get("collapse_rate", r.get("collapse_gt2_rate")) for r in sb_rows])
    ret = np.array([r["mean_return"] for r in sb_rows])

    ld_mask = np.array([r["env"] == "light-dark-2d" for r in sb_rows])
    tri_mask = np.array([r["env"] == "triangulation" for r in sb_rows])

    def corr_stats(mask):
        if mask.sum() < 3:
            return {}
        pr, pp = stats.pearsonr(ess[mask], b_rmse[mask])
        sr, sp = stats.spearmanr(ess[mask], b_rmse[mask])
        cr, cp = stats.pearsonr(ess[mask], col[mask])
        return {
            "n": int(mask.sum()),
            "ess_min": float(ess[mask].min()),
            "ess_max": float(ess[mask].max()),
            "rmse_min": float(b_rmse[mask].min()),
            "rmse_max": float(b_rmse[mask].max()),
            "pearson_ess_rmse": float(pr),
            "pearson_p": float(pp),
            "spearman_ess_rmse": float(sr),
            "spearman_p": float(sp),
            "pearson_ess_collapse": float(cr),
            "collapse_p": float(cp),
        }

    # H2 trade-off from G4 (paired seeds 0, 1)
    h2_summary = {}
    for env in ["light-dark-2d", "triangulation"]:
        h2_summary[env] = {}
        for cm in ["clean", "outlier_10pct", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x"]:
            h2_summary[env][cm] = {}
            for fm in ["standard_bayes", "student_t_nu2.5", "tempered_a0.25", "asg_full_tau3", "asg_quad_tau3"]:
                vals = [r["mean_return"] for r in g4["g4_evals"] if r["env"] == env and r["corruption"] == cm and r["filter"] == fm]
                h2_summary[env][cm][fm] = float(np.mean(vals))

    # Plot G5 Figure 1: ESS vs Belief RMSE from actual P3O artifacts
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    for ax, env, title in [
        (axes[0], "light-dark-2d", "LightDark2D (P3O Standard Bayes)"),
        (axes[1], "triangulation", "Triangulation (P3O Standard Bayes)"),
    ]:
        for cm, color, marker in [
            ("clean", "#2ca02c", "o"),
            ("outlier_10pct", "#1f77b4", "s"),
            ("outlier_20pct", "#ff7f0e", "^"),
            ("student_t_df2.5", "#9467bd", "D"),
            ("scale_mismatch_3x", "#d62728", "X"),
        ]:
            sub = [r for r in sb_rows if r["env"] == env and r["corruption"] == cm]
            ax.scatter(
                [r["mean_ess_ratio"] for r in sub],
                [r["mean_belief_rmse"] for r in sub],
                label=cm, color=color, marker=marker, s=75, alpha=0.9, edgecolors="k", linewidths=0.5,
            )
        ax.set_xlabel("Mean ESS / N Ratio")
        ax.set_ylabel("Mean Belief RMSE")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("G5 Diagnostic (P3O G3/G4 Artifacts): ESS Fails to Signal Posterior Collapse", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "g5_ess_blindness_scatter.png")
    plt.close(fig)

    return {
        "h1_correlations": {
            "light-dark-2d": corr_stats(ld_mask),
            "triangulation": corr_stats(tri_mask),
            "overall": corr_stats(np.ones(len(sb_rows), dtype=bool)),
        },
        "h2_g4_means": h2_summary,
    }


def systematic_resample(rng, weights):
    M = len(weights)
    positions = (rng.uniform() + np.arange(M)) / M
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def ld2d_obs_std(s):
    # s: (..., 4) -> (..., 2)
    dist = 5.0 * (s[..., 0] - 5.0) ** 2
    sig = np.sqrt(dist + 1e-4)
    return np.stack([sig, sig], axis=-1)


def ld2d_step(rng, s, a):
    # s: (..., 4), a: (..., 2) in [-1, 1] scaled by 100
    dt = 0.1
    a_sc = 100.0 * a
    mean = np.stack([
        s[..., 0] + dt * s[..., 2],
        s[..., 1] + dt * s[..., 3],
        s[..., 2] + 0.5 * (dt ** 2) * a_sc[..., 0],
        s[..., 3] + 0.5 * (dt ** 2) * a_sc[..., 1],
    ], axis=-1)
    std = np.array([1e-2, 1e-2, 1e-1, 1e-1])
    return mean + rng.normal(0.0, 1.0, size=mean.shape) * std


def ld2d_active_policy(b_mean, t):
    # Dual-effect benchmark policy: first visit x=5 light strip (t < 12), then steer to origin (0, 0)
    target = np.array([5.0, 1.0]) if t < 12 else np.array([0.0, 0.0])
    pos = b_mean[:2]
    vel = b_mean[2:]
    kp, kd = 0.45, 0.25
    desired_acc = kp * (target - pos) - kd * vel
    return np.clip(desired_acc, -1.0, 1.0)


def run_ld2d_g5_trajectories(seed=42, n_episodes=150, n_particles=64):
    """Run controlled LightDark2D trajectories logging per-step belief, ESS, NLL, calibration."""
    rng = np.random.default_rng(seed)
    T = 30
    corruptions = ["clean", "outlier_10pct", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x"]
    filters = ["standard_bayes", "student_t_nu2.5", "tempered_a0.25"]
    summary = {}
    example_trajs = {}

    for cm in corruptions:
        summary[cm] = {}
        for fm in filters:
            ep_rets, ep_succ, all_ess, all_rmse, all_mae, all_nll, all_cov90, all_std = [], [], [], [], [], [], [], []
            for ep in range(n_episodes):
                ep_rng = np.random.default_rng(seed * 10000 + ep)  # paired initial states & noise seeds
                s = np.array([2.0, 2.0, 0.0, 0.0]) + ep_rng.normal(0.0, [1.0, 1.0, 1e-4, 1e-4])
                parts = np.array([2.0, 2.0, 0.0, 0.0]) + ep_rng.normal(0.0, [1.0, 1.0, 1e-4, 1e-4], size=(n_particles, 4))
                lw = np.full(n_particles, -np.log(n_particles))
                w = np.full(n_particles, 1.0 / n_particles)

                traj_s, traj_b, traj_std = [s.copy()], [], []
                ret = 0.0

                for t in range(1, T + 1):
                    b_mean = np.sum(w[:, None] * parts, axis=0)
                    a = ld2d_active_policy(b_mean, t - 1)
                    s = ld2d_step(ep_rng, s, a)
                    h = np.array([0.0, 0.0, 1e-3, 1e-3]) if t < T else np.array([10.0, 10.0, 1e-3, 1e-3])
                    ret += -0.5 * np.sum(h * (s ** 2)) - 0.5 * np.sum(1e-3 * (a ** 2))

                    # Sample observation under corruption regime
                    mu_true = s[:2]
                    sig_true = ld2d_obs_std(s)
                    if cm == "clean":
                        y = mu_true + sig_true * ep_rng.normal(size=2)
                    elif cm == "outlier_10pct":
                        y = mu_true + (3.0 * ep_rng.normal(size=2) if ep_rng.uniform() < 0.10 else sig_true * ep_rng.normal(size=2))
                    elif cm == "outlier_20pct":
                        y = mu_true + (3.0 * ep_rng.normal(size=2) if ep_rng.uniform() < 0.20 else sig_true * ep_rng.normal(size=2))
                    elif cm == "student_t_df2.5":
                        y = mu_true + sig_true * ep_rng.standard_t(2.5, size=2)
                    elif cm == "scale_mismatch_3x":
                        y = mu_true + (3.0 * sig_true) * ep_rng.normal(size=2)

                    # Propagate particles (causal predictive belief)
                    idx = systematic_resample(ep_rng, w)
                    parts = ld2d_step(ep_rng, parts[idx], np.broadcast_to(a, (n_particles, 2)))
                    prior_lw = np.full(n_particles, -np.log(n_particles))

                    # Predictive NLL BEFORE assimilation
                    mu_p = parts[:, :2]
                    sig_p = ld2d_obs_std(parts)
                    r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
                    quad_ll = -0.5 * 2 * r_i
                    log_det = -np.sum(np.log(sig_p), axis=-1)
                    nom_ll = quad_ll + log_det - 0.5 * 2 * np.log(2 * np.pi)
                    max_ll = np.max(nom_ll + prior_lw)
                    pred_nll = -(max_ll + np.log(np.sum(np.exp(nom_ll + prior_lw - max_ll))))
                    all_nll.append(float(pred_nll))

                    # Filter update
                    if fm == "standard_bayes":
                        lw = quad_ll + log_det + prior_lw
                    elif fm == "student_t_nu2.5":
                        nu = 2.5
                        lw = -0.5 * (nu + 2.0) * np.log1p((2.0 * r_i) / nu) + log_det + prior_lw
                    elif fm == "tempered_a0.25":
                        lw = 0.25 * (quad_ll + log_det) + prior_lw

                    lw = lw - np.max(lw)
                    w = np.exp(lw)
                    w /= np.sum(w)
                    ess_ratio = float(1.0 / np.sum(w ** 2)) / n_particles

                    b_mean_post = np.sum(w[:, None] * parts, axis=0)
                    b_var_post = np.sum(w[:, None] * ((parts - b_mean_post) ** 2), axis=0)
                    b_std_post = np.sqrt(b_var_post + 1e-12)

                    # 90% credible interval coverage on position (x, y) via weighted quantiles
                    cov_dims = []
                    for d in range(2):
                        order = np.argsort(parts[:, d])
                        cw = np.cumsum(w[order])
                        q05 = np.interp(0.05, cw, parts[order, d])
                        q95 = np.interp(0.95, cw, parts[order, d])
                        cov_dims.append(float(q05 <= s[d] <= q95))

                    all_ess.append(ess_ratio)
                    all_rmse.append(float(np.linalg.norm(b_mean_post - s)))
                    all_mae.append(float(np.mean(np.abs(b_mean_post - s))))
                    all_std.append(float(np.mean(b_std_post[:2])))
                    all_cov90.append(float(np.mean(cov_dims)))
                    traj_s.append(s.copy())
                    traj_b.append(b_mean_post.copy())
                    traj_std.append(b_std_post[:2].copy())

                ep_rets.append(float(ret))
                ep_succ.append(float(np.linalg.norm(s[:2]) < 1.0))
                if ep == 0:
                    example_trajs[f"{cm}__{fm}"] = {
                        "true_xy": np.array(traj_s)[:, :2].tolist(),
                        "belief_xy": np.array(traj_b)[:, :2].tolist(),
                    }

            pr, _ = stats.pearsonr(all_ess, all_rmse)
            summary[cm][fm] = {
                "mean_return": float(np.mean(ep_rets)),
                "success_rate": float(np.mean(ep_succ)),
                "mean_ess_ratio": float(np.mean(all_ess)),
                "mean_rmse": float(np.mean(all_rmse)),
                "mean_mae": float(np.mean(all_mae)),
                "mean_pred_nll": float(np.mean(all_nll)),
                "mean_post_std": float(np.mean(all_std)),
                "cov90": float(np.mean(all_cov90)),
                "step_pearson_ess_rmse": float(pr),
            }

    # Plot G5 Figure 2: Trajectory visualization (clean vs outlier_20pct vs scale_mismatch_3x)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), dpi=160, sharex=True, sharey=True)
    for ax, cm in zip(axes, ["clean", "outlier_20pct", "scale_mismatch_3x"]):
        ax.axvline(5.0, color="gold", linestyle="--", linewidth=2.5, alpha=0.8, label="Light strip (x=5)")
        ax.scatter([0.0], [0.0], color="black", marker="*", s=140, zorder=5, label="Goal (0,0)")
        for fm, color, ls in [
            ("standard_bayes", "#d62728", "-"),
            ("student_t_nu2.5", "#1f77b4", "-."),
            ("tempered_a0.25", "#9467bd", ":"),
        ]:
            ex = example_trajs[f"{cm}__{fm}"]
            txy = np.array(ex["true_xy"])
            bxy = np.array(ex["belief_xy"])
            if fm == "standard_bayes":
                ax.plot(txy[:, 0], txy[:, 1], color="#2ca02c", linewidth=2.0, label="True state (std)")
            ax.plot(bxy[:, 0], bxy[:, 1], color=color, linestyle=ls, linewidth=1.7, label=f"Belief ({fm})")
        ax.set_title(f"LightDark2D: {cm}")
        ax.set_xlabel("x")
        ax.set_xlim(-2.0, 7.5)
        ax.set_ylim(-2.0, 5.5)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("y")
    axes[2].legend(fontsize=7, loc="upper left")
    fig.suptitle("G5 Trajectory Failure Visualization: Standard Bayes vs Static Robustifiers", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "g5_trajectory_failure.png")
    plt.close(fig)

    return summary


def run_g6_surprise_benchmark(seed=123, n_episodes=120, n_particles=64):
    """G6 Predictive Surprise Diagnostic Benchmark across Synthetic SSM, LightDark2D, and Triangulation."""
    rng = np.random.default_rng(seed)

    # Benchmark 1: LightDark2D (explicitly separates clean_ordinary, clean_informative near x=5, outlier, scale_mismatch, heavy_tail)
    # Benchmark 2: Synthetic Heteroscedastic 2D SSM with abrupt regime change (clean -> 3x -> clean)
    results = {}

    for bench_name in ["synthetic_hetero_ssm", "lightdark2d_active", "triangulation_nonlinear"]:
        records = []
        t0 = time.perf_counter()
        for ep in range(n_episodes):
            # Assign episode regime:
            # 0: clean (ordinary + informative)
            # 1: instantaneous outliers (15% outliers)
            # 2: persistent 3x scale mismatch
            # 3: heavy-tailed student-t df=2.5
            # 4: abrupt regime switch (t=1..10 clean, t=11..20 3x scale, t=21..30 clean)
            regime = ep % 5
            T = 30
            if bench_name == "triangulation_nonlinear":
                s = np.array([-200.0, 12.0, 100.0, -6.0]) + rng.normal(0.0, [10.0, 1e-2, 10.0, 1e-2])
                parts = np.array([-200.0, 12.0, 100.0, -6.0]) + rng.normal(0.0, [10.0, 1e-2, 10.0, 1e-2], size=(n_particles, 4))
                obs_dim = 1
            else:
                s = np.array([2.0, 2.0, 0.0, 0.0]) + rng.normal(0.0, [1.0, 1.0, 1e-4, 1e-4])
                parts = np.array([2.0, 2.0, 0.0, 0.0]) + rng.normal(0.0, [1.0, 1.0, 1e-4, 1e-4], size=(n_particles, 4))
                obs_dim = 2

            w = np.full(n_particles, 1.0 / n_particles)
            ema_scale = 1.0

            for t in range(1, T + 1):
                if bench_name == "triangulation_nonlinear":
                    a = np.array([0.8 * np.sin(0.35 * t)])
                    a_rad = a[0] * (12.0 / 180.0 * np.pi)
                    def tri_step(st):
                        xd, yd = st[..., 1], st[..., 3]
                        xdd, ydd = -yd * a_rad, xd * a_rad
                        return st + np.stack([xd, xdd, yd, ydd], axis=-1) + rng.normal(0.0, [1e-2, 1e-1, 1e-2, 1e-1], size=st.shape)
                    s = tri_step(s)
                    idx = systematic_resample(rng, w)
                    parts = tri_step(parts[idx])
                    mu_true = np.array([np.arctan(s[2] / s[0])])
                    sig_true = np.array([10.0 * np.pi / 180.0])
                    mu_p = np.arctan(parts[:, 2:3] / parts[:, 0:1])
                    sig_p = np.full((n_particles, 1), 10.0 * np.pi / 180.0)
                    gross_sig = 60.0 * np.pi / 180.0
                    informative = False
                else:
                    b_mean = np.sum(w[:, None] * parts, axis=0)
                    a = ld2d_active_policy(b_mean, t - 1) if bench_name == "lightdark2d_active" else np.array([0.35 * np.cos(0.2 * t), -0.25 * np.sin(0.2 * t)])
                    s = ld2d_step(rng, s, a)
                    idx = systematic_resample(rng, w)
                    parts = ld2d_step(rng, parts[idx], np.broadcast_to(a, (n_particles, 2)))
                    mu_true = s[:2]
                    sig_true = ld2d_obs_std(s)
                    mu_p = parts[:, :2]
                    sig_p = ld2d_obs_std(parts)
                    gross_sig = 3.0
                    informative = bool(abs(s[0] - 5.0) < 0.6)

                # Ground-truth corruption label
                is_corrupt = 0
                is_scale_3x = 0
                if regime == 0:
                    y = mu_true + sig_true * rng.normal(size=obs_dim)
                elif regime == 1:
                    if rng.uniform() < 0.15:
                        y = mu_true + gross_sig * rng.normal(size=obs_dim)
                        is_corrupt = 1
                    else:
                        y = mu_true + sig_true * rng.normal(size=obs_dim)
                elif regime == 2:
                    y = mu_true + (3.0 * sig_true) * rng.normal(size=obs_dim)
                    is_corrupt = 1
                    is_scale_3x = 1
                elif regime == 3:
                    t_draw = rng.standard_t(2.5, size=obs_dim)
                    y = mu_true + sig_true * t_draw
                    is_corrupt = int(np.max(np.abs(t_draw)) > 2.5)
                elif regime == 4:
                    if 11 <= t <= 20:
                        y = mu_true + (3.0 * sig_true) * rng.normal(size=obs_dim)
                        is_corrupt = 1
                        is_scale_3x = 1
                    else:
                        y = mu_true + sig_true * rng.normal(size=obs_dim)

                # Causal predictive signals BEFORE assimilation (prior weights uniform after systematic resample)
                prior_lw = np.full(n_particles, -np.log(n_particles))
                r_i = np.mean(((y[None, :] - mu_p) / sig_p) ** 2, axis=-1)
                quad_ll = -0.5 * obs_dim * r_i
                log_det = -np.sum(np.log(sig_p), axis=-1)
                nom_ll = quad_ll + log_det - 0.5 * obs_dim * np.log(2.0 * np.pi)

                # 1. ESS drop (under standard Bayes trial update)
                lw_bayes = nom_ll + prior_lw
                w_bayes = np.exp(lw_bayes - np.max(lw_bayes))
                w_bayes /= np.sum(w_bayes)
                ess_drop = 1.0 - (1.0 / np.sum(w_bayes ** 2)) / n_particles

                # 2. ASG v1 posterior residual (r_post)
                r_post = float(np.sum(w_bayes * r_i))

                # 3. Causal Predictive NLL
                m_ll = np.max(nom_ll + prior_lw)
                pred_nll = float(-(m_ll + np.log(np.sum(np.exp(nom_ll + prior_lw - m_ll)))))

                # 4. Normalized predictive innovation: min / soft-min Mahalanobis residual across predictive cloud
                pred_min_r = float(np.min(r_i))
                pred_q10_r = float(np.quantile(r_i, 0.10))

                # 5. Particle-based predictive tail probability (1 - max particle Gaussian tail p-value, log-transformed)
                # Using chi-square survival function on min_i (obs_dim * r_i)
                pred_tail_score = float(-np.log10(np.maximum(stats.chi2.sf(obs_dim * pred_min_r, df=obs_dim), 1e-12)))

                # 6. Causal Innovation + Slow Robust Scale Tracker (EMA on clipped median/q10 predictive innovation)
                ema_scale = 0.85 * ema_scale + 0.15 * float(np.clip(pred_q10_r, 0.0, 12.0))
                combined_score = float(max(pred_min_r / max(ema_scale, 1.0), ema_scale))

                records.append({
                    "regime": regime,
                    "t": t,
                    "informative": informative,
                    "is_corrupt": is_corrupt,
                    "is_scale_3x": is_scale_3x,
                    "ess_drop": ess_drop,
                    "r_post": r_post,
                    "pred_nll": pred_nll,
                    "pred_min_r": pred_min_r,
                    "pred_tail_score": pred_tail_score,
                    "ema_scale": ema_scale,
                    "combined_score": combined_score,
                })

                # Advance filter using Oracle-clean / mild robust update? No, standard Bayes to see realistic causal state,
                # or mild clipping so filter doesn't die mid-episode during regime 4 recovery check
                lw_step = np.where(r_i > 12.0, -0.5 * obs_dim * 12.0 + log_det, quad_ll + log_det) + prior_lw
                w = np.exp(lw_step - np.max(lw_step))
                w /= np.sum(w)

        elapsed_ms_per_step = (time.perf_counter() - t0) * 1000.0 / len(records)
        y_true = np.array([r["is_corrupt"] for r in records])
        clean_ord = np.array([r["regime"] == 0 and not r["informative"] for r in records])
        clean_inf = np.array([r["regime"] == 0 and r["informative"] for r in records])
        reg4_recs = [r for r in records if r["regime"] == 4]

        signals = ["ess_drop", "r_post", "pred_nll", "pred_min_r", "pred_tail_score", "ema_scale", "combined_score"]
        sig_metrics = {}
        for sname in signals:
            scores = np.array([r[sname] for r in records])
            auroc = float(roc_auc_score(y_true, scores))
            auprc = float(average_precision_score(y_true, scores))
            # Threshold calibrated at 95th percentile on clean_ordinary (5% target FPR)
            thr = float(np.quantile(scores[clean_ord], 0.95))
            fpr_ord = float(np.mean(scores[clean_ord] > thr))
            frr_inf = float(np.mean(scores[clean_inf] > thr)) if clean_inf.sum() > 0 else None

            # Detection delay on regime 4 (t=11..20) and recovery time (t=21..30)
            delays, recovs = [], []
            for ep_idx in range(0, len(reg4_recs), 30):
                ep_s = [r[sname] for r in reg4_recs[ep_idx:ep_idx + 30]]
                det = next((k - 10 for k in range(10, 20) if ep_s[k] > thr), 10)
                rec = next((k - 20 for k in range(20, 30) if ep_s[k] <= thr), 10)
                delays.append(det)
                recovs.append(rec)

            sig_metrics[sname] = {
                "auroc": auroc,
                "auprc": auprc,
                "thr_95pct_clean": thr,
                "fpr_clean_ordinary": fpr_ord,
                "frr_clean_informative": frr_inf,
                "mean_detect_delay_steps": float(np.mean(delays)),
                "mean_recovery_steps": float(np.mean(recovs)),
            }

        results[bench_name] = {
            "n_steps": len(records),
            "ms_per_step_all_signals": float(elapsed_ms_per_step),
            "signals": sig_metrics,
        }

    # Plot G6 Figure: AUROC & Informative FRR comparison across benchmarks
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)
    sigs_plot = ["ess_drop", "r_post", "pred_nll", "pred_min_r", "ema_scale", "combined_score"]
    x = np.arange(len(sigs_plot))
    width = 0.26
    for i, (bname, label) in enumerate([
        ("synthetic_hetero_ssm", "Synthetic Hetero"),
        ("lightdark2d_active", "LightDark2D Active"),
        ("triangulation_nonlinear", "Triangulation"),
    ]):
        aurocs = [results[bname]["signals"][s]["auroc"] for s in sigs_plot]
        axes[0].bar(x + (i - 1) * width, aurocs, width, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sigs_plot, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("AUROC (Corruption Detection)")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].axhline(0.5, color="k", linestyle="--", linewidth=0.8)
    axes[0].set_title("G6 Detection AUROC Across Signals")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    # Panel B: False Rejection Rate on Informative Observations (LightDark2D x~5)
    frrs = [results["lightdark2d_active"]["signals"][s]["frr_clean_informative"] for s in sigs_plot]
    fprs = [results["lightdark2d_active"]["signals"][s]["fpr_clean_ordinary"] for s in sigs_plot]
    axes[1].bar(x - 0.18, fprs, 0.35, label="FPR (Clean Ordinary)")
    axes[1].bar(x + 0.18, frrs, 0.35, label="FRR (Clean Informative x≈5)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sigs_plot, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("False Alarm / Rejection Rate")
    axes[1].set_title("LightDark2D: Do Signals Confuse Light Strip with Outliers?")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "g6_surprise_auroc_frr.png")
    plt.close(fig)

    return results


if __name__ == "__main__":
    t0 = time.monotonic()
    p3o_audit = audit_p3o_artifacts()
    ld2d_g5 = run_ld2d_g5_trajectories()
    g6_bench = run_g6_surprise_benchmark()
    out = {
        "wall_sec": round(time.monotonic() - t0, 2),
        "p3o_artifact_audit": p3o_audit,
        "ld2d_g5_trajectories": ld2d_g5,
        "g6_surprise_benchmark": g6_bench,
    }
    (OUT_DIR / "g5_g6_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("G5/G6 DONE in", out["wall_sec"], "s")
    print("H1 Correlations:", json.dumps(p3o_audit["h1_correlations"], indent=2))
    print("\nG6 LightDark2D Active Signals:")
    for s, m in g6_bench["lightdark2d_active"]["signals"].items():
        print(f"  {s:16s}: AUROC={m['auroc']:.3f} AUPRC={m['auprc']:.3f} FPR={m['fpr_clean_ordinary']:.3f} FRR_inf={m['frr_clean_informative']:.3f} delay={m['mean_detect_delay_steps']:.2f} recov={m['mean_recovery_steps']:.2f}")
