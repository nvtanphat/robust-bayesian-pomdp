"""Pre-registered statistical validation for G12:
Computes paired 95% CIs, 5% clean non-inferiority (return & RMSE), runtime overhead,
G9 Protocol B deltas, and Holm-Bonferroni correction across ALL 11 pre-specified
non-Oracle comparators x 8 conditions (88 tests per env, no post-hoc selection).
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

PRE_SPECIFIED_COMPARATORS = [
    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",
    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B7_wolf_pred",
    "B8_nis_iae_simple", "Abl_no_deadzone", "Abl_deadzone_only",
]

COND_ORDER = [
    "clean", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x",
    "unseen_skewed_burst_t5_12", "unseen_student_t_df3",
    "unseen_scale_mismatch_4x", "unseen_gradual_drift_1_to_4x",
]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def paired_ci_and_p(a: np.ndarray, b: np.ndarray):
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
        _, p = stats.ttest_rel(a, b)
        p = float(p)
    return mean, ci_lo, ci_hi, p


def analyze_env(rows: list[dict], env_name: str):
    by_cf = {}
    for c in COND_ORDER:
        for f in PRE_SPECIFIED_COMPARATORS + ["M2_asg_nis_dz", "Oracle"]:
            sub = [r for r in rows if r["corruption"] == c and r["filter"] == f]
            sub.sort(key=lambda r: r["seed"])
            by_cf[(c, f)] = sub

    # 5% clean non-inferiority (return & RMSE)
    m2_c = by_cf[("clean", "M2_asg_nis_dz")]
    b0_c = by_cf[("clean", "B0_standard_bayes")]
    m2_ret = np.array([r["mean_return"] for r in m2_c])
    b0_ret = np.array([r["mean_return"] for r in b0_c])
    margin_ret = 0.05 * abs(float(np.mean(b0_ret)))
    diff_ret = m2_ret - b0_ret
    _, p_ni_ret_2 = stats.ttest_1samp(diff_ret, -margin_ret)
    p_ni_ret = float(p_ni_ret_2 / 2.0) if np.mean(diff_ret) > -margin_ret else float(1.0 - p_ni_ret_2 / 2.0)

    m2_rmse = np.array([r["mean_belief_rmse"] for r in m2_c])
    b0_rmse = np.array([r["mean_belief_rmse"] for r in b0_c])
    margin_rmse = 0.05 * abs(float(np.mean(b0_rmse)))
    diff_rmse = m2_rmse - b0_rmse
    _, p_ni_rmse_2 = stats.ttest_1samp(diff_rmse, margin_rmse)
    p_ni_rmse = float(p_ni_rmse_2 / 2.0) if np.mean(diff_rmse) < margin_rmse else float(1.0 - p_ni_rmse_2 / 2.0)

    # Runtime overhead (post-JIT seeds 1..9 to exclude seed 0 XLA compilation)
    m2_sec = [r["eval_sec"] for c in COND_ORDER for r in by_cf[(c, "M2_asg_nis_dz")] if r["seed"] > 0]
    b0_sec = [r["eval_sec"] for c in COND_ORDER for r in by_cf[(c, "B0_standard_bayes")] if r["seed"] > 0]
    m2_mean_s, b0_mean_s = float(np.mean(m2_sec)), float(np.mean(b0_sec))
    overhead_pct = 100.0 * (m2_mean_s - b0_mean_s) / b0_mean_s

    # Pre-registered 88 pairwise tests (8 conditions x 11 non-Oracle comparators)
    raw_tests = []
    for c in COND_ORDER:
        m2_r = np.array([r["mean_return"] for r in by_cf[(c, "M2_asg_nis_dz")]])
        for t in PRE_SPECIFIED_COMPARATORS:
            t_r = np.array([r["mean_return"] for r in by_cf[(c, t)]])
            mean_d, lo, hi, p = paired_ci_and_p(m2_r, t_r)
            raw_tests.append({
                "corruption": c,
                "comparator": t,
                "m2_mean": float(np.mean(m2_r)),
                "comp_mean": float(np.mean(t_r)),
                "diff_mean": mean_d,
                "ci95": [lo, hi],
                "p_raw": p,
            })

    adjs = holm_bonferroni([t["p_raw"] for t in raw_tests])
    for t, pa in zip(raw_tests, adjs):
        t["p_holm"] = pa

    return {
        "env": env_name,
        "n_tests_holm": len(raw_tests),
        "non_inferiority": {
            "clean_return_diff_mean": float(np.mean(diff_ret)),
            "clean_return_margin": margin_ret,
            "clean_return_ni_p": p_ni_ret,
            "clean_rmse_diff_mean": float(np.mean(diff_rmse)),
            "clean_rmse_margin": margin_rmse,
            "clean_rmse_ni_p": p_ni_rmse,
        },
        "runtime_post_jit_seeds_1_to_9": {
            "b0_mean_sec": b0_mean_s,
            "m2_mean_sec": m2_mean_s,
            "overhead_pct": overhead_pct,
        },
        "pairwise_holm_all_88": raw_tests,
    }


def analyze_g9(tri_json: dict):
    prot_b = tri_json["g9_protocol_b"]
    b_summary = {}
    for tf in ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "M2_asg_nis_dz"]:
        b_summary[tf] = {}
        for cm in ["clean", "outlier_20pct", "scale_mismatch_3x"]:
            sub = [r for r in prot_b if r["train_filter"] == tf and r["corruption"] == cm]
            b_summary[tf][cm] = {
                "n_seeds": len(sub),
                "mean_return": float(np.mean([r["mean_return"] for r in sub])),
                "mean_rmse": float(np.mean([r["mean_belief_rmse"] for r in sub])),
                "light_strip_visit_rate": float(np.mean([r["light_strip_visit_rate"] for r in sub])),
                "rmse_reduction": float(np.mean([r["rmse_reduction"] for r in sub])),
            }
    b0_clean = b_summary["B0_standard_bayes"]["clean"]
    m2_clean = b_summary["M2_asg_nis_dz"]["clean"]
    b_summary["m2_vs_b0_clean_deltas"] = {
        "clean_return_change_pct": 100.0 * (abs(m2_clean["mean_return"]) - abs(b0_clean["mean_return"])) / abs(b0_clean["mean_return"]),
        "light_strip_visit_change_pct": 100.0 * (m2_clean["light_strip_visit_rate"] - b0_clean["light_strip_visit_rate"]) / b0_clean["light_strip_visit_rate"],
    }
    return b_summary


if __name__ == "__main__":
    root = Path("d:/Hoc-Bayesian/DOAN")
    ld = json.loads((root / "outputs/p3o_g12_ld2d/p3o_g12_ld2d_results.json").read_text(encoding="utf-8"))
    tri = json.loads((root / "outputs/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json").read_text(encoding="utf-8"))
    out = {
        "ld2d": analyze_env(ld["g12_evals"], "LightDark2D"),
        "triangulation": analyze_env(tri["tri_g12_evals"], "Triangulation"),
        "g9_protocol_b": analyze_g9(tri),
    }
    out_p = root / "outputs/g12_stats_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", out_p)
    print("LD2D runtime:", out["ld2d"]["runtime_post_jit_seeds_1_to_9"])
    print("TRI runtime:", out["triangulation"]["runtime_post_jit_seeds_1_to_9"])
    print("G9 Protocol B clean deltas:", out["g9_protocol_b"]["m2_vs_b0_clean_deltas"])
