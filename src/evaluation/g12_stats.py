"""Pre-registered statistical validation for G12 (D1-D8).

Computes paired 95% CIs, 5% clean non-inferiority (return & mean Euclidean belief error),
post-JIT runtime overhead, G9 Protocol B deltas, and Holm-Bonferroni correction across
ALL 11 pre-specified non-Oracle comparators x 8 conditions (88 tests per environment).
"""
import json
import numpy as np
from scipy import stats

from src.utils.metrics import extract_belief_error, holm_bonferroni, paired_ci_and_p
from src.utils.paths import RESULTS_DIR, load_config

PRE_SPECIFIED_COMPARATORS = [
    "B0_standard_bayes",
    "B1_fixed_tempered",
    "B2_student_t",
    "B3_beta_div",
    "B4_iae_scale",
    "B5_ess_tempering",
    "B7_wolf_imq",
    "B7_wolf_pred",
    "B8_nis_iae_simple",
    "Abl_no_deadzone",
    "Abl_deadzone_only",
]

COND_ORDER = [
    "clean",
    "outlier_20pct",
    "student_t_df2.5",
    "scale_mismatch_3x",
    "unseen_skewed_burst_t5_12",
    "unseen_student_t_df3",
    "unseen_scale_mismatch_4x",
    "unseen_gradual_drift_1_to_4x",
]


def analyze_env(rows: list[dict], env_name: str, ni_margin_ratio: float = 0.05) -> dict:
    """Compute non-inferiority, runtime overhead, and 88-test Holm-Bonferroni results."""
    by_cf = {}
    for cond in COND_ORDER:
        for filt in PRE_SPECIFIED_COMPARATORS + ["M2_asg_nis_dz", "Oracle"]:
            sub = [r for r in rows if r["corruption"] == cond and r["filter"] == filt]
            sub.sort(key=lambda r: r["seed"])
            by_cf[(cond, filt)] = sub

    m2_c = by_cf[("clean", "M2_asg_nis_dz")]
    b0_c = by_cf[("clean", "B0_standard_bayes")]
    m2_ret = np.array([r["mean_return"] for r in m2_c])
    b0_ret = np.array([r["mean_return"] for r in b0_c])
    margin_ret = ni_margin_ratio * abs(float(np.mean(b0_ret)))
    diff_ret = m2_ret - b0_ret
    _, p_ni_ret_2 = stats.ttest_1samp(diff_ret, -margin_ret)
    p_ni_ret = float(p_ni_ret_2 / 2.0) if np.mean(diff_ret) > -margin_ret else float(1.0 - p_ni_ret_2 / 2.0)

    # Note: raw G12 JSON stores mean Euclidean belief error under key `mean_belief_rmse`
    m2_err = np.array([extract_belief_error(r) for r in m2_c])
    b0_err = np.array([extract_belief_error(r) for r in b0_c])
    margin_err = ni_margin_ratio * abs(float(np.mean(b0_err)))
    diff_err = m2_err - b0_err
    _, p_ni_err_2 = stats.ttest_1samp(diff_err, margin_err)
    p_ni_err = float(p_ni_err_2 / 2.0) if np.mean(diff_err) < margin_err else float(1.0 - p_ni_err_2 / 2.0)

    m2_sec = [r["eval_sec"] for c in COND_ORDER for r in by_cf[(c, "M2_asg_nis_dz")] if r["seed"] > 0]
    b0_sec = [r["eval_sec"] for c in COND_ORDER for r in by_cf[(c, "B0_standard_bayes")] if r["seed"] > 0]
    m2_mean_s, b0_mean_s = float(np.mean(m2_sec)), float(np.mean(b0_sec))
    overhead_pct = 100.0 * (m2_mean_s - b0_mean_s) / b0_mean_s

    raw_tests = []
    for cond in COND_ORDER:
        m2_r = np.array([r["mean_return"] for r in by_cf[(cond, "M2_asg_nis_dz")]])
        for comp in PRE_SPECIFIED_COMPARATORS:
            comp_r = np.array([r["mean_return"] for r in by_cf[(cond, comp)]])
            mean_d, lo, hi, p_raw = paired_ci_and_p(m2_r, comp_r)
            raw_tests.append({
                "corruption": cond,
                "comparator": comp,
                "m2_mean": float(np.mean(m2_r)),
                "comp_mean": float(np.mean(comp_r)),
                "diff_mean": mean_d,
                "ci95": [lo, hi],
                "p_raw": p_raw,
            })

    adjs = holm_bonferroni([t["p_raw"] for t in raw_tests])
    for test_row, p_adj in zip(raw_tests, adjs):
        test_row["p_holm"] = p_adj

    return {
        "env": env_name,
        "n_tests_holm": len(raw_tests),
        "non_inferiority": {
            "clean_return_diff_mean": float(np.mean(diff_ret)),
            "clean_return_margin": margin_ret,
            "clean_return_ni_p": p_ni_ret,
            "clean_euclidean_error_diff_mean": float(np.mean(diff_err)),
            "clean_euclidean_error_margin": margin_err,
            "clean_euclidean_error_ni_p": p_ni_err,
        },
        "runtime_post_jit_seeds_1_to_9": {
            "b0_mean_sec": b0_mean_s,
            "m2_mean_sec": m2_mean_s,
            "overhead_pct": overhead_pct,
        },
        "pairwise_holm_all_88": raw_tests,
    }


def analyze_g9(tri_json: dict) -> dict:
    """Summarize G9 Protocol B (3 seeds on LightDark2D) without dropping negative metrics."""
    prot_b = tri_json["g9_protocol_b"]
    b_summary: dict = {}
    for tf in ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "M2_asg_nis_dz"]:
        b_summary[tf] = {}
        for cm in ["clean", "outlier_20pct", "scale_mismatch_3x"]:
            sub = [r for r in prot_b if r["train_filter"] == tf and r["corruption"] == cm]
            b_summary[tf][cm] = {
                "n_seeds": len(sub),
                "mean_return": float(np.mean([r["mean_return"] for r in sub])),
                "mean_euclidean_error": float(np.mean([extract_belief_error(r) for r in sub])),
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


def main() -> None:
    cfg = load_config()
    ni_ratio = float(cfg["evaluation"]["non_inferiority_margin"])
    ld = json.loads((RESULTS_DIR / "p3o_g12_ld2d/p3o_g12_ld2d_results.json").read_text(encoding="utf-8"))
    tri = json.loads((RESULTS_DIR / "p3o_g12_tri_g9/p3o_g12_tri_g9_results.json").read_text(encoding="utf-8"))
    out = {
        "ld2d": analyze_env(ld["g12_evals"], "LightDark2D", ni_ratio),
        "triangulation": analyze_env(tri["tri_g12_evals"], "Triangulation", ni_ratio),
        "g9_protocol_b": analyze_g9(tri),
    }
    out_p = RESULTS_DIR / "g12_stats_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
