import json
import numpy as np
from pathlib import Path

ROOT = Path("d:/Hoc-Bayesian/DOAN")
tri_path = ROOT / "outputs/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json"
m2_path = ROOT / "outputs/p3o_g12_g9_m2/p3o_g12_g9_m2_results.json"
ld_path = ROOT / "outputs/p3o_g12_ld2d/p3o_g12_ld2d_results.json"

tri = json.loads(tri_path.read_text(encoding="utf-8"))
m2 = json.loads(m2_path.read_text(encoding="utf-8"))
ld = json.loads(ld_path.read_text(encoding="utf-8"))

# Merge M2 Protocol B into tri_g9_results.json (idempotent)
existing_b = [r for r in tri["g9_protocol_b"] if r["train_filter"] != "M2_asg_nis_dz"]
tri["g9_protocol_b"] = existing_b + m2["g9_protocol_b"]
tri_path.write_text(json.dumps(tri, indent=2), encoding="utf-8")

print("Merged G9 Protocol B rows:", len(tri["g9_protocol_b"]))
print("Keys in G9 B row:", list(tri["g9_protocol_b"][0].keys()))

print("\n=== G9 PROTOCOL B (3 seeds, stateful M2 & 1D-t B2) ===")
for tf in ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "M2_asg_nis_dz"]:
    for cm in ["clean", "outlier_20pct", "scale_mismatch_3x"]:
        sub = [r for r in tri["g9_protocol_b"] if r["train_filter"] == tf and r["corruption"] == cm]
        ret = np.mean([r["mean_return"] for r in sub])
        rmse = np.mean([r["mean_belief_rmse"] for r in sub])
        sv = np.mean([r["light_strip_visit_rate"] for r in sub])
        ig = np.mean([r["rmse_reduction"] for r in sub])
        sr = np.mean([r["std_reduction"] for r in sub])
        print(f"  {tf:18s} | {cm:18s} | ret={ret:7.2f} | rmse={rmse:5.3f} | strip={sv:.3f} | rmse_red={ig:.3f} | std_red={sr:.3f}")

print("\n=== TRIANGULATION 10-SEED SUMMARY ===")
conds = ["clean", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x",
         "unseen_skewed_burst_t5_12", "unseen_student_t_df3", "unseen_scale_mismatch_4x", "unseen_gradual_drift_1_to_4x"]
filts = ["B0_standard_bayes", "B2_student_t", "B4_iae_scale", "B7_wolf_imq", "B7_wolf_pred", "B8_nis_iae_simple", "Abl_no_deadzone", "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle"]
for c in conds:
    vals = []
    for f in filts:
        sub = [r for r in tri["tri_g12_evals"] if r["corruption"] == c and r["filter"] == f]
        vals.append(f"{f[:8]}={np.mean([r['mean_return'] for r in sub]):.2f}")
    print(f"  {c[:22]:22s} | " + " | ".join(vals))

print("\n=== TRIANGULATION PER-SEED CLEAN (B0 vs M2) ===")
for s in range(10):
    b0 = [r["mean_return"] for r in tri["tri_g12_evals"] if r["seed"] == s and r["corruption"] == "clean" and r["filter"] == "B0_standard_bayes"][0]
    m2r = [r["mean_return"] for r in tri["tri_g12_evals"] if r["seed"] == s and r["corruption"] == "clean" and r["filter"] == "M2_asg_nis_dz"][0]
    print(f"  seed={s}: B0={b0:8.2f}, M2={m2r:8.2f}")

stats_s = json.loads((ROOT / "outputs/g12_stats_summary.json").read_text(encoding="utf-8"))
for env_k in ("ld2d", "triangulation"):
    print(f"\n=== HOLM-BONFERRONI ({env_k}) ===")
    for t in stats_s[env_k]["pairwise_holm"]:
        tag = "*BEST*" if t["is_best_baseline"] else "      "
        print(f"  {t['corruption'][:20]:20s} vs {t['comparator']:18s} {tag} | diff={t['diff_mean']:+7.2f} CI[{t['ci95'][0]:+7.2f},{t['ci95'][1]:+7.2f}] | p_raw={t['p_raw']:.2e} p_holm={t['p_holm']:.2e}")
