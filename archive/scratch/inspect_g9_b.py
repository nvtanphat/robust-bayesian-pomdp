import json
d = json.load(open("results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json", encoding="utf-8"))
print("=== PROTOCOL B CLEAN ===")
for r in d["g9_protocol_b"]:
    if r["corruption"] == "clean":
        print(f"{r['train_filter']:18s} s={r['seed']} | ret={r['mean_return']:6.2f} | err={r['mean_belief_rmse']:.3f} | strip={r['light_strip_visit_rate']:.3f} | alpha={r['mean_alpha']:.3f} | frr={r['false_rejection_strip']:.3f}")
print("=== PROTOCOL A CLEAN ===")
for r in d["g9_protocol_a"]:
    if r["corruption"] == "clean" and r["filter"] in ("B0_standard_bayes", "M2_asg_nis_dz", "B2_student_t"):
        print(f"{r['filter']:18s} s={r['seed']} | ret={r['mean_return']:6.2f} | err={r['mean_belief_rmse']:.3f} | strip={r['light_strip_visit_rate']:.3f} | alpha={r['mean_alpha']:.3f} | frr={r['false_rejection_strip']:.3f}")
