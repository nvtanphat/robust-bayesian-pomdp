import json
d = json.load(open("d:/Hoc-Bayesian/DOAN/outputs/g12_stats_summary.json", encoding="utf-8"))
keep = {"B0_standard_bayes", "B7_wolf_pred", "Abl_no_deadzone", "B2_student_t", "B4_iae_scale", "B8_nis_iae_simple"}
for env in ("ld2d", "triangulation"):
    print(f"=== {env} (n_tests={d[env]['n_tests_holm']}) ===")
    for t in d[env]["pairwise_holm_all_88"]:
        if t["comparator"] in keep:
            print(f"  {t['corruption'][:18]:18s} | {t['comparator'][:15]:15s} | diff={t['diff_mean']:+7.2f} | p_raw={t['p_raw']:.2e} | p_holm={t['p_holm']:.2e}")
