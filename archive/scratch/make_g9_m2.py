import json
import py_compile
from pathlib import Path

d = Path("d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_g9_m2")
d.mkdir(parents=True, exist_ok=True)
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "qucthai/p3o-g12-g9-m2",
    "title": "p3o-g12-g9-m2",
    "code_file": "run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": []
}, indent=2) + "\n", encoding="utf-8")

src = Path("d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_tri_g9/run.py").read_text(encoding="utf-8")
src = src.replace("resample_history, sample_marginal_obs, log_potential", "resample_history, sample_marginal_obs, log_potential, weighted_covar")
src = src.replace("for seed in range(10):", "for seed in []:")
src = src.replace("for seed in (0, 1, 2):", "for seed in []:", 1)
src = src.replace('for tf in ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "M2_asg_nis_dz"]:', 'for tf in ["M2_asg_nis_dz"]:')
src = src.replace("p3o_g12_tri_g9_results.json", "p3o_g12_g9_m2_results.json")
(d / "run.py").write_text(src, encoding="utf-8")
py_compile.compile(str(d / "run.py"), doraise=True)
print("OK compiled", d / "run.py")
