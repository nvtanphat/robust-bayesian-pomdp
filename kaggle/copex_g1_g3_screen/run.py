"""Kaggle T4 G1-G3 Screening: COPEx (ICML 2026) Baseline + Misspecification Stress Test."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
os.environ["MPLBACKEND"] = "Agg"

t0 = time.monotonic()
repo = Path("/kaggle/temp/COPEx")
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-b", "budget-al", "https://github.com/yujiag21/COPEx.git", str(repo)], check=True)

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "botorch", "gpytorch", "pyro-ppl", "linear-operator",
    "hydra-core", "omegaconf", "attrdictionary", "psutil", "termcolor"
], check=True)

OUT = Path("/kaggle/working/copex_g1_g3_results.json")
res = {"g2_baseline": [], "g3_misspec": [], "errors": []}

def save():
    res["elapsed_sec"] = round(time.monotonic() - t0, 2)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

# Patch main.py directly so Hydra config_path resolves relative to main.py cleanly
patch_code = '''
import os as _os, numpy as _np, torch as _torch, algorithm.utils as _alg_utils
_CORRUPT_MODE = _os.environ.get("COPEX_CORRUPT_MODE", "clean")
_CORRUPT_SEED = int(_os.environ.get("COPEX_CORRUPT_SEED", "42"))
_rng = _np.random.default_rng(_CORRUPT_SEED)
_orig_fn_builder = _alg_utils.get_objective_cost_constraint_function
def _wrapped_builder(*args, **kwargs):
    obj_fn, cost_fn, constr_fn = _orig_fn_builder(*args, **kwargs)
    task = kwargs.get("task")
    def corrupt_obj(x):
        y = obj_fn(x)
        if _CORRUPT_MODE == "clean":
            return y
        elif _CORRUPT_MODE == "outlier_15pct":
            if _rng.random() < 0.15:
                spike = _torch.tensor(_rng.normal(0.0, 2.5), dtype=y.dtype, device=y.device)
                return y + spike
            return y
        elif _CORRUPT_MODE == "student_t_df2.5":
            noise_scale = float(getattr(task, "noise_scale", 0.1))
            t_draw = _rng.standard_t(2.5) * max(noise_scale, 0.05) * 2.0
            return y + _torch.tensor(t_draw, dtype=y.dtype, device=y.device)
        return y
    return corrupt_obj, cost_fn, constr_fn
_alg_utils.get_objective_cost_constraint_function = _wrapped_builder
'''
main_py = repo / "main.py"
orig_main = main_py.read_text(encoding="utf-8")
marker = "torch.set_default_dtype(torch.float32)"
if marker in orig_main:
    main_py.write_text(orig_main.replace(marker, marker + "\n" + patch_code, 1), encoding="utf-8")
else:
    raise RuntimeError("Marker not found in COPEx main.py")

import glob
import numpy as np

def collect_final_eigs(results_glob):
    vals = []
    for p in sorted(glob.glob(str(repo / results_glob))):
        arr = np.loadtxt(p)
        vals.append(float(arr[-1]) if np.ndim(arr) > 0 else float(arr))
    return vals

# 1. Run CES B=100 G2 clean + G3 misspec (H in {0, 1}, trials 100-102) - fast 10-step benchmark
for mode in ("clean", "outlier_15pct"):
    for lf in (0, 1):
        save_folder = f"ces_{mode}"
        group = f"ces_lf{lf}_B100_{mode}"
        st = time.monotonic()
        print(f"=== CES B=100 | mode={mode} | L={lf} ===", flush=True)
        for tr in range(100, 103):
            env = os.environ.copy()
            env["COPEX_CORRUPT_MODE"] = mode
            env["COPEX_CORRUPT_SEED"] = str(2000 + tr)
            cmd = [
                sys.executable, str(repo / "main.py"),
                "--config-name=config_ces",
                f"experiment.trial={tr}",
                f"experiment.lookahead_n_fantasies={lf}",
                "experiment.budget=100.0",
                f"paths.save_folder={save_folder}",
                f"wandb.group={group}",
                "device=cuda",
            ]
            p = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                res["errors"].append(f"ces/{mode}/L{lf}/t{tr}: rc={p.returncode} {p.stderr[-400:]}")
                print("  ERR:", p.stderr[-400:], flush=True)
                break
        vals = collect_final_eigs(f"results/ces/{save_folder}/{group}/eig_X/eig_X_*.txt")
        rec = {
            "task": "ces_B100", "mode": mode, "lookahead": lf, "n_trials": len(vals),
            "mean_final_eig": float(np.mean(vals)) if vals else None,
            "se_final_eig": float(np.std(vals) / np.sqrt(len(vals))) if len(vals) > 1 else None,
            "wall_sec": round(time.monotonic() - st, 2),
        }
        (res["g2_baseline"] if mode == "clean" else res["g3_misspec"]).append(rec)
        print(f"  -> {rec}", flush=True)
        save()

# 2. Run Location Finding G2 clean + G3 misspec (H in {0, 1}, step_size=0.1, trials 0-2)
for mode in ("clean", "outlier_15pct"):
    for lf in (0, 1):
        save_folder = f"loc_{mode}"
        group = f"lf{lf}_step0.1_{mode}"
        st = time.monotonic()
        print(f"=== Location Finding | mode={mode} | L={lf} ===", flush=True)
        for tr in range(3):
            env = os.environ.copy()
            env["COPEX_CORRUPT_MODE"] = mode
            env["COPEX_CORRUPT_SEED"] = str(1000 + tr)
            cmd = [
                sys.executable, str(repo / "main.py"),
                "--config-name=config_location_finding",
                f"experiment.trial={tr}",
                f"experiment.lookahead_n_fantasies={lf}",
                "experiment.step_size=0.1",
                f"paths.save_folder={save_folder}",
                f"wandb.group={group}",
                "device=cuda",
            ]
            p = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                res["errors"].append(f"loc/{mode}/L{lf}/t{tr}: rc={p.returncode} {p.stderr[-400:]}")
                print("  ERR:", p.stderr[-400:], flush=True)
                break
        vals = collect_final_eigs(f"results/location_finding/{save_folder}/{group}/eig_X/eig_X_*.txt")
        rec = {
            "task": "location_finding", "mode": mode, "lookahead": lf, "n_trials": len(vals),
            "mean_final_eig": float(np.mean(vals)) if vals else None,
            "se_final_eig": float(np.std(vals) / np.sqrt(len(vals))) if len(vals) > 1 else None,
            "wall_sec": round(time.monotonic() - st, 2),
        }
        (res["g2_baseline"] if mode == "clean" else res["g3_misspec"]).append(rec)
        print(f"  -> {rec}", flush=True)
        save()

print("COPEX SCREEN DONE.", flush=True)
