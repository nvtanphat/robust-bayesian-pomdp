"""Kaggle T4 G2 Baselines: DVRL, SLAC, DualSMC from Sahel13/particle-pomdp."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70"
os.environ["WANDB_MODE"] = "disabled"
os.environ["MPLBACKEND"] = "Agg"

t0 = time.monotonic()
repo = Path("/kaggle/temp/particle-pomdp")
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Sahel13/particle-pomdp.git", str(repo)], check=True)
# Fix upstream import drift: ppomdp.envs.core removed MDPEnv while baselines/common.py still type-hints it
common_py = repo / "baselines" / "common.py"
txt_common = common_py.read_text(encoding="utf-8")
if "from ppomdp.envs.core import MDPEnv, POMDPEnv" in txt_common:
    common_py.write_text(txt_common.replace("from ppomdp.envs.core import MDPEnv, POMDPEnv", "from ppomdp.envs.core import POMDPEnv\nMDPEnv = POMDPEnv"), encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chex", "distrax", "optax", "flax", "tyro", "brax"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo)], check=True)

OUT = Path("/kaggle/working/p3o_baselines_results.json")
results = {"runs": [], "errors": []}

def save():
    results["elapsed_sec"] = round(time.monotonic() - t0, 2)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

RUNS = [
    ("dvrl", "experiments/dvrl_experiment.py", "light-dark-2d", ["--total_time_steps", "200000", "--batch_size", "256", "--num_batches", "8"]),
    ("slac", "experiments/slac_experiment.py", "light-dark-2d", ["--total_time_steps", "200000", "--batch_size", "16"]),
    ("dsmc", "experiments/dsmc_experiment.py", "light-dark-2d", ["--total_time_steps", "200000", "--num_planner_steps", "5", "--num_planner_particles", "32", "--batch_size", "256", "--num_batches", "8"]),
    ("dvrl", "experiments/dvrl_experiment.py", "triangulation", ["--total_time_steps", "200000", "--batch_size", "256", "--num_batches", "8"]),
    ("slac", "experiments/slac_experiment.py", "triangulation", ["--total_time_steps", "200000", "--batch_size", "16"]),
    ("dsmc", "experiments/dsmc_experiment.py", "triangulation", ["--total_time_steps", "200000", "--num_planner_steps", "5", "--num_planner_particles", "32", "--batch_size", "256", "--num_batches", "8"]),
]

for algo, script_rel, env_id, extra in RUNS:
    for seed in (0, 1):
        cmd = [
            sys.executable, str(repo / script_rel),
            "--env_id", env_id,
            "--num_seeds", "1",
            "--starting_seed", str(seed),
            "--cuda_device", "0",
            "--num_belief_particles", "32",
            "--no-use_logger",
            *extra,
        ]
        st = time.monotonic()
        print(f"=== Running {algo} | {env_id} | seed={seed} ===", flush=True)
        try:
            proc = subprocess.run(cmd, cwd=str(repo / "experiments"), capture_output=True, text=True, timeout=1200)
            wall = round(time.monotonic() - st, 2)
            curve = []
            for ln in proc.stdout.splitlines():
                m = re.search(r"Step:\s*(\d+)\s*\|\s*Average return:\s*([-+]?\d*\.?\d+)", ln)
                if m:
                    curve.append({"step": int(m.group(1)), "avg_return": float(m.group(2))})
            rec = {
                "algo": algo, "env": env_id, "seed": seed, "returncode": proc.returncode,
                "wall_sec": wall, "final_return": curve[-1]["avg_return"] if curve else None,
                "curve": curve, "stderr_tail": proc.stderr[-800:],
            }
            results["runs"].append(rec)
            print(f"  done in {wall}s | rc={proc.returncode} | final={rec['final_return']}", flush=True)
            if proc.returncode != 0:
                print("  STDERR:", proc.stderr[-500:], flush=True)
        except Exception as e:
            results["errors"].append(f"{algo}/{env_id}/s{seed}: {e}")
        save()

print("BASELINES DONE. total_sec=", round(time.monotonic() - t0, 2), flush=True)
