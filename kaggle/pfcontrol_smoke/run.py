"""Kaggle T4 G1-G2 Smoke: pypomp/pf_control (NeurIPS 2026) pytest + CartPole + Ant."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70"
os.environ["WANDB_MODE"] = "disabled"
os.environ["MPLBACKEND"] = "Agg"

t0 = time.monotonic()
parent = Path("/kaggle/temp")
parent.mkdir(parents=True, exist_ok=True)
repo = parent / "control"
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pypomp/pf_control.git", str(repo)], check=True)

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "pypomp @ git+https://github.com/pypomp/pypomp@96fe0708b88b8b9d72e8d61db2131b37ee62fb74",
    "flax", "optax", "gymnasium[mujoco]", "pyyaml", "statsmodels"
], check=True)

OUT = Path("/kaggle/working/pfcontrol_smoke_results.json")
res = {"pytest": {}, "runs": []}

def save():
    res["elapsed_sec"] = round(time.monotonic() - t0, 2)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

# 0. Shim jax.tree_map for older gymnax on newer JAX
(parent / "sitecustomize.py").write_text(
    "import jax\nif not hasattr(jax, 'tree_map'):\n    jax.tree_map = jax.tree_util.tree_map\n",
    encoding="utf-8",
)
base_env = os.environ.copy()
base_env["PYTHONPATH"] = f"{parent}:{base_env.get('PYTHONPATH', '')}".rstrip(":")

# 1. Pytest on CPU
env_cpu = base_env.copy()
env_cpu["JAX_PLATFORMS"] = "cpu"
pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "control/tests"], cwd=str(parent), env=env_cpu, capture_output=True, text=True)
res["pytest"] = {"rc": pt.returncode, "stdout": pt.stdout, "stderr": pt.stderr[-1000:]}
print("PYTEST:", pt.returncode, pt.stdout, pt.stderr[-500:], flush=True)
save()

# 2. CartPole & MuJoCo Ant PF-MB smoke
for name, cmd in [
    ("cartpole_default", [sys.executable, "control/scripts/cartpole/run_cartpole.py", "--config", "control/configs/cartpole_default.yaml", "--output-json", "/kaggle/working/cartpole_out.json"]),
    ("mujoco_ant_no_pos_10ep", [sys.executable, "control/scripts/mujoco/run_mujoco.py", "--config", "control/configs/mujoco_ant_no_position.yaml", "--output-json", "/kaggle/working/ant_out.json"]),
]:
    st = time.monotonic()
    print(f"=== Running {name} ===", flush=True)
    p = subprocess.run(cmd, cwd=str(parent), env=base_env, capture_output=True, text=True, timeout=1500)
    wall = round(time.monotonic() - st, 2)
    print(f"  rc={p.returncode} wall={wall}s\n  tail={p.stdout[-1000:]}", flush=True)
    if p.returncode != 0:
        print("  STDERR:", p.stderr[-1000:], flush=True)
    res["runs"].append({
        "name": name, "rc": p.returncode, "wall_sec": wall,
        "stdout_tail": p.stdout[-2500:], "stderr_tail": p.stderr[-1500:],
    })
    save()

print("PFCONTROL SMOKE DONE.", flush=True)
