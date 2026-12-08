"""Kaggle Tesla T4 Smoke Test: run official examples/lightdark2d/p3o_attention.py for 10 epochs."""
import json, os, subprocess, sys, time
from pathlib import Path

t0 = time.monotonic()
repo = Path("/kaggle/temp/particle-pomdp")
subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Sahel13/particle-pomdp.git", str(repo)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chex", "distrax", "optax", "flax", "tyro"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo)], check=True)

script = repo / "examples" / "lightdark2d" / "p3o_attention.py"
txt = script.read_text(encoding="utf-8")
txt = txt.replace("os.environ['CUDA_VISIBLE_DEVICES'] = '3'", "os.environ['CUDA_VISIBLE_DEVICES'] = '0'")
txt = txt.replace("num_epochs = 500", "num_epochs = 10")
smoke_script = repo / "examples" / "lightdark2d" / "p3o_attention_smoke.py"
smoke_script.write_text(txt, encoding="utf-8")

env = os.environ.copy()
env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"
env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
subprocess.run([sys.executable, str(smoke_script)], check=True, env=env, cwd=str(repo))

wall_sec = round(time.monotonic() - t0, 2)
summary = {"smoke_epochs": 10, "total_wall_sec": wall_sec, "status": "PASS"}
Path("/kaggle/working/p3o_smoke_summary.json").write_text(json.dumps(summary, indent=2))
print("SMOKE SUMMARY:", json.dumps(summary, indent=2), flush=True)
