"""Full 5-seed + ablation runner for 2D Light-Dark Active Localization POMDP."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.lightdark_pomdp_pilot import LightDark2D, ParticleFilter, select_action


def eval_config(
    env: LightDark2D,
    policy: str,
    n_particles: int,
    n_episodes: int,
    horizon: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    returns, final_dists, belief_rmses, successes = [], [], [], []
    t0 = time.perf_counter()
    for _ in range(n_episodes):
        init_mean = np.array([-2.0, 1.0], dtype=np.float64)
        true_s = rng.normal(init_mean, 1.5)
        pf = ParticleFilter(env, n_particles=n_particles, rng=np.random.default_rng(rng.integers(0, 1000000)))
        pf.reset(init_mean, 1.5)
        ep_ret = 0.0
        for t in range(horizon):
            a = select_action(pf, env, policy, t, horizon)
            true_s, obs, r = env.step(true_s, a, rng)
            pf.update(a, obs)
            ep_ret += r
        mu_f, _ = pf.mean_and_var()
        f_dist = float(np.linalg.norm(true_s - env.goal))
        returns.append(ep_ret)
        final_dists.append(f_dist)
        belief_rmses.append(float(np.linalg.norm(mu_f - true_s)))
        successes.append(float(f_dist < 0.5))
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_final_dist": float(np.mean(final_dists)),
        "mean_belief_rmse": float(np.mean(belief_rmses)),
        "success_rate": float(np.mean(successes)),
        "runtime_sec": float(time.perf_counter() - t0),
    }


def main() -> None:
    out_dir = Path("research/runs/lightdark_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. Main 5-seed comparison (100 episodes/seed)
    env_main = LightDark2D()
    for policy in ("Greedy_MAP", "QMDP", "Active_InfoGain"):
        for seed in (42, 43, 44, 45, 46):
            res = eval_config(env_main, policy, n_particles=200, n_episodes=100, horizon=20, seed=seed)
            rows.append({"exp": "main_5seed", "policy": policy, "n_particles": 200, "sigma_dark": 2.0, "seed": seed, **res})

    # 2. Particle count ablation (seed=42, 100 episodes)
    for n_p in (50, 200, 500):
        for policy in ("QMDP", "Active_InfoGain"):
            res = eval_config(env_main, policy, n_particles=n_p, n_episodes=100, horizon=20, seed=42)
            rows.append({"exp": "ablation_particles", "policy": policy, "n_particles": n_p, "sigma_dark": 2.0, "seed": 42, **res})

    # 3. Dark noise ablation (seed=42, 100 episodes)
    for sig_d in (1.0, 2.0, 4.0):
        env_d = LightDark2D(sigma_dark=sig_d)
        for policy in ("Greedy_MAP", "QMDP", "Active_InfoGain"):
            res = eval_config(env_d, policy, n_particles=200, n_episodes=100, horizon=20, seed=42)
            rows.append({"exp": "ablation_dark_noise", "policy": policy, "n_particles": 200, "sigma_dark": sig_d, "seed": 42, **res})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)

    print("=== MAIN 5-SEED SUMMARY (mean +/- std across 5 seeds) ===")
    m5 = df[df["exp"] == "main_5seed"].groupby("policy", sort=False)[["mean_return", "mean_final_dist", "mean_belief_rmse", "success_rate"]].agg(["mean", "std"])
    print(m5.to_string())

    print("\n=== ABLATION: PARTICLES ===")
    print(df[df["exp"] == "ablation_particles"][["policy", "n_particles", "mean_return", "success_rate", "runtime_sec"]].to_string(index=False))

    print("\n=== ABLATION: DARK NOISE ===")
    print(df[df["exp"] == "ablation_dark_noise"][["policy", "sigma_dark", "mean_return", "success_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
