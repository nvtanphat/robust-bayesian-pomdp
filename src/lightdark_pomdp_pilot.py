"""Minimum Decisive Pilot: 2D Light-Dark Active Localization POMDP (CPU, <10s)."""
from __future__ import annotations

import time
import numpy as np


class LightDark2D:
    """2D Light-Dark POMDP: agent must reach goal=(0, 0) under position-dependent observation noise."""

    def __init__(self, light_x: float = 4.0, sigma_min: float = 0.05, sigma_dark: float = 2.0, step_max: float = 0.5):
        self.light_x = float(light_x)
        self.sigma_min = float(sigma_min)
        self.sigma_dark = float(sigma_dark)
        self.step_max = float(step_max)
        self.goal = np.array([0.0, 0.0], dtype=np.float64)
        self.sigma_dyn = 0.05

    def obs_std(self, x: np.ndarray) -> np.ndarray:
        # Smooth light-dark profile: low noise near x = light_x, high noise elsewhere
        dx = x[..., 0] - self.light_x
        return self.sigma_min + self.sigma_dark * (1.0 - np.exp(-0.5 * (dx / 1.0) ** 2))

    def step(self, state: np.ndarray, action: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
        act = np.clip(action, -self.step_max, self.step_max)
        next_s = state + act + rng.normal(0.0, self.sigma_dyn, size=2)
        obs = next_s + rng.normal(0.0, self.obs_std(next_s), size=2)
        cost = float(np.sum((next_s - self.goal) ** 2) + 0.05 * np.sum(act ** 2))
        return next_s, obs, -cost


class ParticleFilter:
    """Sequential Monte Carlo belief filter for 2D Light-Dark."""

    def __init__(self, env: LightDark2D, n_particles: int = 200, rng: np.random.Generator | None = None):
        self.env = env
        self.N = int(n_particles)
        self.rng = rng or np.random.default_rng(0)
        self.particles = np.zeros((self.N, 2), dtype=np.float64)
        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)

    def reset(self, init_mean: np.ndarray, init_std: float = 1.5) -> None:
        self.particles = self.rng.normal(init_mean, init_std, size=(self.N, 2))
        self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)

    def update(self, action: np.ndarray, obs: np.ndarray) -> None:
        act = np.clip(action, -self.env.step_max, self.env.step_max)
        self.particles = self.particles + act + self.rng.normal(0.0, self.env.sigma_dyn, size=(self.N, 2))
        sig = self.env.obs_std(self.particles)  # [N]
        diff2 = np.sum((obs[None, :] - self.particles) ** 2, axis=1)
        log_lik = -0.5 * diff2 / (sig ** 2) - 2.0 * np.log(sig)
        log_w = np.log(np.maximum(self.weights, 1e-12)) + log_lik
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        self.weights = w / np.sum(w)

        ess = 1.0 / np.sum(self.weights ** 2)
        if ess < 0.5 * self.N:
            # Systematic resampling
            positions = (self.rng.random() + np.arange(self.N)) / self.N
            cumsum = np.cumsum(self.weights)
            idx = np.searchsorted(cumsum, positions)
            idx = np.clip(idx, 0, self.N - 1)
            self.particles = self.particles[idx]
            self.weights = np.full(self.N, 1.0 / self.N, dtype=np.float64)

    def mean_and_var(self) -> tuple[np.ndarray, float]:
        mu = np.sum(self.particles * self.weights[:, None], axis=0)
        var = float(np.sum(self.weights * np.sum((self.particles - mu[None, :]) ** 2, axis=1)))
        return mu, var


def select_action(pf: ParticleFilter, env: LightDark2D, policy: str, step_idx: int, horizon: int = 20) -> np.ndarray:
    mu, var = pf.mean_and_var()
    if policy == "Greedy_MAP":
        best_idx = int(np.argmax(pf.weights))
        s_map = pf.particles[best_idx]
        return np.clip(env.goal - s_map, -env.step_max, env.step_max)
    if policy == "QMDP":
        # Mean of MDP optimal actions over belief particles
        acts = np.clip(env.goal[None, :] - pf.particles, -env.step_max, env.step_max)
        return np.sum(acts * pf.weights[:, None], axis=0)
    if policy == "Active_InfoGain":
        # Candidate actions: 8-direction + direct-to-goal + direct-to-light
        cands = [np.clip(env.goal - mu, -env.step_max, env.step_max)]
        light_target = np.array([env.light_x, mu[1]], dtype=np.float64)
        cands.append(np.clip(light_target - mu, -env.step_max, env.step_max))
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            cands.append(env.step_max * np.array([np.cos(ang), np.sin(ang)]))

        rem_frac = max(0.0, (horizon - step_idx) / float(horizon))
        info_weight = 4.0 * rem_frac  # Explore early when horizon remains, exploit goal later
        best_a, best_score = cands[0], -1e18
        for a in cands:
            next_p = pf.particles + a[None, :]
            goal_cost = float(np.sum(pf.weights * np.sum((next_p - env.goal[None, :]) ** 2, axis=1)))
            # Expected posterior variance reduction proxy: higher when obs_std is small & prior var is large
            sig = env.obs_std(next_p)
            exp_obs_var = float(np.sum(pf.weights * (sig ** 2)))
            info_gain = np.log(1.0 + var / max(exp_obs_var, 1e-6))
            score = -goal_cost + info_weight * info_gain
            if score > best_score:
                best_score = score
                best_a = a
        return best_a
    raise ValueError(policy)


def run_pilot(n_episodes: int = 50, horizon: int = 20, seed: int = 42) -> None:
    env = LightDark2D()
    t0 = time.perf_counter()
    for policy in ("Greedy_MAP", "QMDP", "Active_InfoGain"):
        rng = np.random.default_rng(seed)
        returns, final_dists, belief_rmses, successes = [], [], [], []
        for _ in range(n_episodes):
            init_mean = np.array([-2.0, 1.0], dtype=np.float64)
            true_s = rng.normal(init_mean, 1.5)
            pf = ParticleFilter(env, n_particles=200, rng=np.random.default_rng(rng.integers(0, 100000)))
            pf.reset(init_mean, 1.5)
            ep_ret = 0.0
            for t in range(horizon):
                a = select_action(pf, env, policy, t, horizon)
                true_s, obs, r = env.step(true_s, a, rng)
                pf.update(a, obs)
                ep_ret += r
            mu_final, _ = pf.mean_and_var()
            f_dist = float(np.linalg.norm(true_s - env.goal))
            returns.append(ep_ret)
            final_dists.append(f_dist)
            belief_rmses.append(float(np.linalg.norm(mu_final - true_s)))
            successes.append(float(f_dist < 0.5))
        print(
            f"{policy:16s} | return={np.mean(returns):7.2f} +/- {np.std(returns):5.2f} "
            f"| final_dist={np.mean(final_dists):.3f} | belief_err={np.mean(belief_rmses):.3f} "
            f"| success(<0.5)={np.mean(successes):.2%}"
        )
    print(f"Pilot completed in {time.perf_counter() - t0:.2f}s on CPU")


if __name__ == "__main__":
    run_pilot()
