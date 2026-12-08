"""Kaggle T4 G7 Screening: 10 Filters (B0..B7, M1: ASG v2, Oracle) x 3 Seeds x 2 Envs x 5 Dev Conditions."""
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

t_start = time.monotonic()
repo = Path("/kaggle/temp/particle-pomdp")
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Sahel13/particle-pomdp.git", str(repo)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chex", "distrax", "optax", "flax", "tyro", "brax"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo)], check=True)
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "experiments"))

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import optax
from jax import random, numpy as jnp
from flax.linen.initializers import constant
from flax.training.train_state import TrainState
from distrax import Block

from ppomdp.smc import smc, backward_tracing
from ppomdp.bijector import Tanh
from ppomdp.core import BeliefState
from ppomdp.policy.arch import AttentionEncoder, NeuralGaussDecoder
from ppomdp.policy.attention import create_attention_policy, train_attention_policy
from ppomdp.utils import batch_data, prepare_trajectories, policy_evaluation, custom_split
from ppomdp.smc.utils import (
    systematic_resampling,
    resample_belief,
    propagate_belief,
    effective_sample_size,
    weighted_mean,
)
from ppomdp.envs.pomdps import LightDark2DEnv, TriangulationEnv

OUT_PATH = Path("/kaggle/working/p3o_g7_results.json")
results = {"device": str(jax.devices()), "training_runs": [], "g7_evals": []}

def save_results():
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

def eval_policy_filter(
    rng_key, env_obj, env_name: str, policy, policy_params,
    num_trajectories: int, num_belief_particles: int,
    corruption_mode: str, filter_mode: str,
):
    obs_dim = env_obj.obs_dim
    if env_name == "light-dark-2d":
        from ppomdp.envs.pomdps.lightdark2d import mean_obs as _mobs, stddev_obs as _sobs
        gross_sigma = 3.0
    elif env_name == "triangulation":
        from ppomdp.envs.pomdps.triangulation import mean_obs as _mobs, stddev_obs as _sobs
        gross_sigma = float(60.0 * np.pi / 180.0)
    else:
        raise ValueError(env_name)

    def particle_terms(z, s):
        mu = _mobs(s)
        sig = _sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        quad_ll = -0.5 * obs_dim * r_i
        log_det = -jnp.sum(jnp.log(sig))
        norm_const = -0.5 * obs_dim * jnp.log(2.0 * jnp.pi)
        return quad_ll, log_det, norm_const, r_i, mu, sig

    def ess_bisect(nom_ll, prior_lw):
        target = 0.50 * float(num_belief_particles)
        def ess_at(a):
            lw = a * nom_ll + prior_lw
            return effective_sample_size(lw)
        lo, hi = jnp.array(0.05), jnp.array(1.0)
        def step(_, bounds):
            l, h = bounds
            m = 0.5 * (l + h)
            cond = ess_at(m) >= target
            return (jnp.where(cond, m, l), jnp.where(cond, h, m))
        lo, hi = jax.lax.fori_loop(0, 8, step, (lo, hi))
        return jnp.where(ess_at(1.0) >= target, 1.0, lo)

    def compute_log_weights(z, particles, prior_lw, tracker_state):
        quad_ll, log_det, norm_const, r_i, mu_p, sig_p = jax.vmap(particle_terms, (None, 0))(z, particles)
        nom_ll = quad_ll + log_det + norm_const
        prior_w = jnp.exp(prior_lw - jax.nn.logsumexp(prior_lw))
        r_fast = jnp.min(r_i)
        r_mean = jnp.sum(prior_w * r_i)
        mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)
        obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
        epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
        z2 = jnp.mean(((z - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))

        if filter_mode == "B0_standard_bayes":
            lw = quad_ll + log_det + prior_lw
            alpha_t = jnp.array(1.0)
            new_tracker = tracker_state
        elif filter_mode == "B1_fixed_tempered":
            alpha_t = jnp.array(0.25)
            lw = alpha_t * (quad_ll + log_det) + prior_lw
            new_tracker = tracker_state
        elif filter_mode == "B2_student_t":
            nu = 2.5
            lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw
            alpha_t = jnp.array(1.0)
            new_tracker = tracker_state
        elif filter_mode == "B3_beta_div":
            beta = 0.2
            p_beta = jnp.exp(beta * nom_ll)
            int_term = ((2.0 * jnp.pi) ** (-0.5 * beta * obs_dim)) * ((1.0 + beta) ** (-0.5 * obs_dim)) * jnp.prod(sig_p ** (-beta), axis=-1)
            ll_beta = (p_beta / beta) - (int_term / (1.0 + beta))
            lw = ll_beta + prior_lw
            alpha_t = jnp.array(1.0)
            new_tracker = tracker_state
        elif filter_mode == "B4_iae_scale":
            s_new = 0.85 * tracker_state + 0.15 * jnp.clip(r_mean, 1.0, 25.0)
            alpha_t = 1.0 / jnp.maximum(s_new, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
            new_tracker = s_new
        elif filter_mode == "B5_ess_tempering":
            alpha_t = ess_bisect(quad_ll + log_det, prior_lw)
            lw = alpha_t * (quad_ll + log_det) + prior_lw
            new_tracker = tracker_state
        elif filter_mode == "B6_asg_v1":
            nom_lw = quad_ll + log_det + prior_lw
            nom_w = jnp.exp(nom_lw - jax.nn.logsumexp(nom_lw))
            r_post = jnp.sum(nom_w * r_i)
            alpha_t = jnp.minimum(1.0, 3.0 / jnp.maximum(r_post, 1e-6))
            lw = alpha_t * quad_ll + log_det + prior_lw
            new_tracker = tracker_state
        elif filter_mode == "B7_wolf_imq":
            c2 = 4.0
            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / c2), 0.05, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
            new_tracker = tracker_state
        elif filter_mode == "M1_asg_v2":
            s_up = 0.80 * tracker_state + 0.20 * jnp.minimum(r_fast, 16.0)
            s_dn = 0.50 * tracker_state + 0.50 * jnp.maximum(1.0, r_fast)
            s_new = jnp.where(r_fast > tracker_state, s_up, s_dn)
            S_t = jnp.maximum(r_fast, s_new)
            alpha_t = jnp.clip(2.0 / jnp.maximum(S_t, 1e-6), 0.05, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
            new_tracker = s_new
        elif filter_mode == "M2_asg_nis":
            s_up = 0.80 * tracker_state + 0.20 * jnp.clip(z2, 1.0, 16.0)
            s_dn = 0.50 * tracker_state + 0.50 * jnp.clip(z2, 1.0, 16.0)
            s_new = jnp.where(z2 > tracker_state, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.clip(1.0 / jnp.maximum(s_new, 1.0), 0.05, 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
            new_tracker = s_new
        elif filter_mode == "Oracle":
            if corruption_mode == "scale_mismatch_3x":
                alpha_t = jnp.array(1.0 / 9.0)
                lw = alpha_t * quad_ll + log_det + prior_lw
            elif corruption_mode == "student_t_df2.5":
                nu = 2.5
                lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw
                alpha_t = jnp.array(1.0)
            else:
                alpha_t = jnp.array(1.0)
                lw = quad_ll + log_det + prior_lw
            new_tracker = tracker_state
        else:
            raise ValueError(filter_mode)

        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return lw, w, alpha_t, new_tracker

    def sample_true_obs(key, state):
        k1, k2, k3 = random.split(key, 3)
        mu = _mobs(state)
        sig = _sobs(state)
        if corruption_mode == "clean":
            return mu + sig * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "outlier_10pct":
            is_out = random.uniform(k1) < 0.10
            return mu + jnp.where(is_out, gross_sigma * random.normal(k3, shape=(obs_dim,)), sig * random.normal(k2, shape=(obs_dim,)))
        elif corruption_mode == "outlier_20pct":
            is_out = random.uniform(k1) < 0.20
            return mu + jnp.where(is_out, gross_sigma * random.normal(k3, shape=(obs_dim,)), sig * random.normal(k2, shape=(obs_dim,)))
        elif corruption_mode == "student_t_df2.5":
            df = 2.5
            z_norm = random.normal(k1, shape=(obs_dim,))
            chi2 = 2.0 * random.gamma(k2, df / 2.0, shape=(obs_dim,))
            return mu + sig * (z_norm / jnp.sqrt(chi2 / df))
        elif corruption_mode == "scale_mismatch_3x":
            return mu + (3.0 * sig) * random.normal(k1, shape=(obs_dim,))
        raise ValueError(corruption_mode)

    def init_belief_fn(key, obs):
        particles = env_obj.belief_prior.sample(seed=key, sample_shape=(num_belief_particles,))
        prior_lw = jnp.full((num_belief_particles,), -jnp.log(float(num_belief_particles)))
        lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0))
        return BeliefState(
            particles=particles, log_weights=lw, weights=w,
            resampling_indices=jnp.zeros(num_belief_particles, dtype=jnp.int32),
        ), trk

    def update_belief_fn(key, belief_state, trk, obs, act):
        k1, k2 = random.split(key, 2)
        res = resample_belief(k1, belief_state, systematic_resampling)
        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)
        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk)
        return res._replace(particles=parts, log_weights=lw, weights=w), new_trk, alpha_t

    @jax.jit
    def run_eval(key):
        def body(val, k):
            states, actions, beliefs, trks, time_idx = val
            k, ak = random.split(k)
            k, bk = custom_split(k, num_trajectories + 1)
            res_b = jax.vmap(resample_belief, in_axes=(0, 0, None))(bk, beliefs, systematic_resampling)
            _, means = policy.sample(rng_key=ak, particles=res_b.particles, weights=res_b.weights, params=policy_params)
            actions = means
            k, sk = custom_split(k, num_trajectories + 1)
            states = jax.vmap(env_obj.trans_model.sample)(sk, states, actions)
            rewards = jax.vmap(env_obj.reward_fn, (0, 0, None))(states, actions, time_idx)
            k, ok_key, bk_key = random.split(k, 3)
            observations = jax.vmap(sample_true_obs)(random.split(ok_key, num_trajectories), states)
            beliefs, trks, alphas = jax.vmap(update_belief_fn)(
                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions
            )
            ess = effective_sample_size(beliefs.log_weights) / float(num_belief_particles)
            b_mean = weighted_mean(beliefs.particles, beliefs.weights)
            b_err = jnp.linalg.norm(b_mean - states, axis=-1)
            return (states, actions, beliefs, trks, time_idx + 1), (rewards, b_err, ess, states, alphas)

        k, sk = random.split(key)
        init_states = env_obj.init_dist.sample(seed=sk, sample_shape=num_trajectories)
        k, ok = custom_split(k, num_trajectories + 1)
        init_obs = jax.vmap(sample_true_obs)(ok, init_states)
        init_acts = jnp.zeros((num_trajectories, policy.dim))
        k, bk = custom_split(k, num_trajectories + 1)
        init_beliefs, init_trks = jax.vmap(init_belief_fn)(bk, init_obs)
        _, (rewards, b_errs, ess_ratios, all_states, alphas) = jax.lax.scan(
            body, (init_states, init_acts, init_beliefs, init_trks, 1),
            random.split(k, env_obj.num_time_steps),
        )
        return rewards, b_errs, ess_ratios, all_states, alphas

    t_eval = time.monotonic()
    rewards, b_errs, ess_ratios, all_states, alphas = run_eval(rng_key)
    eval_sec = round(time.monotonic() - t_eval, 2)
    ep_ret = np.asarray(jnp.sum(rewards, axis=0))
    final_states = np.asarray(all_states[-1])
    pos_idx = [0, 1] if env_name == "light-dark-2d" else [0, 2]
    final_dist = np.linalg.norm(final_states[:, pos_idx], axis=-1)
    return {
        "mean_return": float(np.mean(ep_ret)),
        "se_return": float(np.std(ep_ret, ddof=1) / np.sqrt(len(ep_ret))),
        "mean_final_dist": float(np.mean(final_dist)),
        "mean_belief_rmse": float(np.mean(np.asarray(b_errs))),
        "mean_ess_ratio": float(np.mean(np.asarray(ess_ratios))),
        "mean_alpha": float(np.mean(np.asarray(alphas))),
        "collapse_rate": float(np.mean(np.asarray(b_errs)[-1] > 2.0)),
        "eval_sec": eval_sec,
    }

ENV_SPECS = {
    "light-dark-2d": {"env": LightDark2DEnv, "nh": 128, "nb": 32, "slew": 0.001, "temp": 0.25, "lr": 3e-4, "bs": 256, "steps": 500_000},
    "triangulation": {"env": TriangulationEnv, "nh": 128, "nb": 32, "slew": 0.05, "temp": 0.1, "lr": 1e-3, "bs": 256, "steps": 500_000},
}
CORRUPTIONS = ["clean", "outlier_10pct", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x"]
FILTERS = [
    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",
    "B4_iae_scale", "B5_ess_tempering", "B6_asg_v1", "B7_wolf_imq", "M1_asg_v2", "M2_asg_nis", "Oracle"
]

for env_name, cfg in ENV_SPECS.items():
    env_obj = cfg["env"]
    nh, nb = cfg["nh"], cfg["nb"]
    for seed in [0, 1, 2]:
        t0 = time.monotonic()
        print(f"=== Training P3O Attention | {env_name} | seed={seed} ===", flush=True)
        key = random.key(seed)
        encoder = AttentionEncoder(feature_fn=env_obj.feature_fn, hidden_size=128, attention_size=128, output_dim=128, num_heads=8)
        decoder = NeuralGaussDecoder(decoder_sizes=(256, 256), output_dim=env_obj.action_dim, init_log_std=constant(jnp.log(1.0)))
        policy = create_attention_policy(encoder=encoder, decoder=decoder, bijector=Block(Tanh(), ndims=1))
        key, sk = random.split(key)
        params = policy.init(sk, env_obj.state_dim, env_obj.action_dim, nh, nb)
        learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(cfg["lr"]))

        num_steps = 0
        while num_steps <= cfg["steps"]:
            key, sk = random.split(key)
            hs, bs, bi, _ = smc(
                sk, env_obj.num_time_steps, nh, nb, env_obj.belief_prior, policy, learner.params,
                env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn,
                cfg["slew"], cfg["temp"], systematic_resampling, systematic_resampling,
            )
            num_steps += nh * (env_obj.num_time_steps + 1)
            key, sk = random.split(key)
            th, tb, _ = backward_tracing(sk, hs, bs, bi)
            key, sk = random.split(key)
            acts, parts, ws = prepare_trajectories(sk, th.actions, tb)
            key, sk = random.split(key)
            for bidx in batch_data(sk, acts.shape[0], cfg["bs"]):
                learner, _ = train_attention_policy(
                    learner=learner, policy=policy,
                    actions=acts[bidx], particles=parts[bidx], weights=ws[bidx],
                )

        key, sk = random.split(key)
        rewards, *_ = policy_evaluation(
            sk, env_obj.num_time_steps, 1024, nb, env_obj.init_dist, env_obj.belief_prior,
            policy, learner.params, env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn, stochastic=False,
        )
        final_ret = float(jnp.mean(jnp.sum(rewards, axis=0)))
        wall = round(time.monotonic() - t0, 2)
        print(f"  trained in {wall}s | eval_ret={final_ret:.2f}", flush=True)
        results["training_runs"].append({"env": env_name, "seed": seed, "wall_sec": wall, "num_steps": num_steps, "final_train_return": final_ret})
        save_results()

        for cmode in CORRUPTIONS:
            for fmode in FILTERS:
                subk = random.key(5000 + seed)  # paired initial states & noise per seed!
                m = eval_policy_filter(
                    subk, env_obj, env_name, policy, learner.params,
                    num_trajectories=1024, num_belief_particles=nb,
                    corruption_mode=cmode, filter_mode=fmode,
                )
                row = {"env": env_name, "seed": seed, "corruption": cmode, "filter": fmode, **m}
                results["g7_evals"].append(row)
                print(f"  [G7] {env_name} s={seed} {cmode:17s} | {fmode:18s} -> ret={m['mean_return']:.2f}, b_rmse={m['mean_belief_rmse']:.3f}, col={m['collapse_rate']:.3f}", flush=True)
            save_results()

print("P3O G7 SCREENING DONE.", flush=True)
