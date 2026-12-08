"""Kaggle T4 G10 Ablation & Held-Out Generalization: LightDark2D (5 seeds x 7 ablations x 6 conditions)."""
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
from ppomdp.envs.pomdps import LightDark2DEnv
from ppomdp.envs.pomdps.lightdark2d import mean_obs as _mobs, stddev_obs as _sobs

OUT_PATH = Path("/kaggle/working/p3o_g10_ld2d_results.json")
results = {"env": "light-dark-2d", "device": str(jax.devices()), "training_runs": [], "g10_evals": []}

def save_results():
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

env_obj = LightDark2DEnv
nh, nb = 128, 32
obs_dim = env_obj.obs_dim
gross_sigma = 3.0

def eval_ablation(rng_key, policy, policy_params, corruption_mode: str, filter_mode: str, num_trajectories: int = 1024):
    def particle_terms(z, s):
        mu, sig = _mobs(s), _sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        return -0.5 * obs_dim * r_i, -jnp.sum(jnp.log(sig)), r_i, mu, sig

    def compute_log_weights(z, particles, prior_lw, trk):
        quad_ll, log_det, r_i, mu_p, sig_p = jax.vmap(particle_terms, (None, 0))(z, particles)
        prior_w = jnp.exp(prior_lw - jax.nn.logsumexp(prior_lw))
        mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)
        obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
        epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
        z2 = jnp.mean(((z - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))
        r_mean = jnp.sum(prior_w * r_i)

        if filter_mode == "B0_standard_bayes":
            alpha_t, new_trk = jnp.array(1.0), trk
            lw = quad_ll + log_det + prior_lw
        elif filter_mode == "M2_asg_nis_dz":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_fast_only":
            new_trk = trk
            alpha_t = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_slow_only":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_t = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_no_norm_rmean":
            s_up = 0.80 * trk + 0.20 * jnp.clip(r_mean, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(r_mean, 1.0, 25.0)
            new_trk = jnp.where(r_mean > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(r_mean, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_sym_recov":
            new_trk = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_full_ll_temper":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * (quad_ll + log_det) + prior_lw
        else:
            raise ValueError(filter_mode)
        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return lw, w, alpha_t, new_trk

    def sample_true_obs(key, state, time_idx):
        k1, k2, k3 = random.split(key, 3)
        mu, sig = _mobs(state), _sobs(state)
        if corruption_mode == "clean":
            return mu + sig * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "outlier_30pct":
            is_out = random.uniform(k1) < 0.30
            return mu + jnp.where(is_out, gross_sigma * random.normal(k3, shape=(obs_dim,)), sig * random.normal(k2, shape=(obs_dim,)))
        elif corruption_mode == "student_t_df4":
            df = 4.0
            z_norm = random.normal(k1, shape=(obs_dim,))
            chi2 = 2.0 * random.gamma(k2, df / 2.0, shape=(obs_dim,))
            return mu + sig * (z_norm / jnp.sqrt(chi2 / df))
        elif corruption_mode == "scale_mismatch_5x":
            return mu + (5.0 * sig) * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "burst_5x_t8_15":
            in_burst = (time_idx >= 8) & (time_idx <= 15)
            mult = jnp.where(in_burst, 5.0, 1.0)
            return mu + (mult * sig) * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "regime_switch_t16_30":
            in_sw = time_idx >= 16
            mult = jnp.where(in_sw, 3.0, 1.0)
            return mu + (mult * sig) * random.normal(k1, shape=(obs_dim,))
        raise ValueError(corruption_mode)

    def init_belief_fn(key, obs):
        particles = env_obj.belief_prior.sample(seed=key, sample_shape=(nb,))
        prior_lw = jnp.full((nb,), -jnp.log(float(nb)))
        lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0))
        return BeliefState(particles=particles, log_weights=lw, weights=w, resampling_indices=jnp.zeros(nb, dtype=jnp.int32)), trk

    def update_belief_fn(key, b_state, trk, obs, act):
        k1, k2 = random.split(key, 2)
        res = resample_belief(k1, b_state, systematic_resampling)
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
            observations = jax.vmap(sample_true_obs, (0, 0, None))(random.split(ok_key, num_trajectories), states, time_idx)
            beliefs, trks, alphas = jax.vmap(update_belief_fn)(
                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions
            )
            b_mean = weighted_mean(beliefs.particles, beliefs.weights)
            b_err = jnp.linalg.norm(b_mean - states, axis=-1)
            return (states, actions, beliefs, trks, time_idx + 1), (rewards, b_err, states, alphas)

        k, sk = random.split(key)
        init_states = env_obj.init_dist.sample(seed=sk, sample_shape=num_trajectories)
        k, ok = custom_split(k, num_trajectories + 1)
        init_obs = jax.vmap(sample_true_obs, (0, 0, None))(ok, init_states, 0)
        init_acts = jnp.zeros((num_trajectories, policy.dim))
        k, bk = custom_split(k, num_trajectories + 1)
        init_beliefs, init_trks = jax.vmap(init_belief_fn)(bk, init_obs)
        _, (rewards, b_errs, all_states, alphas) = jax.lax.scan(
            body, (init_states, init_acts, init_beliefs, init_trks, 1),
            random.split(k, env_obj.num_time_steps),
        )
        return rewards, b_errs, all_states, alphas

    rewards, b_errs, all_states, alphas = run_eval(rng_key)
    ep_ret = np.asarray(jnp.sum(rewards, axis=0))
    final_states = np.asarray(all_states[-1])
    final_dist = np.linalg.norm(final_states[:, [0, 1]], axis=-1)
    return {
        "mean_return": float(np.mean(ep_ret)),
        "success_rate": float(np.mean(final_dist < 1.0)),
        "mean_belief_rmse": float(np.mean(np.asarray(b_errs))),
        "collapse_rate": float(np.mean(np.asarray(b_errs)[-1] > 2.0)),
        "mean_alpha": float(np.mean(np.asarray(alphas))),
    }

CONDITIONS = ["clean", "outlier_30pct", "student_t_df4", "scale_mismatch_5x", "burst_5x_t8_15", "regime_switch_t16_30"]
ABLATIONS = ["B0_standard_bayes", "M2_asg_nis_dz", "Abl_fast_only", "Abl_slow_only", "Abl_no_norm_rmean", "Abl_sym_recov", "Abl_full_ll_temper"]

for seed in [0, 1, 2, 3, 4]:
    t0 = time.monotonic()
    print(f"=== G10 LD2D | seed={seed} ===", flush=True)
    key = random.key(seed)
    encoder = AttentionEncoder(feature_fn=env_obj.feature_fn, hidden_size=128, attention_size=128, output_dim=128, num_heads=8)
    decoder = NeuralGaussDecoder(decoder_sizes=(256, 256), output_dim=env_obj.action_dim, init_log_std=constant(jnp.log(1.0)))
    policy = create_attention_policy(encoder=encoder, decoder=decoder, bijector=Block(Tanh(), ndims=1))
    key, sk = random.split(key)
    params = policy.init(sk, env_obj.state_dim, env_obj.action_dim, nh, nb)
    learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(3e-4))
    num_steps = 0
    while num_steps <= 500_000:
        key, sk = random.split(key)
        hs, bs, bi, _ = smc(
            sk, env_obj.num_time_steps, nh, nb, env_obj.belief_prior, policy, learner.params,
            env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn,
            0.001, 0.25, systematic_resampling, systematic_resampling,
        )
        num_steps += nh * (env_obj.num_time_steps + 1)
        key, sk = random.split(key)
        th, tb, _ = backward_tracing(sk, hs, bs, bi)
        key, sk = random.split(key)
        acts, parts, ws = prepare_trajectories(sk, th.actions, tb)
        key, sk = random.split(key)
        for bidx in batch_data(sk, acts.shape[0], 256):
            learner, _ = train_attention_policy(
                learner=learner, policy=policy,
                actions=acts[bidx], particles=parts[bidx], weights=ws[bidx],
            )
    results["training_runs"].append({"seed": seed, "wall_sec": round(time.monotonic() - t0, 2)})
    for cm in CONDITIONS:
        for fm in ABLATIONS:
            m = eval_ablation(random.key(9000 + seed), policy, learner.params, cm, fm)
            results["g10_evals"].append({"seed": seed, "corruption": cm, "filter": fm, **m})
            print(f"  [G10-LD2D] s={seed} {cm:20s} | {fm:18s} -> ret={m['mean_return']:.2f}, rmse={m['mean_belief_rmse']:.3f}", flush=True)
        save_results()

print("G10 LD2D DONE.", flush=True)
