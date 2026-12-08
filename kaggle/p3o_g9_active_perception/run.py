"""Kaggle T4 G9 Active Perception Preservation: Protocol A (Frozen Policy) vs Protocol B (Retrained Policy) on LightDark2D."""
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

import ppomdp.smc._smc as smc_mod
from ppomdp.smc import smc, backward_tracing
from ppomdp.bijector import Tanh
from ppomdp.core import BeliefState, ObservationModel
from ppomdp.policy.arch import AttentionEncoder, NeuralGaussDecoder
from ppomdp.policy.attention import create_attention_policy, train_attention_policy
from ppomdp.utils import batch_data, prepare_trajectories, custom_split
from ppomdp.smc.utils import (
    systematic_resampling,
    resample_belief,
    propagate_belief,
    effective_sample_size,
    weighted_mean,
    reweight_belief as orig_reweight_belief,
)
from ppomdp.envs.pomdps import LightDark2DEnv
from ppomdp.envs.pomdps.lightdark2d import mean_obs as _mobs, stddev_obs as _sobs

OUT_PATH = Path("/kaggle/working/p3o_g9_results.json")
results = {"device": str(jax.devices()), "protocol_a": [], "protocol_b": []}

def save_results():
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

env_obj = LightDark2DEnv
nh, nb = 128, 32
obs_dim = env_obj.obs_dim

def eval_active_perception(rng_key, policy, policy_params, corruption_mode: str, filter_mode: str, num_trajectories: int = 1024):
    def particle_terms(z, s):
        mu = _mobs(s)
        sig = _sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        quad_ll = -0.5 * obs_dim * r_i
        log_det = -jnp.sum(jnp.log(sig))
        norm_const = -0.5 * obs_dim * jnp.log(2.0 * jnp.pi)
        return quad_ll, log_det, norm_const, r_i, mu, sig

    def compute_log_weights(z, particles, prior_lw, trk):
        quad_ll, log_det, norm_const, r_i, mu_p, sig_p = jax.vmap(particle_terms, (None, 0))(z, particles)
        nom_ll = quad_ll + log_det + norm_const
        prior_w = jnp.exp(prior_lw - jax.nn.logsumexp(prior_lw))

        # Law-of-Total-Variance Normalized Predictive Innovation (NIS)
        mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)
        obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
        epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
        z2 = jnp.mean(((z - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))

        if filter_mode == "standard_bayes":
            lw = quad_ll + log_det + prior_lw
            alpha_t, new_trk = jnp.array(1.0), trk
        elif filter_mode == "student_t_nu2.5":
            nu = 2.5
            lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw
            alpha_t, new_trk = jnp.array(1.0), trk
        elif filter_mode == "tempered_a0.25":
            alpha_t, new_trk = jnp.array(0.25), trk
            lw = alpha_t * (quad_ll + log_det) + prior_lw
        elif filter_mode == "beta_div_0.2":
            beta = 0.2
            p_beta = jnp.exp(beta * nom_ll)
            int_term = ((2.0 * jnp.pi) ** (-0.5 * beta * obs_dim)) * ((1.0 + beta) ** (-0.5 * obs_dim)) * jnp.prod(sig_p ** (-beta), axis=-1)
            lw = (p_beta / beta) - (int_term / (1.0 + beta)) + prior_lw
            alpha_t, new_trk = jnp.array(1.0), trk
        elif filter_mode == "asg_nis":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 16.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 16.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        else:
            raise ValueError(filter_mode)
        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return lw, w, alpha_t, new_trk

    def sample_true_obs(key, state):
        k1, k2, k3 = random.split(key, 3)
        mu, sig = _mobs(state), _sobs(state)
        if corruption_mode == "clean":
            return mu + sig * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "outlier_20pct":
            is_out = random.uniform(k1) < 0.20
            return mu + jnp.where(is_out, 3.0 * random.normal(k3, shape=(obs_dim,)), sig * random.normal(k2, shape=(obs_dim,)))
        elif corruption_mode == "scale_mismatch_3x":
            return mu + (3.0 * sig) * random.normal(k1, shape=(obs_dim,))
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
            observations = jax.vmap(sample_true_obs)(random.split(ok_key, num_trajectories), states)
            beliefs, trks, alphas = jax.vmap(update_belief_fn)(
                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions
            )
            b_mean = weighted_mean(beliefs.particles, beliefs.weights)
            b_var = jnp.sum(beliefs.weights[:, :, None] * ((beliefs.particles - b_mean[:, None, :]) ** 2), axis=1)
            b_std = jnp.sqrt(jnp.mean(b_var[:, :2], axis=-1) + 1e-12)
            b_err = jnp.linalg.norm(b_mean - states, axis=-1)
            return (states, actions, beliefs, trks, time_idx + 1), (rewards, b_err, b_std, states[:, 0], states[:, 1], alphas)

        k, sk = random.split(key)
        init_states = env_obj.init_dist.sample(seed=sk, sample_shape=num_trajectories)
        k, ok = custom_split(k, num_trajectories + 1)
        init_obs = jax.vmap(sample_true_obs)(ok, init_states)
        init_acts = jnp.zeros((num_trajectories, policy.dim))
        k, bk = custom_split(k, num_trajectories + 1)
        init_beliefs, init_trks = jax.vmap(init_belief_fn)(bk, init_obs)
        _, (rewards, b_errs, b_stds, xs, ys, alphas) = jax.lax.scan(
            body, (init_states, init_acts, init_beliefs, init_trks, 1),
            random.split(k, env_obj.num_time_steps),
        )
        return rewards, b_errs, b_stds, xs, ys, alphas

    rewards, b_errs, b_stds, xs, ys, alphas = run_eval(rng_key)
    ep_ret = np.asarray(jnp.sum(rewards, axis=0))
    b_err_np = np.asarray(b_errs)  # (T, N)
    b_std_np = np.asarray(b_stds)  # (T, N)
    xs_np, ys_np = np.asarray(xs), np.asarray(ys)
    alphas_np = np.asarray(alphas)

    in_strip = np.abs(xs_np - 5.0) < 0.8  # (T, N)
    visited = np.any(in_strip, axis=0)
    time_to_strip = np.where(visited, np.argmax(in_strip, axis=0) + 1, 31)
    frr_strip = float(np.mean(alphas_np[in_strip] < 0.8)) if np.any(in_strip) else 0.0
    final_dist = np.sqrt(xs_np[-1] ** 2 + ys_np[-1] ** 2)

    return {
        "mean_return": float(np.mean(ep_ret)),
        "success_rate_1.0": float(np.mean(final_dist < 1.0)),
        "mean_final_dist": float(np.mean(final_dist)),
        "mean_belief_rmse": float(np.mean(b_err_np)),
        "rmse_reduction": float(np.mean(b_err_np[0] - b_err_np[-1])),
        "std_reduction": float(np.mean(b_std_np[0] - b_std_np[-1])),
        "light_strip_visit_rate": float(np.mean(visited)),
        "mean_time_to_strip": float(np.mean(time_to_strip[visited])) if np.any(visited) else 31.0,
        "false_rejection_strip": frr_strip,
        "mean_alpha": float(np.mean(alphas_np)),
    }

def train_p3o_with_filter(seed: int, train_filter: str):
    key = random.key(seed)
    encoder = AttentionEncoder(feature_fn=env_obj.feature_fn, hidden_size=128, attention_size=128, output_dim=128, num_heads=8)
    decoder = NeuralGaussDecoder(decoder_sizes=(256, 256), output_dim=env_obj.action_dim, init_log_std=constant(jnp.log(1.0)))
    policy = create_attention_policy(encoder=encoder, decoder=decoder, bijector=Block(Tanh(), ndims=1))
    key, sk = random.split(key)
    params = policy.init(sk, env_obj.state_dim, env_obj.action_dim, nh, nb)
    learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(3e-4))

    def custom_lp(z, s):
        mu, sig = _mobs(s), _sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        quad_ll = -0.5 * obs_dim * r_i
        log_det = -jnp.sum(jnp.log(sig))
        if train_filter == "standard_bayes":
            return quad_ll + log_det
        elif train_filter == "student_t_nu2.5":
            return -0.5 * (2.5 + obs_dim) * jnp.log1p((obs_dim * r_i) / 2.5) + log_det
        elif train_filter == "tempered_a0.25":
            return 0.25 * (quad_ll + log_det)
        raise ValueError(train_filter)

    if train_filter == "asg_nis_inst":
        def asg_reweight(model, state, observation):
            mu_p = jax.vmap(_mobs)(state.particles)
            sig_p = jax.vmap(_sobs)(state.particles)
            prior_w = state.weights
            mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)
            obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
            epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
            z2 = jnp.mean(((observation - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))
            alpha_t = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            r_i = jnp.mean(((observation[None, :] - mu_p) / sig_p) ** 2, axis=-1)
            lw = alpha_t * (-0.5 * obs_dim * r_i) - jnp.sum(jnp.log(sig_p), axis=-1) + state.log_weights
            w = jnp.exp(lw - jax.nn.logsumexp(lw))
            return state._replace(log_weights=lw, weights=w)
        smc_mod.reweight_belief = asg_reweight
        obs_m = env_obj.obs_model
    else:
        smc_mod.reweight_belief = orig_reweight_belief
        obs_m = ObservationModel(sample=env_obj.obs_model.sample, log_prob=custom_lp)

    num_steps = 0
    while num_steps <= 500_000:
        key, sk = random.split(key)
        hs, bs, bi, _ = smc(
            sk, env_obj.num_time_steps, nh, nb, env_obj.belief_prior, policy, learner.params,
            env_obj.trans_model, obs_m, env_obj.reward_fn,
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
    smc_mod.reweight_belief = orig_reweight_belief
    return policy, learner.params

# Protocol A: Frozen clean-trained policy across filters
for seed in [0, 1, 2]:
    print(f"=== G9 Protocol A | seed={seed} ===", flush=True)
    pol, params = train_p3o_with_filter(seed, "standard_bayes")
    for cm in ["clean", "outlier_20pct", "scale_mismatch_3x"]:
        for fm in ["standard_bayes", "student_t_nu2.5", "tempered_a0.25", "beta_div_0.2", "asg_nis"]:
            m = eval_active_perception(random.key(7000 + seed), pol, params, cm, fm)
            results["protocol_a"].append({"seed": seed, "corruption": cm, "filter": fm, **m})
            print(f"  [ProtA] s={seed} {cm:17s} | {fm:15s} -> ret={m['mean_return']:.2f}, strip={m['light_strip_visit_rate']:.3f}, t_strip={m['mean_time_to_strip']:.2f}, frr={m['false_rejection_strip']:.3f}", flush=True)
    save_results()

# Protocol B: Retrained policy with each filter
for tf in ["standard_bayes", "student_t_nu2.5", "tempered_a0.25", "asg_nis_inst"]:
    for seed in [0, 1, 2]:
        print(f"=== G9 Protocol B | train_filter={tf} | seed={seed} ===", flush=True)
        pol, params = train_p3o_with_filter(seed, tf)
        eval_fm = "asg_nis" if tf == "asg_nis_inst" else tf
        for cm in ["clean", "outlier_20pct", "scale_mismatch_3x"]:
            m = eval_active_perception(random.key(7000 + seed), pol, params, cm, eval_fm)
            results["protocol_b"].append({"seed": seed, "train_filter": tf, "corruption": cm, **m})
            print(f"  [ProtB] tf={tf:15s} s={seed} {cm:17s} -> ret={m['mean_return']:.2f}, strip={m['light_strip_visit_rate']:.3f}, succ={m['success_rate_1.0']:.3f}", flush=True)
        save_results()

print("P3O G9 ACTIVE PERCEPTION DONE.", flush=True)
