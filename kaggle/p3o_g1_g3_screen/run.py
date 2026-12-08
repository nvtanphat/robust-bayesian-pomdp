"""Kaggle T4 G1-G3 Screening: P3O (Attention & Recurrent) + Misspecification Stress Test."""
import json
import os
import subprocess
import sys
import time
from functools import partial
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

from ppomdp.smc import smc, backward_tracing, mcmc_backward_sampling
from ppomdp.bijector import Tanh
from ppomdp.core import ObservationModel, RecurrentPolicy
from ppomdp.policy.arch import AttentionEncoder, GRUEncoder, NeuralGaussDecoder
from ppomdp.policy.attention import create_attention_policy, train_attention_policy
from ppomdp.policy.gauss import create_recurrent_neural_gauss_policy, train_recurrent_neural_gauss_policy_pathwise
from ppomdp.utils import batch_data, prepare_trajectories, policy_evaluation, custom_split
from ppomdp.smc.utils import (
    systematic_resampling,
    multinomial_resampling,
    resample_belief,
    propagate_belief,
    effective_sample_size,
    weighted_mean,
)
from ppomdp.envs.pomdps import LightDark2DEnv, TriangulationEnv, CartPoleEnv

OUT_PATH = Path("/kaggle/working/p3o_g1_g3_results.json")
results = {
    "device": str(jax.devices()),
    "pytest": {},
    "training_runs": [],
    "g3_misspec_evals": [],
}

def save_results():
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

# 1. G1: Unit tests
print("=== G1: Running pytest ===", flush=True)
pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], cwd=str(repo), capture_output=True, text=True)
results["pytest"] = {"returncode": pt.returncode, "stdout": pt.stdout, "stderr": pt.stderr}
print(pt.stdout, pt.stderr, flush=True)
save_results()

# 2. G3 Misspecification evaluator (CPU/GPU safe, no cuSolver!)
def eval_policy_misspec(
    rng_key,
    env_obj,
    env_name: str,
    policy,
    policy_params,
    num_trajectories: int,
    num_belief_particles: int,
    corruption_mode: str,
    filter_alpha: float = 1.0,
    student_t_nu: float = 0.0,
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

    def filter_log_prob(z, s):
        if student_t_nu > 0.0:
            mu = _mobs(s)
            sig = _sobs(s)
            d2 = jnp.sum(((z - mu) / sig) ** 2)
            return -0.5 * (student_t_nu + obs_dim) * jnp.log1p(d2 / student_t_nu) - jnp.sum(jnp.log(sig))
        return filter_alpha * env_obj.obs_model.log_prob(z, s)

    def sample_true_obs(key, state):
        k1, k2, k3 = random.split(key, 3)
        mu = _mobs(state)
        sig = _sobs(state)
        if corruption_mode == "clean":
            return mu + sig * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "outlier_10pct":
            is_out = random.uniform(k1) < 0.10
            eps_clean = sig * random.normal(k2, shape=(obs_dim,))
            eps_out = gross_sigma * random.normal(k3, shape=(obs_dim,))
            return mu + jnp.where(is_out, eps_out, eps_clean)
        elif corruption_mode == "outlier_20pct":
            is_out = random.uniform(k1) < 0.20
            eps_clean = sig * random.normal(k2, shape=(obs_dim,))
            eps_out = gross_sigma * random.normal(k3, shape=(obs_dim,))
            return mu + jnp.where(is_out, eps_out, eps_clean)
        elif corruption_mode == "student_t_df2.5":
            df = 2.5
            z_norm = random.normal(k1, shape=(obs_dim,))
            chi2 = 2.0 * random.gamma(k2, df / 2.0, shape=(obs_dim,))
            t_noise = z_norm / jnp.sqrt(chi2 / df)
            return mu + sig * t_noise
        elif corruption_mode == "scale_mismatch_3x":
            return mu + (3.0 * sig) * random.normal(k1, shape=(obs_dim,))
        raise ValueError(corruption_mode)

    def init_belief_robust(key, obs):
        particles = env_obj.belief_prior.sample(seed=key, sample_shape=(num_belief_particles,))
        log_weights = jax.vmap(filter_log_prob, (None, 0))(obs, particles)
        weights = jnp.exp(log_weights - jax.nn.logsumexp(log_weights))
        from ppomdp.core import BeliefState
        return BeliefState(
            particles=particles,
            log_weights=log_weights,
            weights=weights,
            resampling_indices=jnp.zeros(num_belief_particles, dtype=jnp.int32),
        )

    def update_belief_robust(key, belief_state, obs, act):
        k1, k2 = random.split(key, 2)
        res = resample_belief(k1, belief_state, systematic_resampling)
        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)
        res = res._replace(particles=parts)
        lw = jax.vmap(filter_log_prob, (None, 0))(obs, res.particles) + res.log_weights
        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return res._replace(log_weights=lw, weights=w)

    @jax.jit
    def run_eval(key):
        def body(val, k):
            states, actions, carry, observations, beliefs, time_idx = val
            k, ak = random.split(k)
            if isinstance(policy, RecurrentPolicy):
                carry, _, means = policy.sample(
                    rng_key=ak, carry=carry, actions=actions, observations=observations, params=policy_params
                )
            else:
                k, bk = custom_split(k, num_trajectories + 1)
                res_b = jax.vmap(resample_belief, in_axes=(0, 0, None))(bk, beliefs, systematic_resampling)
                carry = None
                _, means = policy.sample(
                    rng_key=ak, particles=res_b.particles, weights=res_b.weights, params=policy_params
                )
            actions = means
            k, sk = custom_split(k, num_trajectories + 1)
            states = jax.vmap(env_obj.trans_model.sample)(sk, states, actions)
            rewards = jax.vmap(env_obj.reward_fn, (0, 0, None))(states, actions, time_idx)
            k, ok_key, bk_key = random.split(k, 3)
            ok = random.split(ok_key, num_trajectories)
            observations = jax.vmap(sample_true_obs)(ok, states)
            bk2 = random.split(bk_key, num_trajectories)
            beliefs = jax.vmap(update_belief_robust)(bk2, beliefs, observations, actions)
            ess = effective_sample_size(beliefs.log_weights) / float(num_belief_particles)
            b_mean = weighted_mean(beliefs.particles, beliefs.weights)
            b_err = jnp.linalg.norm(b_mean - states, axis=-1)
            return (states, actions, carry, observations, beliefs, time_idx + 1), (rewards, b_err, ess, states)

        k, sk = random.split(key)
        init_states = env_obj.init_dist.sample(seed=sk, sample_shape=num_trajectories)
        k, ok = custom_split(k, num_trajectories + 1)
        init_obs = jax.vmap(sample_true_obs)(ok, init_states)
        init_acts = jnp.zeros((num_trajectories, policy.dim))
        init_carry = policy.reset(num_trajectories)
        k, bk = custom_split(k, num_trajectories + 1)
        init_beliefs = jax.vmap(init_belief_robust)(bk, init_obs)
        _, (rewards, b_errs, ess_ratios, all_states) = jax.lax.scan(
            body, (init_states, init_acts, init_carry, init_obs, init_beliefs, 1),
            random.split(k, env_obj.num_time_steps),
        )
        return rewards, b_errs, ess_ratios, all_states

    rewards, b_errs, ess_ratios, all_states = run_eval(rng_key)
    ep_ret = np.asarray(jnp.sum(rewards, axis=0))
    final_states = np.asarray(all_states[-1])
    pos_idx = [0, 1] if env_name == "light-dark-2d" else [0, 2]
    final_dist = np.linalg.norm(final_states[:, pos_idx], axis=-1)
    b_err_np = np.asarray(b_errs)
    ess_np = np.asarray(ess_ratios)
    return {
        "mean_return": float(np.mean(ep_ret)),
        "se_return": float(np.std(ep_ret) / np.sqrt(len(ep_ret))),
        "mean_final_dist": float(np.mean(final_dist)),
        "mean_belief_rmse": float(np.mean(b_err_np)),
        "final_belief_rmse": float(np.mean(b_err_np[-1])),
        "mean_ess_ratio": float(np.mean(ess_np)),
        "collapse_gt2_rate": float(np.mean(b_err_np[-1] > 2.0) if env_name == "light-dark-2d" else np.mean(b_err_np[-1] > 20.0)),
    }


ENV_CONFIGS = {
    "light-dark-2d": {
        "env": LightDark2DEnv,
        "num_history_particles": 256,
        "num_belief_particles": 32,
        "slew_rate_penalty": 0.001,
        "tempering": 0.25,
        "learning_rate": 3e-4,
        "batch_size": 256,
        "total_time_steps": 500_000,
    },
    "triangulation": {
        "env": TriangulationEnv,
        "num_history_particles": 128,
        "num_belief_particles": 32,
        "slew_rate_penalty": 0.05,
        "tempering": 0.1,
        "learning_rate": 1e-3,
        "batch_size": 256,
        "total_time_steps": 500_000,
    },
    "cartpole": {
        "env": CartPoleEnv,
        "num_history_particles": 128,
        "num_belief_particles": 32,
        "slew_rate_penalty": 0.05,
        "tempering": 0.5,
        "learning_rate": 3e-4,
        "batch_size": 256,
        "total_time_steps": 400_000,
    },
}

def train_p3o(env_name: str, policy_type: str, seed: int):
    cfg = ENV_CONFIGS[env_name]
    env_obj = cfg["env"]
    nh = cfg["num_history_particles"]
    nb = cfg["num_belief_particles"]
    key = random.key(seed)

    if policy_type == "attention":
        encoder = AttentionEncoder(
            feature_fn=env_obj.feature_fn,
            hidden_size=128,
            attention_size=128,
            output_dim=128,
            num_heads=4 if env_name == "cartpole" else 8,
        )
        decoder = NeuralGaussDecoder(
            decoder_sizes=(256, 256),
            output_dim=env_obj.action_dim,
            init_log_std=constant(jnp.log(1.0)),
        )
        policy = create_attention_policy(encoder=encoder, decoder=decoder, bijector=Block(Tanh(), ndims=1))
        key, sk = random.split(key)
        params = policy.init(sk, env_obj.state_dim, env_obj.action_dim, nh, nb)
    elif policy_type == "recurrent":
        encoder = GRUEncoder(
            feature_fn=lambda x: x,
            dense_sizes=(256, 256),
            recurr_sizes=(128, 128),
            use_layer_norm=True,
        )
        decoder = NeuralGaussDecoder(
            decoder_sizes=(256, 256),
            output_dim=env_obj.action_dim,
            init_log_std=constant(jnp.log(1.0)),
        )
        policy = create_recurrent_neural_gauss_policy(encoder=encoder, decoder=decoder, bijector=Block(Tanh(), ndims=1))
        key, sk = random.split(key)
        params = policy.init(sk, env_obj.obs_dim, env_obj.action_dim, nh)
    else:
        raise ValueError(policy_type)

    learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(cfg["learning_rate"]))
    t0 = time.monotonic()
    num_steps = 0
    curve = []

    key, sk = random.split(key)
    rewards, *_ = policy_evaluation(
        sk, env_obj.num_time_steps, 1024, nb, env_obj.init_dist, env_obj.belief_prior,
        policy, learner.params, env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn, stochastic=False,
    )
    init_ret = float(jnp.mean(jnp.sum(rewards, axis=0)))
    curve.append({"step": 0, "avg_return": init_ret})
    print(f"[{env_name}][{policy_type}][seed={seed}] Step 0 | return={init_ret:.3f}", flush=True)

    epoch = 0
    while num_steps <= cfg["total_time_steps"]:
        epoch += 1
        key, sk = random.split(key)
        if policy_type == "attention":
            hs, bs, bi, lm = smc(
                sk, env_obj.num_time_steps, nh, nb, env_obj.belief_prior, policy, learner.params,
                env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn,
                cfg["slew_rate_penalty"], cfg["tempering"], systematic_resampling, systematic_resampling,
            )
            num_steps += nh * (env_obj.num_time_steps + 1)
            key, sk = random.split(key)
            th, tb, _ = backward_tracing(sk, hs, bs, bi)
            key, sk = random.split(key)
            acts, parts, ws = prepare_trajectories(sk, th.actions, tb)
            key, sk = random.split(key)
            for bidx in batch_data(sk, acts.shape[0], cfg["batch_size"]):
                learner, _ = train_attention_policy(
                    learner=learner, policy=policy,
                    actions=acts[bidx], particles=parts[bidx], weights=ws[bidx],
                )
        else:
            hs, bs, bi, lm = smc(
                sk, env_obj.num_time_steps, nh, nb, env_obj.belief_prior, policy, learner.params,
                env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn,
                cfg["slew_rate_penalty"], cfg["tempering"], systematic_resampling, multinomial_resampling,
            )
            num_steps += nh * (env_obj.num_time_steps + 1)
            key, sk = random.split(key)
            th, _ = mcmc_backward_sampling(
                sk, 2 * nh, policy, learner.params, env_obj.trans_model, env_obj.reward_fn,
                cfg["slew_rate_penalty"], cfg["tempering"], hs, bs,
            )
            key, sk = random.split(key)
            for bidx in batch_data(sk, 2 * nh, cfg["batch_size"]):
                learner, _ = train_recurrent_neural_gauss_policy_pathwise(
                    learner=learner, policy=policy,
                    actions=th.actions[:, bidx], observations=th.observations[:, bidx],
                )

        if epoch % 10 == 0 or num_steps > cfg["total_time_steps"]:
            key, sk = random.split(key)
            rewards, *_ = policy_evaluation(
                sk, env_obj.num_time_steps, 1024, nb, env_obj.init_dist, env_obj.belief_prior,
                policy, learner.params, env_obj.trans_model, env_obj.obs_model, env_obj.reward_fn, stochastic=False,
            )
            avg_ret = float(jnp.mean(jnp.sum(rewards, axis=0)))
            curve.append({"step": int(num_steps), "avg_return": avg_ret, "log_marginal": float(lm)})
            print(f"[{env_name}][{policy_type}][seed={seed}] Epoch {epoch:3d} Step {num_steps:6d} | return={avg_ret:.3f}", flush=True)

    wall = round(time.monotonic() - t0, 2)
    run_rec = {
        "env": env_name, "policy_type": policy_type, "seed": seed,
        "total_steps": int(num_steps), "wall_sec": wall,
        "final_return": curve[-1]["avg_return"], "curve": curve,
    }
    results["training_runs"].append(run_rec)
    save_results()
    return policy, learner.params

# Run G2 + G3
for env_name in ("light-dark-2d", "triangulation"):
    for ptype in ("attention", "recurrent"):
        for seed in (0, 1):
            try:
                pol, params = train_p3o(env_name, ptype, seed)
                # G3 Stress Test on trained policy
                env_obj = ENV_CONFIGS[env_name]["env"]
                nb = ENV_CONFIGS[env_name]["num_belief_particles"]
                for corr in ("clean", "outlier_10pct", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x"):
                    for (alpha, st_nu, label) in (
                        (1.0, 0.0, "standard_bayes"),
                        (0.25, 0.0, "tempered_a0.25"),
                        (1.0, 2.5, "student_t_nu2.5"),
                    ):
                        if corr == "clean" and label != "standard_bayes":
                            continue
                        m = eval_policy_misspec(
                            random.key(1000 + seed), env_obj, env_name, pol, params,
                            1024, nb, corr, filter_alpha=alpha, student_t_nu=st_nu,
                        )
                        rec = {
                            "env": env_name, "policy_type": ptype, "seed": seed,
                            "corruption": corr, "filter": label, **m
                        }
                        results["g3_misspec_evals"].append(rec)
                        print(f"  [G3] {env_name} {ptype} s{seed} {corr:16s} {label:15s} -> ret={m['mean_return']:8.2f} b_rmse={m['final_belief_rmse']:6.3f} col={m['collapse_gt2_rate']:.3f}", flush=True)
                save_results()
            except Exception as e:
                print(f"ERROR in {env_name} {ptype} seed={seed}: {e}", flush=True)
                results.setdefault("errors", []).append(f"{env_name}/{ptype}/s{seed}: {e}")
                save_results()

# Also train CartPole attention seed 0, 1 as control
for seed in (0, 1):
    try:
        train_p3o("cartpole", "attention", seed)
    except Exception as e:
        results.setdefault("errors", []).append(f"cartpole/attention/s{seed}: {e}")
        save_results()

print("ALL DONE. Total wall_sec:", round(time.monotonic() - t_start, 2), flush=True)
