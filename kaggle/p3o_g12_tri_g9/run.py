"""Kaggle T4 G11 Triangulation (11 Filters x 10 Seeds + seed=4 trace + M-sensitivity) & G9 Re-Run (M2_asg_nis_dz)."""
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
    subprocess.run(["git", "clone", "https://github.com/Sahel13/particle-pomdp.git", str(repo)], check=True)
subprocess.run(["git", "-C", str(repo), "checkout", "f700fc759eb805f7dacefe5363a804ef1d2d4df3"], check=True)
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
from ppomdp.smc._smc import smc_init
from ppomdp.smc.utils import resample_history, sample_marginal_obs, log_potential
from ppomdp.core import BeliefInfo, HistoryParticles, HistoryState
from ppomdp.bijector import Tanh
from ppomdp.core import BeliefState, ObservationModel
from ppomdp.policy.arch import AttentionEncoder, NeuralGaussDecoder
from ppomdp.policy.attention import create_attention_policy, train_attention_policy
from ppomdp.utils import batch_data, prepare_trajectories, policy_evaluation, custom_split
from ppomdp.smc.utils import (
    systematic_resampling,
    resample_belief,
    propagate_belief,
    effective_sample_size,
    weighted_mean,
    reweight_belief as orig_reweight_belief,
)
from ppomdp.envs.pomdps import TriangulationEnv, LightDark2DEnv
from ppomdp.envs.pomdps.triangulation import mean_obs as _tri_mobs, stddev_obs as _tri_sobs
from ppomdp.envs.pomdps.lightdark2d import mean_obs as _ld_mobs, stddev_obs as _ld_sobs

OUT_PATH = Path("/kaggle/working/p3o_g12_tri_g9_results.json")
results = {
    "repo_commit": "f700fc759eb805f7dacefe5363a804ef1d2d4df3",
    "jax_version": jax.__version__,
    "device": str(jax.devices()),
    "tri_training_runs": [],
    "tri_seed_curves": {},
    "tri_g12_evals": [],
    "tri_particle_sensitivity": [],
    "g9_protocol_a": [],
    "g9_protocol_b": [],
}

def save_results():
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

_EVAL_CACHE = {}

def get_eval_fn(env_obj, env_name: str, policy, num_trajectories: int, num_belief_particles: int, corruption_mode: str, filter_mode: str):
    cache_key = (env_name, num_trajectories, num_belief_particles, corruption_mode, filter_mode)
    if cache_key in _EVAL_CACHE:
        return _EVAL_CACHE[cache_key]

    obs_dim = env_obj.obs_dim
    _mobs, _sobs = (_ld_mobs, _ld_sobs) if env_name == "light-dark-2d" else (_tri_mobs, _tri_sobs)
    gross_sigma = 3.0 if env_name == "light-dark-2d" else float(60.0 * np.pi / 180.0)
    bias_shift = 2.5 if env_name == "light-dark-2d" else float(30.0 * np.pi / 180.0)

    def particle_terms(z, s):
        mu, sig = _mobs(s), _sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        return -0.5 * obs_dim * r_i, -jnp.sum(jnp.log(sig)), -0.5 * obs_dim * jnp.log(2.0 * jnp.pi), r_i, mu, sig

    def ess_bisect(nom_ll, prior_lw):
        target = 0.50 * float(num_belief_particles)
        def ess_at(a):
            return effective_sample_size(a * nom_ll + prior_lw)
        lo, hi = jnp.array(0.05), jnp.array(1.0)
        def step(_, bounds):
            l, h = bounds
            m = 0.5 * (l + h)
            cond = ess_at(m) >= target
            return (jnp.where(cond, m, l), jnp.where(cond, h, m))
        lo, _ = jax.lax.fori_loop(0, 8, step, (lo, hi))
        return jnp.where(ess_at(1.0) >= target, 1.0, lo)

    def compute_log_weights(z, particles, prior_lw, trk, time_idx=0):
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
            alpha_t, new_trk = jnp.array(1.0), trk
            lw = quad_ll + log_det + prior_lw
        elif filter_mode == "B1_fixed_tempered":
            alpha_t, new_trk = jnp.array(0.25), trk
            lw = alpha_t * (quad_ll + log_det) + prior_lw
        elif filter_mode == "B2_student_t":
            nu = 2.5
            alpha_t, new_trk = jnp.array(1.0), trk
            sq_z = ((z[None, :] - mu_p) / sig_p) ** 2
            lw = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(sq_z / nu), axis=-1) + log_det + prior_lw
        elif filter_mode == "B3_beta_div":
            beta = 0.2
            p_beta = jnp.exp(beta * nom_ll)
            int_term = ((2.0 * jnp.pi) ** (-0.5 * beta * obs_dim)) * ((1.0 + beta) ** (-0.5 * obs_dim)) * jnp.prod(sig_p ** (-beta), axis=-1)
            alpha_t, new_trk = jnp.array(1.0), trk
            lw = (p_beta / beta) - (int_term / (1.0 + beta)) + prior_lw
        elif filter_mode == "B4_iae_scale":
            new_trk = 0.85 * trk + 0.15 * jnp.clip(r_mean, 1.0, 25.0)
            alpha_t = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "B5_ess_tempering":
            alpha_t = ess_bisect(quad_ll + log_det, prior_lw)
            new_trk = trk
            lw = alpha_t * (quad_ll + log_det) + prior_lw
        elif filter_mode == "B7_wolf_imq":
            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)
            new_trk = trk
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "B7_wolf_pred":
            alpha_t = jnp.clip(1.0 / (1.0 + z2 / 4.0), 0.05, 1.0)
            new_trk = trk
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "B8_nis_iae_simple":
            new_trk = 0.85 * trk + 0.15 * jnp.clip(z2, 1.0, 25.0)
            alpha_t = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_no_deadzone":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Abl_deadzone_only":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_t = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "M2_asg_nis_dz":
            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
            new_trk = jnp.where(z2 > trk, s_up, s_dn)
            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
            alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
            alpha_t = jnp.minimum(alpha_fast, alpha_slow)
            lw = alpha_t * quad_ll + log_det + prior_lw
        elif filter_mode == "Oracle":
            new_trk = trk
            if corruption_mode == "scale_mismatch_3x":
                alpha_t = jnp.array(1.0 / 9.0)
                lw = alpha_t * quad_ll + log_det + prior_lw
            elif corruption_mode == "unseen_scale_mismatch_4x":
                alpha_t = jnp.array(1.0 / 16.0)
                lw = alpha_t * quad_ll + log_det + prior_lw
            elif corruption_mode in ("student_t_df2.5", "unseen_student_t_df3"):
                nu = 2.5 if corruption_mode == "student_t_df2.5" else 3.0
                alpha_t = jnp.array(1.0)
                sq_z = ((z[None, :] - mu_p) / sig_p) ** 2
                lw = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(sq_z / nu), axis=-1) + log_det + prior_lw
            elif corruption_mode == "outlier_20pct":
                alpha_t = jnp.array(1.0)
                lp_in = jnp.log(0.80) + quad_ll + log_det
                lp_out = jnp.log(0.20) - 0.5 * jnp.sum(((z[None, :] - mu_p) / gross_sigma) ** 2, axis=-1) - obs_dim * jnp.log(gross_sigma)
                lw = jnp.logaddexp(lp_in, lp_out) + prior_lw
            elif corruption_mode == "unseen_skewed_burst_t5_12":
                in_b = (time_idx >= 5) & (time_idx <= 12)
                mult = jnp.where(in_b, 4.0, 1.0)
                bias = jnp.where(in_b, 2.5, 0.0)
                alpha_t = 1.0 / (mult ** 2)
                q_b = -0.5 * jnp.sum(((z[None, :] - (mu_p + bias)) / (mult * sig_p)) ** 2, axis=-1)
                lw = q_b + log_det + prior_lw
            elif corruption_mode == "unseen_gradual_drift_1_to_4x":
                mult = 1.0 + 3.0 * (jnp.asarray(time_idx, dtype=jnp.float64) / 30.0)
                alpha_t = 1.0 / (mult ** 2)
                lw = alpha_t * quad_ll + log_det + prior_lw
            else:
                alpha_t = jnp.array(1.0)
                lw = quad_ll + log_det + prior_lw
        else:
            raise ValueError(filter_mode)
        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return lw, w, alpha_t, new_trk

    def sample_true_obs(key, state, time_idx):
        k1, k2, k3 = random.split(key, 3)
        mu, sig = _mobs(state), _sobs(state)
        if corruption_mode == "clean":
            return mu + sig * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "outlier_20pct":
            is_out = random.uniform(k1) < 0.20
            return mu + jnp.where(is_out, gross_sigma * random.normal(k3, shape=(obs_dim,)), sig * random.normal(k2, shape=(obs_dim,)))
        elif corruption_mode == "student_t_df2.5":
            df = 2.5
            return mu + sig * (random.normal(k1, shape=(obs_dim,)) / jnp.sqrt(2.0 * random.gamma(k2, df / 2.0, shape=(obs_dim,)) / df))
        elif corruption_mode == "scale_mismatch_3x":
            return mu + (3.0 * sig) * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "unseen_skewed_burst_t5_12":
            in_b = (time_idx >= 5) & (time_idx <= 12)
            mult = jnp.where(in_b, 4.0, 1.0)
            bias = jnp.where(in_b, bias_shift, 0.0)
            return mu + bias + (mult * sig) * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "unseen_student_t_df3":
            df = 3.0
            return mu + sig * (random.normal(k1, shape=(obs_dim,)) / jnp.sqrt(2.0 * random.gamma(k2, df / 2.0, shape=(obs_dim,)) / df))
        elif corruption_mode == "unseen_scale_mismatch_4x":
            return mu + (4.0 * sig) * random.normal(k1, shape=(obs_dim,))
        elif corruption_mode == "unseen_gradual_drift_1_to_4x":
            mult = 1.0 + 3.0 * (jnp.asarray(time_idx, dtype=jnp.float64) / 30.0)
            return mu + (mult * sig) * random.normal(k1, shape=(obs_dim,))
        raise ValueError(corruption_mode)

    def init_belief_fn(key, obs):
        particles = env_obj.belief_prior.sample(seed=key, sample_shape=(num_belief_particles,))
        prior_lw = jnp.full((num_belief_particles,), -jnp.log(float(num_belief_particles)))
        lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0), 0)
        return BeliefState(particles=particles, log_weights=lw, weights=w, resampling_indices=jnp.zeros(num_belief_particles, dtype=jnp.int32)), trk

    def update_belief_fn(key, b_state, trk, obs, act, time_idx):
        k1, k2 = random.split(key, 2)
        res = resample_belief(k1, b_state, systematic_resampling)
        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)
        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk, time_idx)
        return res._replace(particles=parts, log_weights=lw, weights=w), new_trk, alpha_t

    @jax.jit
    def run_eval(key, policy_params):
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
            beliefs, trks, alphas = jax.vmap(update_belief_fn, (0, 0, 0, 0, 0, None))(
                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions, time_idx
            )
            b_mean = weighted_mean(beliefs.particles, beliefs.weights)
            b_var = jnp.sum(beliefs.weights[:, :, None] * ((beliefs.particles - b_mean[:, None, :]) ** 2), axis=1)
            b_std = jnp.sqrt(jnp.mean(b_var[:, :2], axis=-1) + 1e-12)
            b_err = jnp.linalg.norm(b_mean - states, axis=-1)
            return (states, actions, beliefs, trks, time_idx + 1), (rewards, b_err, b_std, states, alphas)

        k, sk = random.split(key)
        init_states = env_obj.init_dist.sample(seed=sk, sample_shape=num_trajectories)
        k, ok = custom_split(k, num_trajectories + 1)
        init_obs = jax.vmap(sample_true_obs, (0, 0, None))(ok, init_states, 0)
        init_acts = jnp.zeros((num_trajectories, policy.dim))
        k, bk = custom_split(k, num_trajectories + 1)
        init_beliefs, init_trks = jax.vmap(init_belief_fn)(bk, init_obs)
        _, (rewards, b_errs, b_stds, all_states, alphas) = jax.lax.scan(
            body, (init_states, init_acts, init_beliefs, init_trks, 1),
            random.split(k, env_obj.num_time_steps),
        )
        return rewards, b_errs, b_stds, all_states, alphas

    _EVAL_CACHE[cache_key] = run_eval
    return run_eval

def eval_once(env_obj, env_name, policy, policy_params, seed: int, cm: str, fm: str, n_trajs: int = 1024, n_parts: int = 32):
    fn = get_eval_fn(env_obj, env_name, policy, n_trajs, n_parts, cm, fm)
    t0 = time.perf_counter()
    rewards, b_errs, b_stds, all_states, alphas = fn(random.key(9000 + seed), policy_params)
    rewards.block_until_ready()
    wall = round(time.perf_counter() - t0, 4)
    ep_ret = np.asarray(jnp.sum(rewards, axis=0))
    b_err_np = np.asarray(b_errs)
    b_std_np = np.asarray(b_stds)
    all_s_np = np.asarray(all_states)
    alphas_np = np.asarray(alphas)
    pos_idx = [0, 1] if env_name == "light-dark-2d" else [0, 2]
    final_dist = np.linalg.norm(all_s_np[-1][:, pos_idx], axis=-1)
    out = {
        "mean_return": float(np.mean(ep_ret)),
        "success_rate": float(np.mean(final_dist < (1.0 if env_name == "light-dark-2d" else 10.0))),
        "mean_belief_rmse": float(np.mean(b_err_np)),
        "collapse_rate": float(np.mean(b_err_np[-1] > 2.0)),
        "mean_alpha": float(np.mean(alphas_np)),
        "eval_sec": wall,
    }
    if env_name == "light-dark-2d":
        in_strip = np.abs(all_s_np[:, :, 0] - 5.0) < 0.8
        visited = np.any(in_strip, axis=0)
        time_to_strip = np.where(visited, np.argmax(in_strip, axis=0) + 1, 31)
        out["rmse_reduction"] = float(np.mean(b_err_np[0] - b_err_np[-1]))
        out["std_reduction"] = float(np.mean(b_std_np[0] - b_std_np[-1]))
        out["light_strip_visit_rate"] = float(np.mean(visited))
        out["mean_time_to_strip"] = float(np.mean(time_to_strip[visited])) if np.any(visited) else 31.0
        out["false_rejection_strip"] = float(np.mean(alphas_np[in_strip] < 0.8)) if np.any(in_strip) else 0.0
    return out

# Part A: Triangulation 10 seeds
tri_env = TriangulationEnv
nh, nb = 128, 32
tri_enc = AttentionEncoder(feature_fn=tri_env.feature_fn, hidden_size=128, attention_size=128, output_dim=128, num_heads=8)
tri_dec = NeuralGaussDecoder(decoder_sizes=(256, 256), output_dim=tri_env.action_dim, init_log_std=constant(jnp.log(1.0)))
tri_pol = create_attention_policy(encoder=tri_enc, decoder=tri_dec, bijector=Block(Tanh(), ndims=1))

CONDITIONS = [
    "clean", "outlier_20pct", "student_t_df2.5", "scale_mismatch_3x",
    "unseen_skewed_burst_t5_12", "unseen_student_t_df3", "unseen_scale_mismatch_4x", "unseen_gradual_drift_1_to_4x",
]
FILTERS = [
    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",
    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B7_wolf_pred", "B8_nis_iae_simple",
    "Abl_no_deadzone", "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle",
]

for seed in range(10):
    t0 = time.monotonic()
    print(f"=== G12 TRI | seed={seed} ===", flush=True)
    key = random.key(seed)
    eval_log_key = random.key(10000 + seed)
    key, sk = random.split(key)
    params = tri_pol.init(sk, tri_env.state_dim, tri_env.action_dim, nh, nb)
    learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(1e-3))
    num_steps, epoch = 0, 0
    curve = []
    while num_steps <= 500_000:
        epoch += 1
        key, sk = random.split(key)
        hs, bs, bi, _ = smc(
            sk, tri_env.num_time_steps, nh, nb, tri_env.belief_prior, tri_pol, learner.params,
            tri_env.trans_model, tri_env.obs_model, tri_env.reward_fn,
            0.05, 0.1, systematic_resampling, systematic_resampling,
        )
        num_steps += nh * (tri_env.num_time_steps + 1)
        key, sk = random.split(key)
        th, tb, _ = backward_tracing(sk, hs, bs, bi)
        key, sk = random.split(key)
        acts, parts, ws = prepare_trajectories(sk, th.actions, tb)
        key, sk = random.split(key)
        for bidx in batch_data(sk, acts.shape[0], 256):
            learner, _ = train_attention_policy(
                learner=learner, policy=tri_pol,
                actions=acts[bidx], particles=parts[bidx], weights=ws[bidx],
            )
        if seed in (0, 4) and (epoch % 15 == 0 or num_steps > 500_000):
            eval_log_key, sk = random.split(eval_log_key)
            rew, *_ = policy_evaluation(
                sk, tri_env.num_time_steps, 256, nb, tri_env.init_dist, tri_env.belief_prior,
                tri_pol, learner.params, tri_env.trans_model, tri_env.obs_model, tri_env.reward_fn, stochastic=False,
            )
            curve.append({"epoch": epoch, "steps": num_steps, "ret": float(jnp.mean(jnp.sum(rew, axis=0)))})
    if seed in (0, 4):
        results["tri_seed_curves"][str(seed)] = curve
    results["tri_training_runs"].append({"seed": seed, "wall_sec": round(time.monotonic() - t0, 2)})

    for cm in CONDITIONS:
        for fm in FILTERS:
            m = eval_once(tri_env, "triangulation", tri_pol, learner.params, seed, cm, fm, 1024, 32)
            results["tri_g12_evals"].append({"seed": seed, "corruption": cm, "filter": fm, **m})
        print(f"  [G12-TRI] s={seed} {cm:28s} | B0={results['tri_g12_evals'][-13]['mean_return']:.2f} B7p={results['tri_g12_evals'][-6]['mean_return']:.2f} M2={results['tri_g12_evals'][-2]['mean_return']:.2f}", flush=True)
    save_results()

    if False:
        for m_parts in (16, 32, 64, 128):
            for cm in ("clean", "scale_mismatch_3x", "unseen_student_t_df3"):
                for fm in ("B0_standard_bayes", "B8_nis_iae_simple", "M2_asg_nis_dz"):
                    ms = eval_once(tri_env, "triangulation", tri_pol, learner.params, seed, cm, fm, 1024, m_parts)
                    results["tri_particle_sensitivity"].append({"seed": seed, "num_particles": m_parts, "corruption": cm, "filter": fm, **ms})
        save_results()

# Part B: G9 Re-Run on LightDark2D with exact M2_asg_nis_dz
ld_env = LightDark2DEnv
ld_enc = AttentionEncoder(feature_fn=ld_env.feature_fn, hidden_size=128, attention_size=128, output_dim=128, num_heads=8)
ld_dec = NeuralGaussDecoder(decoder_sizes=(256, 256), output_dim=ld_env.action_dim, init_log_std=constant(jnp.log(1.0)))
ld_pol = create_attention_policy(encoder=ld_enc, decoder=ld_dec, bijector=Block(Tanh(), ndims=1))

def train_ld_with_filter(seed: int, train_filter: str):
    key = random.key(seed)
    key, sk = random.split(key)
    params = ld_pol.init(sk, ld_env.state_dim, ld_env.action_dim, nh, nb)
    learner = TrainState.create(params=params, apply_fn=lambda *_: None, tx=optax.adam(3e-4))
    obs_dim = ld_env.obs_dim

    def custom_lp(z, s):
        mu, sig = _ld_mobs(s), _ld_sobs(s)
        r_i = jnp.mean(((z - mu) / sig) ** 2)
        quad_ll, log_det = -0.5 * obs_dim * r_i, -jnp.sum(jnp.log(sig))
        if train_filter == "B0_standard_bayes":
            return quad_ll + log_det
        elif train_filter == "B2_student_t":
            return -0.5 * (2.5 + 1.0) * jnp.sum(jnp.log1p(((z - mu) / sig) ** 2 / 2.5)) + log_det
        elif train_filter == "B1_fixed_tempered":
            return 0.25 * (quad_ll + log_det)
        raise ValueError(train_filter)

    def m2_reweight_stateful(state, observation, trk):
        mu_p = jax.vmap(_ld_mobs)(state.particles)
        sig_p = jax.vmap(_ld_sobs)(state.particles)
        prior_w = state.weights
        mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)
        obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)
        epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)
        z2 = jnp.mean(((observation - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))
        s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)
        s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)
        new_trk = jnp.where(z2 > trk, s_up, s_dn)
        alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)
        alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)
        alpha_t = jnp.minimum(alpha_fast, alpha_slow)
        r_i = jnp.mean(((observation[None, :] - mu_p) / sig_p) ** 2, axis=-1)
        lw = alpha_t * (-0.5 * obs_dim * r_i) - jnp.sum(jnp.log(sig_p), axis=-1) + state.log_weights
        w = jnp.exp(lw - jax.nn.logsumexp(lw))
        return state._replace(log_weights=lw, weights=w), new_trk

    @jax.jit
    def smc_m2_stateful(rng_key, policy_params):
        k0, k1 = random.split(rng_key)
        hs0, bs0, bi0 = smc_init(k0, nh, nb, ld_env.belief_prior, ld_pol, ld_env.obs_model)
        trks0 = jnp.ones((nh,))
        def step(carry, inp):
            hs, bs, trks = carry
            k, t_idx = inp
            k, sk1 = random.split(k)
            hs = resample_history(sk1, hs, systematic_resampling)
            ridx = hs.resampling_indices
            bs = jax.tree.map(lambda x: x[ridx], bs)
            trks = trks[ridx]
            k, bks = custom_split(k, nh + 1)
            bs = jax.vmap(resample_belief, in_axes=(0, 0, None))(bks, bs, systematic_resampling)
            k, ak = random.split(k)
            acts, _ = ld_pol.sample(rng_key=ak, particles=bs.particles, weights=bs.weights, params=policy_params)
            k, pks = custom_split(k, nh + 1)
            bparts = jax.vmap(propagate_belief, in_axes=(0, None, 0, 0))(pks, ld_env.trans_model, bs.particles, acts)
            bs = bs._replace(particles=bparts)
            k, oks = custom_split(k, nh + 1)
            obs = jax.vmap(sample_marginal_obs, in_axes=(0, None, 0))(oks, ld_env.obs_model, bs)
            bs, trks = jax.vmap(m2_reweight_stateful, in_axes=(0, 0, 0))(bs, obs, trks)
            bi = BeliefInfo(ess=effective_sample_size(bs.log_weights), mean=weighted_mean(bs.particles, bs.weights), covar=weighted_covar(bs.particles, bs.weights))
            lpot, rews = jax.vmap(log_potential, in_axes=(0, 0, 0, None, None, None, None))(bs, acts, hs.particles.actions, t_idx, ld_env.reward_fn, 0.001, 0.25)
            lw = hs.log_weights + lpot
            w = jax.nn.softmax(lw)
            l_marg = jax.nn.logsumexp(lw) - jax.nn.logsumexp(hs.log_weights)
            hp = HistoryParticles(actions=acts, carry=None, observations=obs)
            hs = HistoryState(particles=hp, log_weights=lw, weights=w, resampling_indices=ridx, rewards=rews)
            return (hs, bs, trks), (hs, bs, bi, l_marg)
        _, (hs_all, bs_all, bi_all, lm_all) = jax.lax.scan(
            step, (hs0, bs0, trks0), (random.split(k1, ld_env.num_time_steps), jnp.arange(1, ld_env.num_time_steps + 1))
        )
        hs_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), hs0, hs_all)
        bs_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), bs0, bs_all)
        bi_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), bi0, bi_all)
        return hs_cat, bs_cat, bi_cat, lm_all

    smc_mod.reweight_belief = orig_reweight_belief
    obs_m = ld_env.obs_model if train_filter == "M2_asg_nis_dz" else ObservationModel(sample=ld_env.obs_model.sample, log_prob=custom_lp)

    num_steps = 0
    while num_steps <= 500_000:
        key, sk = random.split(key)
        if train_filter == "M2_asg_nis_dz":
            hs, bs, bi, _ = smc_m2_stateful(sk, learner.params)
        else:
            hs, bs, bi, _ = smc(
                sk, ld_env.num_time_steps, nh, nb, ld_env.belief_prior, ld_pol, learner.params,
                ld_env.trans_model, obs_m, ld_env.reward_fn,
                0.001, 0.25, systematic_resampling, systematic_resampling,
            )
        num_steps += nh * (ld_env.num_time_steps + 1)
        key, sk = random.split(key)
        th, tb, _ = backward_tracing(sk, hs, bs, bi)
        key, sk = random.split(key)
        acts, parts, ws = prepare_trajectories(sk, th.actions, tb)
        key, sk = random.split(key)
        for bidx in batch_data(sk, acts.shape[0], 256):
            learner, _ = train_attention_policy(
                learner=learner, policy=ld_pol,
                actions=acts[bidx], particles=parts[bidx], weights=ws[bidx],
            )
    smc_mod.reweight_belief = orig_reweight_belief
    return learner.params

G9_FILTERS = ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div", "B8_nis_iae_simple", "M2_asg_nis_dz"]
G9_CONDS = ["clean", "outlier_20pct", "scale_mismatch_3x"]

for seed in (0, 1, 2):
    print(f"=== G12-G9 Protocol A | seed={seed} ===", flush=True)
    p_clean = train_ld_with_filter(seed, "B0_standard_bayes")
    for cm in G9_CONDS:
        for fm in G9_FILTERS:
            m = eval_once(ld_env, "light-dark-2d", ld_pol, p_clean, seed, cm, fm, 1024, 32)
            results["g9_protocol_a"].append({"seed": seed, "corruption": cm, "filter": fm, **m})
    save_results()

for tf in ["B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "M2_asg_nis_dz"]:
    for seed in (0, 1, 2):
        print(f"=== G12-G9 Protocol B | tf={tf} | seed={seed} ===", flush=True)
        p_tf = train_ld_with_filter(seed, tf)
        for cm in G9_CONDS:
            m = eval_once(ld_env, "light-dark-2d", ld_pol, p_tf, seed, cm, tf, 1024, 32)
            results["g9_protocol_b"].append({"seed": seed, "train_filter": tf, "corruption": cm, **m})
        save_results()

print("G12 TRI + G9 DONE.", flush=True)
