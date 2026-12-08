import json
import py_compile
from pathlib import Path

ROOT = Path("d:/Hoc-Bayesian/DOAN")

# ---------------------------------------------------------
# 1. Build kaggle/p3o_g12_ld2d
# ---------------------------------------------------------
ld_dir = ROOT / "kaggle/p3o_g12_ld2d"
ld_dir.mkdir(parents=True, exist_ok=True)
(ld_dir / "kernel-metadata.json").write_text(json.dumps({
    "id": "qucthai/p3o-g12-ld2d",
    "title": "p3o-g12-ld2d",
    "code_file": "run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": []
}, indent=2) + "\n", encoding="utf-8")

ld_src = (ROOT / "kaggle/p3o_g11_ld2d/run.py").read_text(encoding="utf-8")

# Output filename & key
ld_src = ld_src.replace("g11_ld2d_results.json", "g12_ld2d_results.json")
ld_src = ld_src.replace('"g11_evals": []', '"g12_evals": []')
ld_src = ld_src.replace('results["g11_evals"]', 'results["g12_evals"]')
ld_src = ld_src.replace("=== G11 LD2D", "=== G12 LD2D")
ld_src = ld_src.replace("[G11-LD2D]", "[G12-LD2D]")
ld_src = ld_src.replace("G11 LD2D DONE.", "G12 LD2D DONE.")

# Pass time_idx into compute_log_weights, init_belief_fn, update_belief_fn (for D3 Oracle)
ld_src = ld_src.replace(
    "def compute_log_weights(z, particles, prior_lw, trk):",
    "def compute_log_weights(z, particles, prior_lw, trk, time_idx=0):"
)

# Fix D4: B2_student_t product-of-1D-t
ld_src = ld_src.replace(
    '        elif filter_mode == "B2_student_t":\n'
    '            nu = 2.5\n'
    '            alpha_t, new_trk = jnp.array(1.0), trk\n'
    '            lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw',
    '        elif filter_mode == "B2_student_t":\n'
    '            nu = 2.5\n'
    '            alpha_t, new_trk = jnp.array(1.0), trk\n'
    '            sq_z = ((z[None, :] - mu_p) / sig_p) ** 2\n'
    '            lw = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(sq_z / nu), axis=-1) + log_det + prior_lw'
)

# Add D8 (B7_wolf_pred) and D2 (Abl_no_deadzone), and fix D3+D4 in Oracle
ld_src = ld_src.replace(
    '        elif filter_mode == "B7_wolf_imq":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw',
    '        elif filter_mode == "B7_wolf_imq":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '        elif filter_mode == "B7_wolf_pred":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + z2 / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw'
)

ld_src = ld_src.replace(
    '        elif filter_mode == "Abl_deadzone_only":',
    '        elif filter_mode == "Abl_no_deadzone":\n'
    '            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)\n'
    '            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)\n'
    '            new_trk = jnp.where(z2 > trk, s_up, s_dn)\n'
    '            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)\n'
    '            alpha_slow = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)\n'
    '            alpha_t = jnp.minimum(alpha_fast, alpha_slow)\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '        elif filter_mode == "Abl_deadzone_only":'
)

old_oracle = (
    '        elif filter_mode == "Oracle":\n'
    '            new_trk = trk\n'
    '            if corruption_mode == "scale_mismatch_3x":\n'
    '                alpha_t = jnp.array(1.0 / 9.0)\n'
    '                lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '            elif corruption_mode == "unseen_scale_mismatch_4x":\n'
    '                alpha_t = jnp.array(1.0 / 16.0)\n'
    '                lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '            elif corruption_mode in ("student_t_df2.5", "unseen_student_t_df3"):\n'
    '                nu = 2.5 if corruption_mode == "student_t_df2.5" else 3.0\n'
    '                alpha_t = jnp.array(1.0)\n'
    '                lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw\n'
    '            else:\n'
    '                alpha_t = jnp.array(1.0)\n'
    '                lw = quad_ll + log_det + prior_lw'
)
new_oracle = (
    '        elif filter_mode == "Oracle":\n'
    '            new_trk = trk\n'
    '            if corruption_mode == "scale_mismatch_3x":\n'
    '                alpha_t = jnp.array(1.0 / 9.0)\n'
    '                lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '            elif corruption_mode == "unseen_scale_mismatch_4x":\n'
    '                alpha_t = jnp.array(1.0 / 16.0)\n'
    '                lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '            elif corruption_mode in ("student_t_df2.5", "unseen_student_t_df3"):\n'
    '                nu = 2.5 if corruption_mode == "student_t_df2.5" else 3.0\n'
    '                alpha_t = jnp.array(1.0)\n'
    '                sq_z = ((z[None, :] - mu_p) / sig_p) ** 2\n'
    '                lw = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(sq_z / nu), axis=-1) + log_det + prior_lw\n'
    '            elif corruption_mode == "outlier_20pct":\n'
    '                alpha_t = jnp.array(1.0)\n'
    '                lp_in = jnp.log(0.80) + quad_ll + log_det\n'
    '                lp_out = jnp.log(0.20) - 0.5 * jnp.sum(((z[None, :] - mu_p) / gross_sigma) ** 2, axis=-1) - obs_dim * jnp.log(gross_sigma)\n'
    '                lw = jnp.logaddexp(lp_in, lp_out) + prior_lw\n'
    '            elif corruption_mode == "unseen_skewed_burst_t5_12":\n'
    '                in_b = (time_idx >= 5) & (time_idx <= 12)\n'
    '                mult = jnp.where(in_b, 4.0, 1.0)\n'
    '                bias = jnp.where(in_b, 2.5, 0.0)\n'
    '                alpha_t = 1.0 / (mult ** 2)\n'
    '                q_b = -0.5 * jnp.sum(((z[None, :] - (mu_p + bias)) / (mult * sig_p)) ** 2, axis=-1)\n'
    '                lw = q_b + log_det + prior_lw\n'
    '            elif corruption_mode == "unseen_gradual_drift_1_to_4x":\n'
    '                mult = 1.0 + 3.0 * (jnp.asarray(time_idx, dtype=jnp.float64) / 30.0)\n'
    '                alpha_t = 1.0 / (mult ** 2)\n'
    '                lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '            else:\n'
    '                alpha_t = jnp.array(1.0)\n'
    '                lw = quad_ll + log_det + prior_lw'
)
assert old_oracle in ld_src, "old_oracle not found in ld_src"
ld_src = ld_src.replace(old_oracle, new_oracle)

# Pass time_idx in init_belief_fn and update_belief_fn
ld_src = ld_src.replace(
    "lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0))",
    "lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0), 0)"
)
ld_src = ld_src.replace(
    "def update_belief_fn(key, b_state, trk, obs, act):\n"
    "        k1, k2 = random.split(key, 2)\n"
    "        res = resample_belief(k1, b_state, systematic_resampling)\n"
    "        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)\n"
    "        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk)",
    "def update_belief_fn(key, b_state, trk, obs, act, time_idx):\n"
    "        k1, k2 = random.split(key, 2)\n"
    "        res = resample_belief(k1, b_state, systematic_resampling)\n"
    "        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)\n"
    "        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk, time_idx)"
)
ld_src = ld_src.replace(
    "beliefs, trks, alphas = jax.vmap(update_belief_fn)(\n"
    "                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions\n"
    "            )",
    "beliefs, trks, alphas = jax.vmap(update_belief_fn, (0, 0, 0, 0, 0, None))(\n"
    "                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions, time_idx\n"
    "            )"
)

ld_src = ld_src.replace(
    'FILTERS = [\n'
    '    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",\n'
    '    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B8_nis_iae_simple",\n'
    '    "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle",\n'
    ']',
    'FILTERS = [\n'
    '    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",\n'
    '    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B7_wolf_pred", "B8_nis_iae_simple",\n'
    '    "Abl_no_deadzone", "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle",\n'
    ']'
)
# Skip particle_sensitivity in G12 (already verified in G11) to stay fast & focused
ld_src = ld_src.replace("    if seed in (0, 1, 2):", "    if False:")
ld_src = ld_src.replace(
    "B0={results['g12_evals'][-11]['mean_return']:.2f} B8={results['g12_evals'][-4]['mean_return']:.2f} M2={results['g12_evals'][-2]['mean_return']:.2f}",
    "B0={results['g12_evals'][-13]['mean_return']:.2f} B7p={results['g12_evals'][-6]['mean_return']:.2f} M2={results['g12_evals'][-2]['mean_return']:.2f}"
)

(ld_dir / "run.py").write_text(ld_src, encoding="utf-8")
py_compile.compile(str(ld_dir / "run.py"), doraise=True)
print("OK compiled", ld_dir / "run.py")

# ---------------------------------------------------------
# 2. Build kaggle/p3o_g12_tri_g9
# ---------------------------------------------------------
tri_dir = ROOT / "kaggle/p3o_g12_tri_g9"
tri_dir.mkdir(parents=True, exist_ok=True)
(tri_dir / "kernel-metadata.json").write_text(json.dumps({
    "id": "qucthai/p3o-g12-tri-g9",
    "title": "p3o-g12-tri-g9",
    "code_file": "run.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": []
}, indent=2) + "\n", encoding="utf-8")

tri_src = (ROOT / "kaggle/p3o_g11_tri_g9/run.py").read_text(encoding="utf-8")
tri_src = tri_src.replace("g11_tri_g9_results.json", "g12_tri_g9_results.json")
tri_src = tri_src.replace('"tri_g11_evals": []', '"tri_g12_evals": []')
tri_src = tri_src.replace('results["tri_g11_evals"]', 'results["tri_g12_evals"]')
tri_src = tri_src.replace("=== G11 TRI", "=== G12 TRI")
tri_src = tri_src.replace("[G11-TRI]", "[G12-TRI]")
tri_src = tri_src.replace("=== G11-G9", "=== G12-G9")
tri_src = tri_src.replace("G11 TRI + G9 DONE.", "G12 TRI + G9 DONE.")

# Import smc internals for D1 stateful smc_m2_stateful
tri_src = tri_src.replace(
    "from ppomdp.smc import smc, backward_tracing",
    "from ppomdp.smc import smc, backward_tracing\n"
    "from ppomdp.smc._smc import smc_init\n"
    "from ppomdp.smc.utils import resample_history, sample_marginal_obs, log_potential\n"
    "from ppomdp.core import BeliefInfo, HistoryParticles, HistoryState"
)

tri_src = tri_src.replace(
    "def compute_log_weights(z, particles, prior_lw, trk):",
    "def compute_log_weights(z, particles, prior_lw, trk, time_idx=0):"
)
tri_src = tri_src.replace(
    '        elif filter_mode == "B2_student_t":\n'
    '            nu = 2.5\n'
    '            alpha_t, new_trk = jnp.array(1.0), trk\n'
    '            lw = -0.5 * (nu + obs_dim) * jnp.log1p((obs_dim * r_i) / nu) + log_det + prior_lw',
    '        elif filter_mode == "B2_student_t":\n'
    '            nu = 2.5\n'
    '            alpha_t, new_trk = jnp.array(1.0), trk\n'
    '            sq_z = ((z[None, :] - mu_p) / sig_p) ** 2\n'
    '            lw = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p(sq_z / nu), axis=-1) + log_det + prior_lw'
)
tri_src = tri_src.replace(
    '        elif filter_mode == "B7_wolf_imq":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw',
    '        elif filter_mode == "B7_wolf_imq":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + r_fast / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '        elif filter_mode == "B7_wolf_pred":\n'
    '            alpha_t = jnp.clip(1.0 / (1.0 + z2 / 4.0), 0.05, 1.0)\n'
    '            new_trk = trk\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw'
)
tri_src = tri_src.replace(
    '        elif filter_mode == "Abl_deadzone_only":',
    '        elif filter_mode == "Abl_no_deadzone":\n'
    '            s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)\n'
    '            s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)\n'
    '            new_trk = jnp.where(z2 > trk, s_up, s_dn)\n'
    '            alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)\n'
    '            alpha_slow = jnp.clip(1.0 / jnp.maximum(new_trk, 1.0), 0.05, 1.0)\n'
    '            alpha_t = jnp.minimum(alpha_fast, alpha_slow)\n'
    '            lw = alpha_t * quad_ll + log_det + prior_lw\n'
    '        elif filter_mode == "Abl_deadzone_only":'
)

assert old_oracle in tri_src, "old_oracle not found in tri_src"
tri_src = tri_src.replace(old_oracle, new_oracle)

tri_src = tri_src.replace(
    "lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0))",
    "lw, w, _, trk = compute_log_weights(obs, particles, prior_lw, jnp.array(1.0), 0)"
)
tri_src = tri_src.replace(
    "def update_belief_fn(key, b_state, trk, obs, act):\n"
    "        k1, k2 = random.split(key, 2)\n"
    "        res = resample_belief(k1, b_state, systematic_resampling)\n"
    "        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)\n"
    "        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk)",
    "def update_belief_fn(key, b_state, trk, obs, act, time_idx):\n"
    "        k1, k2 = random.split(key, 2)\n"
    "        res = resample_belief(k1, b_state, systematic_resampling)\n"
    "        parts = propagate_belief(k2, env_obj.trans_model, res.particles, act)\n"
    "        lw, w, alpha_t, new_trk = compute_log_weights(obs, parts, res.log_weights, trk, time_idx)"
)
tri_src = tri_src.replace(
    "beliefs, trks, alphas = jax.vmap(update_belief_fn)(\n"
    "                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions\n"
    "            )",
    "beliefs, trks, alphas = jax.vmap(update_belief_fn, (0, 0, 0, 0, 0, None))(\n"
    "                random.split(bk_key, num_trajectories), beliefs, trks, observations, actions, time_idx\n"
    "            )"
)

tri_src = tri_src.replace(
    'FILTERS = [\n'
    '    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",\n'
    '    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B8_nis_iae_simple",\n'
    '    "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle",\n'
    ']',
    'FILTERS = [\n'
    '    "B0_standard_bayes", "B1_fixed_tempered", "B2_student_t", "B3_beta_div",\n'
    '    "B4_iae_scale", "B5_ess_tempering", "B7_wolf_imq", "B7_wolf_pred", "B8_nis_iae_simple",\n'
    '    "Abl_no_deadzone", "Abl_deadzone_only", "M2_asg_nis_dz", "Oracle",\n'
    ']'
)

# D5: Decouple eval_log_key from training key in Triangulation
tri_src = tri_src.replace(
    "    key = random.key(seed)\n"
    "    key, sk = random.split(key)\n"
    "    params = tri_pol.init(sk, tri_env.state_dim, tri_env.action_dim, nh, nb)",
    "    key = random.key(seed)\n"
    "    eval_log_key = random.key(10000 + seed)\n"
    "    key, sk = random.split(key)\n"
    "    params = tri_pol.init(sk, tri_env.state_dim, tri_env.action_dim, nh, nb)"
)
tri_src = tri_src.replace(
    "        if seed in (0, 4) and (epoch % 15 == 0 or num_steps > 500_000):\n"
    "            key, sk = random.split(key)\n"
    "            rew, *_ = policy_evaluation(",
    "        if seed in (0, 4) and (epoch % 15 == 0 or num_steps > 500_000):\n"
    "            eval_log_key, sk = random.split(eval_log_key)\n"
    "            rew, *_ = policy_evaluation("
)
tri_src = tri_src.replace("    if seed in (0, 1, 2):", "    if False:")
tri_src = tri_src.replace(
    "B0={results['tri_g12_evals'][-11]['mean_return']:.2f} M2={results['tri_g12_evals'][-2]['mean_return']:.2f}",
    "B0={results['tri_g12_evals'][-13]['mean_return']:.2f} B7p={results['tri_g12_evals'][-6]['mean_return']:.2f} M2={results['tri_g12_evals'][-2]['mean_return']:.2f}"
)

# D4 in Protocol B B2_student_t & D1 stateful smc_m2_stateful in Protocol B
tri_src = tri_src.replace(
    '        elif train_filter == "B2_student_t":\n'
    '            return -0.5 * (2.5 + obs_dim) * jnp.log1p((obs_dim * r_i) / 2.5) + log_det',
    '        elif train_filter == "B2_student_t":\n'
    '            return -0.5 * (2.5 + 1.0) * jnp.sum(jnp.log1p(((z - mu) / sig) ** 2 / 2.5)) + log_det'
)

old_m2_train = (
    '    if train_filter == "M2_asg_nis_dz":\n'
    '        def m2_reweight(model, state, observation):\n'
    '            mu_p = jax.vmap(_ld_mobs)(state.particles)\n'
    '            sig_p = jax.vmap(_ld_sobs)(state.particles)\n'
    '            prior_w = state.weights\n'
    '            mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)\n'
    '            obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)\n'
    '            epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)\n'
    '            z2 = jnp.mean(((observation - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))\n'
    '            alpha_t = jnp.where(z2 > 3.0, jnp.clip(3.0 / z2, 0.05, 1.0), 1.0)\n'
    '            r_i = jnp.mean(((observation[None, :] - mu_p) / sig_p) ** 2, axis=-1)\n'
    '            lw = alpha_t * (-0.5 * obs_dim * r_i) - jnp.sum(jnp.log(sig_p), axis=-1) + state.log_weights\n'
    '            w = jnp.exp(lw - jax.nn.logsumexp(lw))\n'
    '            return state._replace(log_weights=lw, weights=w)\n'
    '        smc_mod.reweight_belief = m2_reweight\n'
    '        obs_m = ld_env.obs_model\n'
    '    else:\n'
    '        smc_mod.reweight_belief = orig_reweight_belief\n'
    '        obs_m = ObservationModel(sample=ld_env.obs_model.sample, log_prob=custom_lp)\n\n'
    '    num_steps = 0\n'
    '    while num_steps <= 500_000:\n'
    '        key, sk = random.split(key)\n'
    '        hs, bs, bi, _ = smc(\n'
    '            sk, ld_env.num_time_steps, nh, nb, ld_env.belief_prior, ld_pol, learner.params,\n'
    '            ld_env.trans_model, obs_m, ld_env.reward_fn,\n'
    '            0.001, 0.25, systematic_resampling, systematic_resampling,\n'
    '        )'
)

new_m2_train = (
    '    def m2_reweight_stateful(state, observation, trk):\n'
    '        mu_p = jax.vmap(_ld_mobs)(state.particles)\n'
    '        sig_p = jax.vmap(_ld_sobs)(state.particles)\n'
    '        prior_w = state.weights\n'
    '        mu_bar = jnp.sum(prior_w[:, None] * mu_p, axis=0)\n'
    '        obs_var = jnp.sum(prior_w[:, None] * (sig_p ** 2), axis=0)\n'
    '        epi_var = jnp.sum(prior_w[:, None] * ((mu_p - mu_bar[None, :]) ** 2), axis=0)\n'
    '        z2 = jnp.mean(((observation - mu_bar) ** 2) / (obs_var + epi_var + 1e-8))\n'
    '        s_up = 0.80 * trk + 0.20 * jnp.clip(z2, 1.0, 25.0)\n'
    '        s_dn = 0.50 * trk + 0.50 * jnp.clip(z2, 1.0, 25.0)\n'
    '        new_trk = jnp.where(z2 > trk, s_up, s_dn)\n'
    '        alpha_fast = jnp.clip(3.0 / jnp.maximum(z2, 1e-6), 0.05, 1.0)\n'
    '        alpha_slow = jnp.where(new_trk > 1.8, jnp.clip(1.0 / new_trk, 0.05, 1.0), 1.0)\n'
    '        alpha_t = jnp.minimum(alpha_fast, alpha_slow)\n'
    '        r_i = jnp.mean(((observation[None, :] - mu_p) / sig_p) ** 2, axis=-1)\n'
    '        lw = alpha_t * (-0.5 * obs_dim * r_i) - jnp.sum(jnp.log(sig_p), axis=-1) + state.log_weights\n'
    '        w = jnp.exp(lw - jax.nn.logsumexp(lw))\n'
    '        return state._replace(log_weights=lw, weights=w), new_trk\n\n'
    '    @jax.jit\n'
    '    def smc_m2_stateful(rng_key, policy_params):\n'
    '        k0, k1 = random.split(rng_key)\n'
    '        hs0, bs0, bi0 = smc_init(k0, nh, nb, ld_env.belief_prior, ld_pol, ld_env.obs_model)\n'
    '        trks0 = jnp.ones((nh,))\n'
    '        def step(carry, inp):\n'
    '            hs, bs, trks = carry\n'
    '            k, t_idx = inp\n'
    '            k, sk1 = random.split(k)\n'
    '            hs = resample_history(sk1, hs, systematic_resampling)\n'
    '            ridx = hs.resampling_indices\n'
    '            bs = jax.tree.map(lambda x: x[ridx], bs)\n'
    '            trks = trks[ridx]\n'
    '            k, bks = custom_split(k, nh + 1)\n'
    '            bs = jax.vmap(resample_belief, in_axes=(0, 0, None))(bks, bs, systematic_resampling)\n'
    '            k, ak = random.split(k)\n'
    '            acts, _ = ld_pol.sample(rng_key=ak, particles=bs.particles, weights=bs.weights, params=policy_params)\n'
    '            k, pks = custom_split(k, nh + 1)\n'
    '            bparts = jax.vmap(propagate_belief, in_axes=(0, None, 0, 0))(pks, ld_env.trans_model, bs.particles, acts)\n'
    '            bs = bs._replace(particles=bparts)\n'
    '            k, oks = custom_split(k, nh + 1)\n'
    '            obs = jax.vmap(sample_marginal_obs, in_axes=(0, None, 0))(oks, ld_env.obs_model, bs)\n'
    '            bs, trks = jax.vmap(m2_reweight_stateful, in_axes=(0, 0, 0))(bs, obs, trks)\n'
    '            bi = BeliefInfo(ess=effective_sample_size(bs.log_weights), mean=weighted_mean(bs.particles, bs.weights), covar=weighted_covar(bs.particles, bs.weights))\n'
    '            lpot, rews = jax.vmap(log_potential, in_axes=(0, 0, 0, None, None, None, None))(bs, acts, hs.particles.actions, t_idx, ld_env.reward_fn, 0.001, 0.25)\n'
    '            lw = hs.log_weights + lpot\n'
    '            w = jax.nn.softmax(lw)\n'
    '            l_marg = jax.nn.logsumexp(lw) - jax.nn.logsumexp(hs.log_weights)\n'
    '            hp = HistoryParticles(actions=acts, carry=None, observations=obs)\n'
    '            hs = HistoryState(particles=hp, log_weights=lw, weights=w, resampling_indices=ridx, rewards=rews)\n'
    '            return (hs, bs, trks), (hs, bs, bi, l_marg)\n'
    '        _, (hs_all, bs_all, bi_all, lm_all) = jax.lax.scan(\n'
    '            step, (hs0, bs0, trks0), (random.split(k1, ld_env.num_time_steps), jnp.arange(1, ld_env.num_time_steps + 1))\n'
    '        )\n'
    '        hs_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), hs0, hs_all)\n'
    '        bs_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), bs0, bs_all)\n'
    '        bi_cat = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b], axis=0), bi0, bi_all)\n'
    '        return hs_cat, bs_cat, bi_cat, lm_all\n\n'
    '    smc_mod.reweight_belief = orig_reweight_belief\n'
    '    obs_m = ld_env.obs_model if train_filter == "M2_asg_nis_dz" else ObservationModel(sample=ld_env.obs_model.sample, log_prob=custom_lp)\n\n'
    '    num_steps = 0\n'
    '    while num_steps <= 500_000:\n'
    '        key, sk = random.split(key)\n'
    '        if train_filter == "M2_asg_nis_dz":\n'
    '            hs, bs, bi, _ = smc_m2_stateful(sk, learner.params)\n'
    '        else:\n'
    '            hs, bs, bi, _ = smc(\n'
    '                sk, ld_env.num_time_steps, nh, nb, ld_env.belief_prior, ld_pol, learner.params,\n'
    '                ld_env.trans_model, obs_m, ld_env.reward_fn,\n'
    '                0.001, 0.25, systematic_resampling, systematic_resampling,\n'
    '            )'
)
assert old_m2_train in tri_src, "old_m2_train not found in tri_src"
tri_src = tri_src.replace(old_m2_train, new_m2_train)

(tri_dir / "run.py").write_text(tri_src, encoding="utf-8")
py_compile.compile(str(tri_dir / "run.py"), doraise=True)
print("OK compiled", tri_dir / "run.py")
