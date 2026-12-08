"""Unit tests for 2D Light-Dark POMDP and Particle Filter."""
from __future__ import annotations

import numpy as np
from src.lightdark_pomdp_pilot import LightDark2D, ParticleFilter, select_action


def test_obs_std_profile():
    env = LightDark2D(light_x=4.0, sigma_min=0.05, sigma_dark=2.0)
    s_light = env.obs_std(np.array([4.0, 0.0]))
    s_dark = env.obs_std(np.array([-2.0, 0.0]))
    assert s_light < s_dark
    assert np.isclose(s_light, 0.05, atol=1e-6)


def test_particle_filter_weights_and_resampling():
    env = LightDark2D()
    rng = np.random.default_rng(0)
    pf = ParticleFilter(env, n_particles=100, rng=rng)
    pf.reset(np.array([0.0, 0.0]), init_std=1.0)
    for _ in range(5):
        a = select_action(pf, env, "Active_InfoGain", 0, 20)
        assert np.all(np.abs(a) <= env.step_max + 1e-9)
        pf.update(a, np.array([0.1, -0.1]))
        assert np.isclose(np.sum(pf.weights), 1.0)
        assert np.all(pf.weights >= 0.0)
