# Protocol `lightdark_v1` (Locked Before Full Run)

- **Environment:** `LightDark2D(light_x=4.0, sigma_min=0.05, sigma_dark=2.0, step_max=0.5)`, `horizon=20`, `init_mean=(-2.0, 1.0)`, `init_std=1.5`.
- **Seeds & Sample Size:** `5` seeds (`42, 43, 44, 45, 46`), `100` episodes per seed (`500` episodes total per method).
- **Methods:** `Greedy_MAP`, `QMDP`, `Active_InfoGain` (`info_weight = 4.0 * rem_frac`).
- **Ablations (seed=42, 100 episodes):**
  1. Particle count $N \in \{50, 200, 500\}$.
  2. Dark observation noise $\sigma_{\text{dark}} \in \{1.0, 2.0, 4.0\}$.
- **Metrics:** Mean return, final distance to goal, belief RMSE, success rate (`final_dist < 0.5`), runtime (s).
