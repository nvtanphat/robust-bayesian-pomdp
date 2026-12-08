# Advisor Report — 2D Light-Dark Active Localization POMDP (G5/G6)

**Date:** 2026-12-08 | **Protocol:** [lightdark_v1.md](file:///d:/Hoc-Bayesian/DOAN/research/protocols/lightdark_v1.md) | **Metrics:** [metrics.csv](file:///d:/Hoc-Bayesian/DOAN/research/runs/lightdark_v1/metrics.csv)  
**Tests:** `python -m pytest tests/ -q` (`4 passed in 1.39s`) | **Compute:** Local CPU (`< 10s` total, `0` GPU)

## 1. Main 5-Seed Results (`100` episodes/seed, `500` total per policy)

| Policy | Mean Return (± std) | Final Dist (± std) | Belief RMSE (± std) | Success `< 0.5` (± std) |
|---|---:|---:|---:|---:|
| `Greedy_MAP` | `-44.47 ± 3.93` | `0.789 ± 0.017` | `0.611 ± 0.032` | `27.6% ± 4.0%` |
| `QMDP` | `-36.01 ± 3.87` | `0.637 ± 0.024` | `0.613 ± 0.032` | `37.8% ± 3.4%` |
| **`Active_InfoGain`** | **`-32.30 ± 3.30`** | **`0.625 ± 0.028`** | **`0.609 ± 0.032`** | **`39.4% ± 2.2%`** |

## 2. Ablation Summary (`seed = 42`, `100` episodes)
- **Particle Count (`N in {50, 200, 500}`):** `Active_InfoGain` beats `QMDP` at all particle counts (`-34.93 vs -38.64` at `N=50`; `-32.21 vs -35.67` at `N=200`; `-31.94 vs -35.39` at `N=500`), taking `0.99–1.30 s` per 100 episodes.
- **Dark Noise (`sigma_dark in {1.0, 2.0, 4.0}`):** `Active_InfoGain` achieves the highest `mean_return` across all noise regimes (`-22.25 vs -24.66` at `1.0`; `-32.21 vs -35.67` at `2.0`; `-51.27 vs -55.69` at `4.0`).

## 3. Recommendation
- **Track A (Coursework):** **`GO` (Complete)** — Clean, fast, reproducible Bayesian SMC Particle Filter + Active Information-Gathering POMDP with 5-seed + 2-ablation evidence.
- **Track B (Next Step):** If extending toward a paper, compare `Active_InfoGain` against **POMCP / MCTS** and **learned neural belief policies** on higher-dimensional active-perception tasks.
