# Robust Bayesian Active Perception in Continuous SMC-POMDPs

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-11%20passing-brightgreen.svg)](tests/test_asg_filter.py)
[![Upstream Pinned](https://img.shields.io/badge/P3O%20commit-f700fc7-informational.svg)](external/particle-pomdp)

A reproducible local research repository investigating **misspecification-robust Sequential Monte Carlo (SMC) filtering** for continuous active-perception POMDPs (`P3O`). We analyze why standard Bayes (`ESS`-based) and naive robust/adaptive filters degrade clean active sensing under state-dependent noise $\sigma(s)$, and evaluate **`M2_asg_nis_dz`** — a causal deadzone-gated scalar covariance-inflation filter.

**Single Source of Truth:** [`research/`](research/audits/STATE.md) | **Provenance Map:** [`FILE_MIGRATION_MAP.md`](FILE_MIGRATION_MAP.md)

---

## Architecture Overview

```text
  Prior Particles {s_t^(i), w_{t-1}^(i)} & Observation y_t
                         │
                         ▼
     ┌───────────────────────────────────────┐
     │ Law-of-Total-Variance Predictive NIS  │
     │  V_hat = E[sigma(s)^2] + Var(mu(s))   │
     │  z_t^2 = mean((y_t - mu_hat)^2/V_hat) │
     └───────────────────┬───────────────────┘
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  Fast Shock Gate              Asymmetric Slow Tracker
  alpha_fast = clip(           s_t = EMA(z_t^2; g_up=0.20, g_dn=0.50)
    tau_fast / z_t^2)          alpha_slow = 1/s_t if s_t > tau_slow (1.8)
          │                                 else 1.0  [Clean Deadzone]
          └──────────────┬──────────────┘
                         ▼
         alpha_t = min(alpha_fast, alpha_slow) in [0.05, 1.0]
                         │
                         ▼
     Covariance-Inflated SMC Update (R_t(s) = R(s) / alpha_t)
     log w_t^(i) = log w_{t-1}^(i) + alpha_t * quad_ll(i) - sum log sigma_i
```

*(Mathematical equivalence note: scaling only the quadratic Mahalanobis term by $\alpha_t$ while preserving $-\sum_d \log \sigma_{i,d}$ is algebraically equivalent to scalar observation covariance inflation $R_t(s) = R(s)/\alpha_t$, rather than a new generalized-Bayes divergence.)*

---

## Verified Experimental Results (`G12`, 10 Seeds × 1,024 Rollouts)

Pre-registered evaluation on `LightDark2D` (heteroscedastic active perception) and `Triangulation` (bearing-only) with **88-test Holm-Bonferroni** correction (`8` conditions × `11` non-Oracle comparators; [summary JSON](results/g12_stats_summary.json)):

| Regime | `B0` (Std Bayes) | `B2` (Student-$t$) | `B4` (IAE) | `B7` (`WoLF` pred) | `Abl_no_dz` | **`M2_asg_nis_dz`** | `Oracle` |
|---|---|---|---|---|---|---|---|
| `LD2D clean` | **-11.57** | -14.50 | -17.70 | -13.99 | -13.36 | **-11.83** *(5% NI pass, p=0.00875)* | -11.57 |
| `LD2D outlier_20pct` | **-12.36** | -17.89 | -21.07 | -16.92 | -15.81 | -13.44 | -11.15 |
| `LD2D student_t_df2.5` | -28.47 | **-12.64** | -15.58 | -13.74 | -13.71 | -14.81 | -12.64 |
| `LD2D scale_mismatch_3x` | -60.24 | -34.97 | **-17.58** | -36.84 | -25.99 | -30.11 | -13.34 |
| `LD2D unseen_skewed_burst` | -29.41 | -15.22 | -16.39 | -16.10 | **-13.59** | -13.66 *(p_holm=8.3e-8 vs B0)* | -11.99 |
| `LD2D unseen_gradual_drift` | -46.03 | -24.21 | **-15.01** | -25.06 | -18.45 | -22.63 | -12.80 |
| `Tri clean` *(10 seeds)* | -666.21 | -656.77 | -655.05 | **-653.39** | -656.60 | -660.97 *(p_holm=0.0376 vs B0)* | -666.21 |
| `Tri scale_mismatch_3x` | -785.71 | -672.65 | -662.22 | -671.55 | **-659.97** | -662.87 *(p_holm=0.0021 vs B0)* | -649.23 |

### Honest Scope & Negative Results
- **No Universal Dominance:** `B4`/`B8` lead on persistent `LD2D 3x/4x/drift` (at the cost of `-53.0%`/`-24.8%` clean loss), `B2` leads on `LD2D student_t`, `B0` leads on `LD2D outlier_20pct`, and `B1`/`Abl_no_deadzone` achieve higher returns on homoscedastic `Triangulation`.
- **Retraining Trade-off (`G9 Protocol B`, `3` seeds on `LightDark2D`):** Retraining `P3O` with stateful `M2` leads `scale_mismatch_3x` (`-29.00` vs `B0 -53.64`), **but** reduces clean return by `8.4%` (`-10.63 -> -11.52`) and light-strip visits by `49%` (`0.176 -> 0.090`).
- **Runtime Overhead (Post-JIT `seeds 1..9`):** `-0.06%` on `LightDark2D` (`1.141s` vs `1.142s`) and `+0.12%` on `Triangulation` (`1.115s` vs `1.114s`).

---

## Visual Demo (`B0` vs `M2_asg_nis_dz`)

![Standard Bayes vs M2 Demo](results/demo/standard_bayes_vs_m2_demo.png)

Local CPU 20-seed comparison (`python -m demo.visual_comparison`):
- `clean`: `B0` `0.228` vs `M2` `0.236` (`mean_alpha = 0.980`, deadzone active)
- `outlier_20pct`: `B0` `0.554` $\to$ `M2` `0.336` (`mean_alpha = 0.829`)
- `scale_mismatch_3x`: `B0` `1.201` $\to$ `M2` `0.739` (`mean_alpha = 0.687`)
- `unseen_skewed_burst_t5_12`: `B0` `1.162` $\to$ `M2` `0.721` (`mean_alpha = 0.686`)

---

## Repository Structure
```text
├── configs/                 # Locked method (default.yaml) & research configurations
├── src/
│   ├── filters/             # M2_asg_nis_dz & B8_nis_iae_simple reference filters
│   ├── evaluation/          # G12 88-test Holm-Bonferroni, G5-G6 & G8/G11 diagnostics
│   └── utils/               # Portable paths (paths.py), NIS, Euclidean error, Holm helpers
├── demo/                    # Local CPU visual comparison (visual_comparison.py)
├── tests/                   # Unit, equivalence, validation & integration tests
├── kaggle/                  # Preserved standalone JAX experiment scripts (G1–G12)
├── results/                 # Preserved G1–G12 raw JSON outputs, logs & demo plot
├── research/                # Single source of truth (literature, methodology, protocols, audits)
├── external/                # Pinned upstream particle-pomdp (MIT License, commit f700fc7)
└── archive/                 # Retired pre-G0 code/docs & helper scripts
```

## Quick Start (Local Execution)

```bash
pip install -r requirements.txt
python -m pytest tests/test_asg_filter.py
python -m src.evaluation.g12_stats
python -m demo.visual_comparison
```

See [`research/methodology/REPRODUCIBILITY.md`](research/methodology/REPRODUCIBILITY.md) for full local verification and provenance details.
