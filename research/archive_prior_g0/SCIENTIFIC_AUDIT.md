# SCIENTIFIC_AUDIT.md — Critical Research Audit

**Scope:** Limited CPU audit (`< 1 min` total CPU) covering `arXiv:2607.20239` novelty check, BMA math/leakage audit, quantization ablation, multi-coverage & fixed-discount expert comparison, and 3-candidate screening.

## 1. Novelty & Literature Audit (`arXiv:2607.20239`)
- **Paper:** *Adaptive Bayesian Online Learning via Expert Aggregation* (Jungbin Jun & Ilsang Ohn, `arXiv:2607.20239`).
- **Overlap:** Directly proposes aggregating multiple Bayesian online learning experts via sequential predictive losses and explicitly applies it to **Online Conformal Inference**.
- **Novelty Risk for `BMA_DiscBayes`:** **HIGH** — our BMA over discounted Bayesian experts overlaps directly with `arXiv:2607.20239`.

## 2. Correctness & Protocol Audit
- **Predict-before-update:** Verified in pilot & audit loops (`output(tau)` called strictly before `update(y)`).
- **No future leakage:** `AMD.csv` and `NVDA.csv` sorted chronologically; causal return normalization `|r_t| / 0.20` clipped to `[0, 1]`.

## 3. Quantization Ablation (`AMD[:1500]`, $\tau = 0.90$)
| Method | Coverage | Mean Pinball Loss | Runtime (s) |
|---|---:|---:|---:|
| `BMA_100` | 0.8813 | 0.022161 | 0.12 |
| `BMA_500` | 0.8873 | 0.022303 | 0.09 |
| `BMA_1000` | 0.8900 | 0.022172 | 0.09 |
| `Bayes_Exact` | 0.9273 | 0.023365 | 2.33 |
| `OGD_lr1` | 0.8987 | 0.022212 | 0.00 |
| `ACI_g0.05` | 0.8960 | **0.021736** | 0.32 |

**Finding:** Increasing bins from `100` to `1000` does **not** reduce pinball loss (`0.02216 -> 0.02217`). Discretization was **not** the cause of `BMA`'s gap vs `ACI`.

## 4. Multi-Coverage & Fixed-Discount Expert Comparison (`AMD`, $T = 9,434$)
| Method | Crossings | $\tau=0.80$ (cov, pinball) | $\tau=0.90$ (cov, pinball) | $\tau=0.95$ (cov, pinball) | $\tau=0.99$ (cov, pinball) |
|---|---:|---|---|---|---|
| `Fixed_0.90` | 0 | `0.786, 0.03874` | `0.881, 0.02879` | `0.927, 0.02051` | `0.962, 0.00872` |
| `Fixed_0.95` | 0 | `0.793, 0.03804` | `0.890, 0.02800` | `0.939, 0.01932` | `0.976, 0.00770` |
| `Fixed_0.99` | 0 | `0.796, 0.03859` | `0.897, 0.02813` | `0.947, 0.01904` | `0.988, 0.00680` |
| `Fixed_0.999` | 0 | `0.795, 0.04016` | `0.895, 0.02959` | `0.947, 0.02010` | `0.988, 0.00669` |
| `BMA_Adaptive` | 0 | `0.783, 0.03944` | `0.889, 0.02902` | `0.944, 0.01965` | `0.987, 0.00664` |
| `OGD_lr1` | 134 | `0.800, 0.03843` | `0.900, 0.02825` | `0.950, 0.01934` | `0.990, 0.00681` |
| `ACI_g0.05` | 1282 | `0.799, 0.03870` | `0.897, 0.02848` | `0.944, 0.01951` | `0.979, 0.00708` |

**Finding:** `BMA_Adaptive` **underperforms** `Fixed_0.95` (`0.02902 vs 0.02800` at $\tau=0.90$) and `Fixed_0.99` (`0.01965 vs 0.01904` at $\tau=0.95$) because full-density histogram likelihood weighting favors bulk-density fit over tail-quantile accuracy. Its only advantage over `OGD`/`ACI` is `0` quantile crossings (which `Fixed_0.95` already has).

## 5. Three-Candidate Comparison

| Criterion | Candidate 1: `Bayesian-Conformal` | Candidate 2: `particle-pomdp` (NeurIPS 2025) | Candidate 3: `conformal-bayesopt` |
|---|---|---|---|
| **Empirical Evidence** | Tested on `AMD`/`NVDA`: `BMA` loses to `Fixed_0.95` and `ACI` | Verified repo (`ppomdp/`, `dvrl`, `slac`, `dsmc`, `lightdark2d`, `triangulation`); requires JAX on Kaggle GPU | Repo unavailable/empty on clone (`README.md` missing) |
| **Research Gap** | Weak/closed (`arXiv:2607.20239`) | Strong: SMC belief-state POMDP policy optimization & active information gathering | Unverified |
| **Novelty Risk** | **HIGH** (`arXiv:2607.20239`) | **LOW-MEDIUM** (NeurIPS 2025 SOTA codebase, active perception benchmarks) | Unknown |
| **Coursework Value** | High (clean, fast) | **Very High** (true SMC + POMDP + belief-state control) | Low (blocked) |
| **CV / Paper Value** | Low (negative result + overlap) | **High** (NeurIPS 2025 POMDP/Active Perception) | Low (blocked) |
