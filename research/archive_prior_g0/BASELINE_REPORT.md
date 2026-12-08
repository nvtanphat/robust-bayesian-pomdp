# BASELINE_REPORT.md — Official `Bayesian-Conformal` Reproduction

**Repo:** `external/Bayesian-Conformal` (`arXiv:2410.02561`) | **Target:** $\tau = 0.90$ | **Normalization:** Causal $|r_t| / 0.20 \in [0, 1]$, chronological sort.

| Dataset | $T$ | Method | Coverage (Target `0.90`) | Mean Pinball Loss | Mean Width | Runtime (s) |
|---|---:|---|---:|---:|---:|---:|
| `AMD` | 9,434 | `ERM` | 0.8842 | 0.030061 | 0.2640 | 11.59 (all 4) |
| `AMD` | 9,434 | `OGD_lr1` | **0.8999** | **0.028252** | 0.2831 | — |
| `AMD` | 9,434 | `Bayes_Quant100` | 0.8978 | 0.030118 | 0.2787 | — |
| `AMD` | 9,434 | `Bayes_Disc99` | 0.9539 | 0.031854 | 0.3773 | — |
| `NVDA` | 5,844 | `ERM` | 0.9476 | 0.031067 | 0.3566 | 6.79 (all 4) |
| `NVDA` | 5,844 | `OGD_lr1` | **0.8999** | **0.025763** | 0.2648 | — |
| `NVDA` | 5,844 | `Bayes_Quant100` | 0.9552 | 0.031965 | 0.3760 | — |
| `NVDA` | 5,844 | `Bayes_Disc99` | 0.9576 | 0.029586 | 0.3590 | — |

**Key Finding:** `DiscountedBayesian(discount=0.99)` over-covers (`95.4%–95.8%`) and incurs higher pinball loss than `OGD_lr1` on both `AMD` and `NVDA`.
