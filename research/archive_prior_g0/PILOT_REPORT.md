# PILOT_REPORT.md — Minimum Decisive Experiment

**Objective:** Test whether Adaptive-Discount Bayesian Model Averaging (`BMA_DiscBayes` over $\rho \in \{0.90, 0.95, 0.99, 0.999\}$) improves pinball loss and `90%` coverage calibration over fixed `DiscountedBayesian(0.99)` and `ACI(gamma=0.05)` / `OGD_lr1`.

| Benchmark | $T$ | Method | Coverage (Target `0.90`) | Mean Pinball Loss | Mean Width |
|---|---:|---|---:|---:|---:|
| `AMD` | 9,434 | `OGD_lr1` | **0.8999** | **0.028252** | 0.2831 |
| `AMD` | 9,434 | `ACI_g0.05` | 0.8972 | 0.028481 | 0.2905 |
| `AMD` | 9,434 | `Bayes_Disc99` | 0.9539 | 0.031854 | 0.3773 |
| `AMD` | 9,434 | `BMA_DiscBayes` | 0.8894 | 0.029016 | 0.2675 |
| `NVDA` | 5,844 | `OGD_lr1` | **0.8999** | **0.025763** | 0.2648 |
| `NVDA` | 5,844 | `ACI_g0.05` | 0.8970 | 0.025852 | 0.2727 |
| `NVDA` | 5,844 | `Bayes_Disc99` | 0.9576 | 0.029586 | 0.3590 |
| `NVDA` | 5,844 | `BMA_DiscBayes` | 0.9122 | 0.027073 | 0.2820 |
| `Synthetic_AbruptSwitch` | 4,000 | `OGD_lr1` | 0.8938 | 0.021616 | 0.4835 |
| `Synthetic_AbruptSwitch` | 4,000 | `ACI_g0.05` | **0.8962** | **0.019863** | 0.4778 |
| `Synthetic_AbruptSwitch` | 4,000 | `Bayes_Disc99` | 0.9310 | 0.025495 | 0.5501 |
| `Synthetic_AbruptSwitch` | 4,000 | `BMA_DiscBayes` | 0.8720 | 0.024353 | 0.4770 |

**Conclusion:** `BMA_DiscBayes` consistently outperforms fixed `Bayes_Disc99` (`-8.9%` pinball on `AMD`, `-8.5%` on `NVDA`, `-4.5%` on `Synthetic_AbruptSwitch`) and fixes its `95%+` over-coverage, **but** still trails direct quantile-tracking `ACI`/`OGD` due to histogram discretization/smoothing overhead.
