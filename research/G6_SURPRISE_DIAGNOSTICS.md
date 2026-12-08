# G6 — Predictive Surprise Diagnostic Benchmark

Last updated: 2026-12-08  
Artifacts:
- [g5_g6_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g5_g6_diagnostics/g5_g6_results.json)
- [g5_g6_diagnostics.py](file:///d:/Hoc-Bayesian/DOAN/src/g5_g6_diagnostics.py)
- Figure: [g6_surprise_auroc_frr.png](file:///d:/Hoc-Bayesian/DOAN/research/figures/g6_surprise_auroc_frr.png)

## 1. Benchmark Setup (Strictly Causal Pre-Assimilation Belief)
All diagnostic signals (except `r_post`, the non-causal posterior residual used in `ASG v1`) are computed strictly from the **propagated predictive particle cloud $\tilde{s}_t^{(i)}$ BEFORE assimilating $y_t$**. Ground-truth simulator labels (`is_corrupt`, `informative = |x - 5| < 0.6`) are used **only** for diagnostic evaluation, never as algorithm inputs.
- **Scale:** `120` episodes × `30` steps = `3,600` steps per benchmark across 5 regimes: `clean`, `outlier_15pct`, `scale_mismatch_3x`, `student_t_df2.5`, and `abrupt_switch` (`t=1..10` clean, `t=11..20` 3× scale, `t=21..30` clean).
- **Thresholds:** Calibrated at the 95th percentile of `clean_ordinary` steps (`FPR = 0.050`).

## 2. Results Across Benchmarks

### 2.1 `LightDark2D Active` (Heteroscedastic + High-Precision Light Strip $x \approx 5$)
| Signal | AUROC | AUPRC | FPR (`clean_ord`) | **FRR (`clean_inf` $x\approx 5$)** | Detect Delay (steps) | Recovery (steps) |
|---|---|---|---|---|---|---|
| `ess_drop` | `0.672` | `0.620` | `0.050` | **`0.254` (25.4%!)** | `1.54` | `0.00` |
| `r_post` (`ASG v1`) | `0.758` | `0.718` | `0.050` | `0.054` | `2.17` | `0.54` |
| `pred_nll` | `0.780` | `0.730` | `0.050` | **`0.018` (1.8%)** | `2.46` | **`0.00`** |
| `pred_min_r` | `0.784` | `0.734` | `0.050` | `0.049` | `2.54` | `0.58` |
| `pred_tail_score` | `0.784` | `0.731` | `0.050` | `0.049` | `2.54` | `0.58` |
| `ema_scale` | `0.817` | `0.720` | `0.050` | `0.089` | `3.29` | `3.62` |
| `combined_score` | **`0.821`** | **`0.738`** | `0.050` | `0.071` | `2.83` | `2.88` |

### 2.2 `Synthetic Hetero SSM` & `Triangulation Nonlinear`
| Signal | Synth AUROC | Synth AUPRC | Synth Delay / Recov | Triang AUROC | Triang AUPRC | Triang Delay / Recov |
|---|---|---|---|---|---|---|
| `ess_drop` | **`0.559`** | `0.526` | `0.50 / 0.00` | `0.807` | `0.726` | `0.79 / 0.04` |
| `r_post` (`ASG v1`) | `0.746` | `0.724` | `0.17 / 0.00` | `0.826` | `0.785` | `1.00 / 0.04` |
| `pred_nll` | `0.813` | **`0.775`** | `0.25 / 0.00` | `0.831` | `0.790` | `0.83 / 0.04` |
| `pred_min_r` | `0.787` | `0.764` | `0.25 / 0.00` | `0.826` | `0.784` | `1.33 / 0.04` |
| `ema_scale` | `0.815` | `0.747` | `0.54 / 7.71` | `0.911` | `0.863` | `1.17 / 8.71` |
| `combined_score` | **`0.819`** | `0.761` | `0.25 / 5.92` | **`0.922`** | **`0.882`** | `1.00 / 6.12` |

- **Computational Overhead:** Computing all 6 signals together took `0.437–0.511 ms/step` on Local CPU (`n_particles=64`).

## 3. G6 Gate Decision: Proceed to ASG v2 (`GO`)
1. **`ess_drop` is disqualified** both by poor AUROC on heteroscedastic `Synthetic SSM` (`0.559`) and by **`25.4%` false rejection rate on clean informative light-strip observations (`x ≈ 5`)** in `LightDark2D`.
2. **Causal predictive signals (`pred_nll`, `pred_min_r`)** separate corruption from informative light-strip observations cleanly (`FRR_inf = 1.8% – 4.9%`, `AUROC = 0.780 – 0.831`, `0.00 – 0.58` recovery steps).
3. **Critical Design Constraint for G7 (`ASG v2`):** Combining `pred_min_r` with a symmetric slow `ema_scale` (`gamma=0.15`) raises AUROC to `0.821 – 0.922`, **but introduces a `2.88 – 8.71` step recovery lag**. Therefore, `ASG v2` must include an **asymmetric fast recovery** rule (decaying `ema_scale` faster when `pred_min_r` returns to normal) so it recovers rapidly after burst corruptions!
