# Pre-Registered CPU Pilot Protocol: `M3_epistemic_comp` (Proposition 6)

**Status:** EXECUTED -> **`NO-GO` (Preserve Locked `M2_asg_nis_dz`; Do Not Run GPU)**  
**Date:** 2026-12-08  
**Results Artifact:** [`results/m3_cpu_pilot_results.json`](../../results/m3_cpu_pilot_results.json)  
**Preservation Rule:** `M2_asg_nis_dz` and all `G0–G12` results remain untouched. This pilot tests whether Proposition 6's epistemic-compensated scale estimator ($\hat{c}_t^2$) provides a genuine scientific improvement over `M2_asg_nis_dz`, `B4_iae_scale`, and `B8_nis_iae_simple` on **independent synthetic regimes never used in G0–G12**.

## 1. Hypotheses
- **H_M3_pos:** Compensating epistemic dilution via $\hat{c}_t^2 = 1 + (z_t^2 - 1)/\max(\bar{\rho}_t, \rho_{\min})$ (`rho_min = 0.25` to cap variance amplification at $\le 16\times$) improves belief RMSE and 90% posterior calibration under persistent scale mismatch (`scale_2.5x`, `scale_5x`, `step_shift_1x_to_3.5x`) compared to `M2_asg_nis_dz`.
- **H_M3_neg (Falsification / Failure Mode):** Because $\operatorname{Var}(\hat{c}_t^2) = \operatorname{Var}(z_t^2)/\bar{\rho}_t^2$ and clamping $\operatorname{clip}(\hat{c}_t^2, 1, 25)$ induces upward Jensen bias on clean data, `M3` will inflate clean false-trigger rates and risk violating the `5%` clean non-inferiority margin relative to `B0` when state dispersion is high ($\bar{\rho}_t$ small).

## 2. Independent Candidate (`M3_epistemic_comp`)
Identical to `M2_asg_nis_dz` (`tau_fast=3.0`, `tau_slow=1.8`, `gamma_up=0.20`, `gamma_down=0.50`, `c_cap=25.0`, `alpha_min=0.05`, unscaled `log_det`), except the slow tracker updates on $\operatorname{clip}(\hat{c}_t^2, 1.0, C)$ instead of $\operatorname{clip}(z_t^2, 1.0, C)$, with $\hat{c}_t^2 = 1 + (z_t^2 - 1)/\max(\bar{\rho}_t, 0.25)$.

## 3. Independent Test Benchmark (Distinct from G0–G12 Regimes)
- **System:** 2D Heteroscedastic Nonlinear Active-Sensing SSM ($T=40$ steps, $M=64$ particles, `20` independent seeds `100..119`) with nonlinear observation $\mu(s) = [s_x + 0.3\sin(s_y),\, s_y + 0.3\cos(s_x)]$ and heteroscedastic $\sigma(s) = 0.08 + 0.40|s_x - 4.0|^2$, traversing from high-dispersion dark region ($x \approx 0$, low $\bar{\rho}_t$) through the light strip ($x \approx 4$, high $\bar{\rho}_t$) and back out.
- **5 Independent Regimes (never observed in G0–G12):**
  1. `clean` ($c=1.0$)
  2. `scale_2.5x` ($c=2.5$)
  3. `scale_5x` ($c=5.0$)
  4. `step_shift_1x_to_3.5x_t15` ($c=1.0$ for $t < 15$, $c=3.5$ for $t \ge 15$)
  5. `impulse_outlier_15pct` (15% probability of $\mathcal{N}(0, 8.0^2 I)$)
- **Comparators:** `B0_standard_bayes`, `B4_iae_scale`, `B8_nis_iae_simple`, `M2_asg_nis_dz`, `M3_epistemic_comp`.
- **Metrics:** Mean Euclidean belief error, 90% empirical coverage (`cov90`), CRPS, clean false-trigger rate ($\alpha_t < 1$ on `clean`), and paired `t`-tests.

## 4. Pre-Registered GO / NO-GO Criteria for `M3` (Before Any GPU Run)
- **GO to GPU:** `M3_epistemic_comp` passes `5%` clean non-inferiority vs `B0` on Euclidean error (`p < 0.05`) AND achieves $\ge 15\%$ lower Euclidean error than `M2` on at least 2 scale-mismatch regimes (`p < 0.01`) without degrading `impulse_outlier_15pct` vs `M2`.
- **NO-GO (Stop & Preserve `M2`):** `M3` fails `5%` clean non-inferiority OR degrades `clean` / `impulse_outlier_15pct` significantly vs `M2`, confirming Proposition 6's variance-explosion / clamping-bias failure mode.

## 5. Observed CPU Pilot Results (`20` Seeds `100..119`) & Decision
- `clean` Euclidean error (`5%` margin `= 0.0125`): `B0 = 0.251`, `M2 = 0.249` (`trigger=0.08`), `M3 = 0.257` (`trigger=0.10`, `M3-B0 = +0.0066`, **`p_ni = 0.298` FAIL**).
- `scale_2.5x`: `M2 = 0.848` vs `M3 = 0.823` (`-2.97%`, `p = 0.0686` — fails $\ge 15\%$ target).
- `scale_5x`: `M2 = 1.266` vs `M3 = 1.260` (`-0.48%`, `p = 0.511`).
- `step_shift_1x_to_3.5x_t15`: `M2 = 0.444` vs `M3 = 0.431` (`-2.87%`, `p = 0.415`).
- `impulse_outlier_15pct`: `M2 = 0.435` vs `M3 = 0.427` (`-1.81%`, `p = 0.518`).
- **Gate Verdict:** **`NO-GO`** — `M3` fails `5%` clean NI and yields negligible scale-mismatch gains (`<3%`), confirming Proposition 6's clamping-bias and $\bar{\rho}_t^{-2}$ variance failure mode. `M2_asg_nis_dz` and `G0–G12` remain preserved; no GPU run triggered.
