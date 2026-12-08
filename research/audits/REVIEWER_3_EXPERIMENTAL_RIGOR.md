# Reviewer 3 — Experimental Methodology Expert

- **Role:** Independent Experimental Design, Statistical Validity & Reproducibility Reviewer
- **Confidence:** `5 / 5` (directly inspected `kaggle/p3o_g12_ld2d/run.py`, `kaggle/p3o_g12_tri_g9/run.py`, `src/evaluation/g12_stats.py`, `src/evaluation/g11_calibration.py`, `src/evaluation/g8_calibration.py`, `src/evaluation/g5_g6_diagnostics.py`, `results/g12_stats_summary.json`, `results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json`, `results/p3o_g11_ld2d/p3o_g11_ld2d_results.json`, `archive/scratch/ps_gb_smc_cpu_pilot.py`, and `results/ps_gb_smc_filtering_benchmark.json`).
- **Overall Recommendation:** **Major Revision Required for Coursework; Reject (NO-GO) for International Publication Without Independent Held-Out Validation.**

---

## 1. Summary

The experimental suite encompasses `G0–G12` GPU/CPU experiments on `P3O` (`LightDark2D`, `Triangulation`), a synthetic 2D calibration SSM (`G8`/`G11`), and three CPU pilot evaluations (`M3`, `M4`, `PS-GB-SMC`). Statistical testing in `G12` (`g12_stats.py`) reports `88`-test Holm-Bonferroni comparisons across `10` seeds and `5%` clean non-inferiority tests. Direct inspection of source scripts and raw JSON outputs confirms high engineering reproducibility, **zero evidence of the `PS-GB-SMC` weight bug inside `G5–G12`**, and honest logging of negative results—but exposes **critical methodological validity flaws** in development-test leakage, extreme-outlier statistical distortion (`Triangulation seed=4`), underpowered retraining (`n=3`), and disabled sensitivity checks.

---

## 2. Audit of Specific Code & Bug Propagation

**Did the probability-weight-vs-log-weight bug (`exp(w)`) discovered in `ps_gb_smc_cpu_pilot.py` occur in `G0–G12` or other benchmarks?**
- **Verified Clean in `G8`, `G11`, `G12`, `M3`, `M4`:**
  - `kaggle/p3o_g12_ld2d/run.py` (lines 157–200, 238–241) and `kaggle/p3o_g12_tri_g9/run.py` (lines 164–207, 245–248, 418–435) work entirely in log-space (`lw`) and reset `res.log_weights` on systematic resampling before computing `w = exp(lw - logsumexp(lw))`.
  - `src/evaluation/g11_calibration.py` (lines 31–36, 131–133) directly accepts `w` returned by `m2_asg_nis_dz_step` / `b8_nis_iae_simple_step` into `w_map[f]` and passes uniform `-log(M)` after resampling.
  - `archive/scratch/ps_gb_smc_filtering_benchmark.py` fixed both the `M2`/`B8` weight bug and the `128`-vs-`512` particle-budget disparity.
- **Residual Implementation Concern:** `G12` `particle_sensitivity` (`for m_parts in (16, 32, 64, 128)`) was disabled (`if False:`) in both `kaggle/p3o_g12_ld2d/run.py:347` and `kaggle/p3o_g12_tri_g9/run.py:385` (only `G11` ran `108` sensitivity rows on `LD2D` at `n_seeds=3` or `9`? Wait: `108 = 3 seeds * 4 M * 3 conds * 3 filters`, not all 10 seeds!).

---

## 3. Experimental Validity Audit

### Major Weaknesses (Directly Verified from Artifacts)

1. **Hyperparameter Development–Test Leakage (`G7 -> G10 -> G12`):**
   - Look at [G7_METHOD_VALIDATION.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/G7_METHOD_VALIDATION.md) line 50: `M2_asg_nis` failed the `5%` clean target on `LightDark2D` (`-12.01` vs `-11.02`, `-8.9%`) across `seeds 0..2`, so **`tau_slow = 1.8` was specifically introduced to pass `5%` clean non-inferiority on `LightDark2D`!**
   - Yet `G12` (`G12_PROTOCOL.md`, `g12_stats.py`) tests the exact same `5%` clean non-inferiority hypothesis on `LightDark2D` across `seeds 0..9`—which **reuses the development environment, the tuning conditions (`clean`, `outlier_20pct`, `student_t_df2.5`, `scale_mismatch_3x`), AND seeds `0..2` / `0..4`**! Under strict ML evaluation rules, `G12` clean non-inferiority is **not** an independent held-out confirmation.
2. **Severe Statistical Distortion from `Triangulation seed=4` (`-5914.36`) in `g12_stats.py`:**
   - Directly verified in [p3o_g12_tri_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json): `9` of `10` `Triangulation` seeds (`0..3, 5..9`) achieve clean `B0` returns between `-60.93` and `-167.56`, whereas `seed=4` diverged during `P3O` training to **`-5914.36`** (`B0`) / **`-5912.99`** (`M2`).
   - Because `g12_stats.py` runs **parametric paired `t`-tests** (`ttest_1samp` / `ttest_rel`) and computes `margin = 0.05 * |mean(B0)|`, this single `100x`-outlier seed inflates `|mean(B0)|` from `~79` to **`666.21`**, inflating the `5%` non-inferiority margin to **`33.31`** (roughly **half** of a converged episode's total return!) and violating Gaussian assumptions of `t`-CIs across `n=10` seeds on corrupted `Triangulation` regimes. (Even though `M2` genuinely improves `10/10` seeds on `Triangulation clean`, the parametric summary in `g12_stats_summary.json` is distorted.)
3. **`M2_asg_nis_dz` Does Not Win Most Pairwise Comparisons in `G12` (`88`-Test Holm):**
   - Verified directly from `g12_stats_summary.json`:
     - On `LightDark2D`, `M2` suffers **statistically significant Holm losses (`p_holm < 0.05`) on 6 of 8 conditions**: `clean` (`B5 -11.48` vs `M2 -11.83`), `outlier_20pct` (`B0 -12.36`, `B5 -12.27`, `Abl_dz_only -13.07` vs `M2 -13.44`), `student_t_df2.5` & `df3` (`B2 -12.64/-12.54`, `B7_wolf_pred -13.74/-12.97`, `Abl_no_dz -13.71/-13.21`), and `scale_3x/4x/gradual_drift` (`B4`, `B8`, `Abl_no_dz` all beat `M2` at `p_holm <= 0.0004`).
     - On `Triangulation`, `M2` loses significantly to `Abl_no_deadzone` across `5` of `8` conditions (`clean -656.60 vs -660.97`, `outlier_20pct`, `student_t`, `scale_3x`, `drift`) and to `B1_fixed_tempered` (`-646.50` clean, `-648.33` drift).
4. **Underpowered & Confounded Policy Retraining (`G9 Protocol B`, `n = 3` seeds):**
   - Originally scoped for both environments / `10` seeds (`D1`), only `3` seeds (`0..2`) on `LightDark2D` were run. In `seed=0`, `B0_standard_bayes` itself collapsed to `strip_visit = 0.009` (`seed=1: 0.208`, `seed=2: 0.312`), making the headline `"-49.17% light-strip visits"` statistic underpowered and bimodal. Even ignoring `seed=0`, `M2` still degraded clean return by `8.38%` (`-11.52` vs `-10.63`).
5. **Narrow Domain & Particle-Budget Scope:**
   - Only `2` simple `2D/4D` POMDP toy environments at a single particle count (`M = 32` in `G12`) plus `1` synthetic `2D` SSM (`G11`, `M = 128`). Notice at `M = 32`, `B5_ess_tempering` beats `B0` on `LD2D clean` (`-11.48` vs `-11.57`) and `B1` beats `B0` on `Triangulation clean` (`-646.50` vs `-666.21`), demonstrating that `M = 32` standard Bayes is already slightly particle-impoverished, partially aiding tempered filters even on clean data!

---

## 4. What Experiments Support vs. Do NOT Support

| Conclusion | Supported by Current Evidence? | Exact Scope / Caveat |
|---|---|---|
| `ESS` is blind to uniform likelihood shifts & global scale mismatch (`H1`) | **YES** | Proved in Prop. 2 & demonstrated in `G5` (`r = -0.072` overall, `0.003` per-step) and `G11`. |
| `M2` improves over `B0_standard_bayes` under `scale_3x/4x`, `student_t`, `burst`, `drift` under a frozen `B0` policy | **YES** | Consistent across `10` paired seeds in `LD2D` (`p_holm <= 1e-5`) and `Triangulation` (except `skewed_burst` `p_holm=0.0723`). |
| `M2` preserves clean active perception & `clean` non-inferiority universally | **NO** | Fails under policy retraining (`G9 Protocol B`, `-8.4%` return, `-49%` strip visits); `G12` clean NI reuses `G7` tuning seeds/env; `M2` loses to `B0` on `LD2D outlier_20pct` (`p_holm=0.0471`). |
| `M2` is calibrated (`90%` coverage) under misspecification | **NO** | `G11` `cov90` drops to `0.578` (`scale_3x`) and `0.504` (`scale_4x`) vs nominal `0.90`. |
| `M2` outperforms prior art (`RAUKF`, `MAPF`, `EMU-AMCPF`, exact `WoLF`) | **NO** | Never tested against upstream `RAUKF`, `MAPF`, or `EMU-AMCPF`; beats `B8` on `LD2D clean` & `M2 > PS-GB-SMC` on `512`-particle filtering `RMSE`/`CRPS`. |

---

## 5. Strengths & Minor Weaknesses

- **Strengths:** Shared `1024`-trajectory paired rollouts per seed; post-JIT runtime overhead cleanly measured on `seeds 1..9` (`-0.06%` / `+0.12%`); `D1–D8` defect tracking resolved `D3`/`D4`/`D5` cleanly; `PS-GB-SMC` equal-`512`-particle benchmark fixed the earlier pilot bug and proved `M2` beats `PS-GB-SMC` on `RMSE`/`sCRPS` (`p_holm <= 0.0393` on misspecified regimes).
- **Minor Weaknesses:** `G12` `D7` states "5% clean NI" without non-parametric Wilcoxon backup for `Triangulation`; `G11` `particle_sensitivity` only logged `108` rows (`3` seeds?) while `G12` skipped it (`if False:`).

---

## 6. Questions for Authors

1. *What happens to `Triangulation` G12 `clean` non-inferiority margin, CIs, and corrupted returns if `seed=4` (`-5914`) is analyzed separately from converged seeds (`0..3, 5..9`) using non-parametric Wilcoxon signed-rank + median/IQR?* (0 GPU hours—post-processing existing JSON!)
2. *Can you run `M2_asg_nis_dz` vs `B0`–`B8` on a truly independent **unseen** POMDP or nonlinear SSM with unseen corruption profiles (zero overlap with `G4–G10` tuning) and larger particle budgets (`M = 128, 256` inside POMDP)?*
3. *Why was `PS-GB-SMC` initially run with `512` particles against `128`-particle baselines and a log-weight bug on `M2`/`B8` before the follow-up audit caught it?* (Shows why independent verification checks are essential!)

---

## 7. Rubric Scores (1–10)

| Criterion | Score | Grounded Justification |
|---|---|---|
| **Bayesian Relevance** | **6 / 10** | Good `G8/G11` Bayesian UQ metrics + equal-`512` CRPS benchmark, but `G12` POMDP eval lacks calibration metrics. |
| **Research Significance** | **6 / 10** | Solid empirical trade-off characterization on two benchmarks; negative `M3/M4/PS-GB-SMC` lessons are useful. |
| **Algorithmic Novelty** | **3 / 10** | `M2` is heuristic; `PS-GB-SMC` is `NO-GO`. |
| **Mathematical Soundness** | **7 / 10** | Core algebraic propositions hold; `g12_stats.py` parametric `t`-test on skewed `Triangulation` (`seed=4`) is statistically fragile. |
| **Experimental Rigor** | **6 / 10** | `88`-test Holm & paired rollouts are strong, offset by `G7->G12` tuning reuse, `seed=4` NI distortion, disabled `particle_sensitivity`, and `n=3` `G9`. |
| **Baseline Fairness** | **6 / 10** | `G12` includes `11` comparators + `Oracle` with fixed `D3/D4/D8`, though missing `RAUKF`/`MAPF`/`EMU-AMCPF` and `M=32` disadvantages `B0`. |
| **Reproducibility** | **8 / 10** | Clean scripts, deterministic RNG separation (`D5`), `16/16` unit tests, complete raw JSONs. |
| **Publication Readiness** | **4 / 10** | Needs completely separate held-out evaluation domain + non-parametric `Triangulation` stats + upstream prior-art baselines before manuscript drafting. |
