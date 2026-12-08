# Reproducibility & Provenance Guide (`G0–G12`)

Last updated: 2026-12-08

## 1. Environment & Pinned Dependencies
- **Upstream Codebase:** `Sahel13/particle-pomdp` pinned at commit `f700fc759eb805f7dacefe5363a804ef1d2d4df3` (`external/particle-pomdp/`).
- **Local Verification:** Windows Python `3.12.3`, `numpy`, `scipy`, `matplotlib`, `pytest 8.2.2`.
- **Cloud Training/Eval:** Kaggle Tesla T4 GPU (`qucthai` & `khnhduyhua`), JAX GPU backend (`--no-deps` install of `particle-pomdp` with pinned `f700fc7`).

## 2. G12 Provenance & Defect Verification (`D1–D8`)

| Kernel Slug | Local Source & Metadata | Downloaded Output & Log | Defects Verified |
|---|---|---|---|
| `qucthai/p3o-g12-ld2d` | [run.py](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_ld2d/run.py), [kernel-metadata.json](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_ld2d/kernel-metadata.json) | [p3o_g12_ld2d_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_ld2d/p3o_g12_ld2d_results.json), [p3o-g12-ld2d.log](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_ld2d/p3o-g12-ld2d.log) | `D2` (`Abl_no_deadzone`), `D3` (exact `Oracle`), `D4` (product-1D-$t$), `D8` (`B7_wolf_pred`) |
| `qucthai/p3o-g12-tri-g9` | [run.py](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_tri_g9/run.py), [kernel-metadata.json](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_tri_g9/kernel-metadata.json) | [p3o_g12_tri_g9_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json), [p3o-g12-tri-g9.log](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_tri_g9/p3o-g12-tri-g9.log) | `D2–D5`, `D8`, `G9 Protocol A` + `B0/B1/B2 Protocol B` |
| `qucthai/p3o-g12-g9-m2` | [run.py](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_g9_m2/run.py), [kernel-metadata.json](file:///d:/Hoc-Bayesian/DOAN/kaggle/p3o_g12_g9_m2/kernel-metadata.json) | [p3o_g12_g9_m2_results.json](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_g9_m2/p3o_g12_g9_m2_results.json), [p3o-g12-g9-m2.log](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_g12_g9_m2/p3o-g12-g9-m2.log) | `D1` (`smc_m2_stateful` Protocol B 3 seeds) |

## 3. Step-by-Step Reproduction
1. **Unit Tests (Local CPU):**
   ```bash
   python -m pytest tests/test_asg_filter.py
   ```
   Verifies `6` deterministic invariants: clean deadzone exact Bayes, algebraic equivalence to scalar covariance inflation $R_t(s)=R(s)/\alpha_t$, bounds + asymmetric recovery, causality, product-1D Student-$t$ log-density (`D4`), and predictive-NIS vs min-residual divergence (`D8`).
2. **Pre-Registered Statistical Analysis (Local CPU, from downloaded JSONs):**
   ```bash
   python src/g12_stats.py
   ```
   Generates [g12_stats_summary.json](file:///d:/Hoc-Bayesian/DOAN/outputs/g12_stats_summary.json) with 5% clean non-inferiority tests (return & RMSE), post-JIT runtime overhead (`seeds 1..9`), G9 Protocol B deltas (`3` seeds), and **88-test Holm-Bonferroni** corrections per environment (`8 conditions × 11 non-Oracle comparators`).
3. **Visual Comparison Demo (Local CPU):**
   ```bash
   python src/demo_visual_comparison.py
   ```
   Produces clean vs corrupted (`outlier_20pct`, `scale_mismatch_3x`, `unseen_skewed_burst_t5_12`) trajectory/belief/$\alpha_t$ comparison plots between `B0_standard_bayes` and `M2_asg_nis_dz`.
4. **Full Kaggle T4 Re-Execution (Optional):**
   ```bash
   kaggle kernels push -p kaggle/p3o_g12_ld2d
   kaggle kernels push -p kaggle/p3o_g12_tri_g9
   ```
