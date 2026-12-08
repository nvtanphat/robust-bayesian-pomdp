# Local Reproducibility & Provenance Guide (`G0–G12`)

Last updated: 2026-12-08

## 1. Environment & Pinned Dependencies
- **Upstream Codebase:** `Sahel13/particle-pomdp` pinned at commit `f700fc759eb805f7dacefe5363a804ef1d2d4df3` (`external/particle-pomdp/`).
- **Local Python Environment:** Python `>=3.10` (verified on `3.12.3`), `numpy`, `scipy`, `pyyaml`, `matplotlib`, `pytest` (see [requirements.txt](../../requirements.txt) and [pyproject.toml](../../pyproject.toml)).
- **Locked Configuration:** [configs/default.yaml](../../configs/default.yaml).

## 2. Local Verification Workflow

1. **Deterministic Unit Tests (CPU):**
   ```bash
   python -m pytest tests/test_asg_filter.py
   ```
   Verifies `7` invariants: clean deadzone exact Bayes, algebraic equivalence to scalar covariance inflation $R_t(s)=R(s)/\alpha_t$, bounds + asymmetric recovery, causality, product-1D Student-$t$ log-density (`D4`), predictive-NIS vs min-residual divergence (`D8`), and config/Euclidean error helpers.

2. **Pre-Registered Statistical Analysis (CPU, from archived JSON outputs):**
   ```bash
   python -m src.evaluation.g12_stats
   ```
   Reads [`results/p3o_g12_ld2d/p3o_g12_ld2d_results.json`](../../results/p3o_g12_ld2d/p3o_g12_ld2d_results.json) and [`results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json`](../../results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json), and writes [`results/g12_stats_summary.json`](../../results/g12_stats_summary.json) with:
   - `5%` clean non-inferiority tests (return & mean Euclidean belief error)
   - Post-JIT runtime overhead (`seeds 1..9`)
   - `G9 Protocol B` (`3` seeds) deltas
   - **88-test Holm-Bonferroni** corrections per environment (`8` conditions × `11` non-Oracle comparators)

3. **Diagnostic & Calibration Scripts (CPU):**
   ```bash
   python -m src.evaluation.g5_g6_diagnostics
   python -m src.evaluation.g8_calibration
   python -m src.evaluation.g11_calibration
   ```

4. **Visual Comparison Demo (CPU):**
   ```bash
   python -m demo.visual_comparison
   ```
   Produces [`results/demo/standard_bayes_vs_m2_demo.png`](../../results/demo/standard_bayes_vs_m2_demo.png) comparing `B0_standard_bayes` vs `M2_asg_nis_dz` across `clean`, `outlier_20pct`, `scale_mismatch_3x`, and `unseen_skewed_burst_t5_12`.

5. **Standalone Full JAX Experiment Scripts (Optional Local GPU):**
   Full `P3O` training and 10-seed rollout scripts are preserved in `kaggle/p3o_g12_ld2d/run.py`, `kaggle/p3o_g12_tri_g9/run.py`, and `kaggle/p3o_g12_g9_m2/run.py` and can be executed directly in a local JAX GPU environment with `external/particle-pomdp` installed.

## 3. G12 Artifact Manifest (`D1–D8`)

| Experiment Split | Script | Preserved Output & Log | Defects Verified |
|---|---|---|---|
| `LightDark2D` (`10` seeds) | [run.py](../../kaggle/p3o_g12_ld2d/run.py) | [p3o_g12_ld2d_results.json](../../results/p3o_g12_ld2d/p3o_g12_ld2d_results.json), [log](../../results/p3o_g12_ld2d/p3o-g12-ld2d.log) | `D2`, `D3`, `D4`, `D8` |
| `Triangulation` (`10` seeds) + `G9` | [run.py](../../kaggle/p3o_g12_tri_g9/run.py) | [p3o_g12_tri_g9_results.json](../../results/p3o_g12_tri_g9/p3o_g12_tri_g9_results.json), [log](../../results/p3o_g12_tri_g9/p3o-g12-tri-g9.log) | `D2–D5`, `D8`, `G9` |
| `G9 Protocol B` stateful `M2` (`3` seeds) | [run.py](../../kaggle/p3o_g12_g9_m2/run.py) | [p3o_g12_g9_m2_results.json](../../results/p3o_g12_g9_m2/p3o_g12_g9_m2_results.json), [log](../../results/p3o_g12_g9_m2/p3o-g12-g9-m2.log) | `D1` |
