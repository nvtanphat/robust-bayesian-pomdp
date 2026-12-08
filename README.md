# Robust Bayesian Active Perception in Continuous SMC-POMDPs

A reproducible local research codebase for **Epistemic-Normalized Deadzone-Gated Covariance Scaling (`M2_asg_nis_dz`)** in continuous Sequential Monte Carlo POMDPs (`P3O`), evaluated across clean and misspecified observation regimes (`LightDark2D` and `Triangulation`).

**Single Source of Truth:** All research documentation, literature audits, experimental protocols, and gate reports reside in [`research/`](research/audits/STATE.md).

## Key Highlights
- **Locked Method (`M2_asg_nis_dz`):** Causal scalar observation covariance inflation $R_t(s) = R(s)/\alpha_t$ driven by Law-of-Total-Variance Normalized Innovation Squared ($z_t^2$), a clean deadzone ($\tau_{\text{slow}}=1.8$), a fast shock gate ($\tau_{\text{fast}}=3.0$), asymmetric EMA recovery ($\gamma_{\text{up}}=0.20, \gamma_{\text{down}}=0.50$), and unscaled $\ell_{\text{det}}(s)$.
- **Pre-Registered Validation (`10` Seeds × `8` Conditions × `13` Filters):**
  - Passes `5%` clean non-inferiority on both return and Euclidean belief error in `LightDark2D` (`p = 0.00875`, `2.13e-10`) and `Triangulation` (`p = 2.52e-11`, `6.14e-10`).
  - Pre-registered **88-test Holm-Bonferroni** evaluation (`8` conditions × `11` non-Oracle comparators) with full reporting of both positive results and regime trade-offs (`B4`/`B8`, `B2`, `B0`, and `G9 Protocol B`).

## Repository Layout
```text
├── configs/                 # Locked method & research YAML configurations
├── src/
│   ├── filters/             # M2_asg_nis_dz & B8_nis_iae_simple reference filters
│   ├── evaluation/          # Statistical validation (G12 Holm-Bonferroni) & calibration
│   └── utils/               # Portable relative paths, NIS, Euclidean error, Holm helpers
├── demo/                    # Local CPU visual comparison (Standard Bayes vs M2)
├── tests/                   # Deterministic unit tests (7/7 passing)
├── kaggle/                  # Standalone JAX experiment scripts & metadata (G1–G12)
├── results/                 # Preserved G1–G12 raw JSON outputs, logs & demo figures
├── research/
│   ├── literature/          # 54-paper CSV/BibTeX audit, prior-art & gap verification
│   ├── methodology/         # Mathematical derivation, reproducibility, thesis & manuscript
│   ├── protocols/           # Pre-registered G11/G12 protocols
│   └── audits/              # Gate reports (G5–G12), GO/NO-GO, STATE, DECISION_LOG
├── external/                # Pinned upstream particle-pomdp (commit f700fc7)
└── archive/                 # Retired pre-G0 code/docs & helper scripts
```

## Quick Start (Local Execution)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run unit tests:**
   ```bash
   python -m pytest tests/test_asg_filter.py
   ```
3. **Recompute pre-registered G12 statistics from preserved results:**
   ```bash
   python -m src.evaluation.g12_stats
   ```
   Outputs [`results/g12_stats_summary.json`](results/g12_stats_summary.json).
4. **Run local CPU visual comparison demo (`B0` vs `M2_asg_nis_dz`):**
   ```bash
   python -m demo.visual_comparison
   ```
   Generates [`results/demo/standard_bayes_vs_m2_demo.png`](results/demo/standard_bayes_vs_m2_demo.png).

See [Reproducibility Guide](research/methodology/REPRODUCIBILITY.md) and [File Migration Map](FILE_MIGRATION_MAP.md) for full details.
