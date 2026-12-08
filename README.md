# Misspecification-Robust Active Perception in Continuous SMC-POMDPs

**Single Source of Truth:** All research documentation, literature audits, protocols, and gate reports reside in [`research/`](file:///d:/Hoc-Bayesian/DOAN/research/audits/STATE.md).  
**Locked Method:** `M2_asg_nis_dz` — Epistemic-Normalized Deadzone-Gated Covariance Scaling ($\tau_{\text{fast}}=3.0, \tau_{\text{slow}}=1.8, \gamma_{\text{up}}=0.20, \gamma_{\text{down}}=0.50, c_{\text{cap}}=25.0, \alpha_{\min}=0.05$, unscaled $\ell_{\text{det}}$).

## Repository Structure
- `configs/` — Locked hyperparameters ([default.yaml](file:///d:/Hoc-Bayesian/DOAN/configs/default.yaml)) and research configuration ([research_config.yaml](file:///d:/Hoc-Bayesian/DOAN/configs/research_config.yaml)).
- `src/` — Clean modular implementation:
  - `src/filters/` — [asg_filter.py](file:///d:/Hoc-Bayesian/DOAN/src/filters/asg_filter.py) (`M2_asg_nis_dz` & `B8_nis_iae_simple`).
  - `src/evaluation/` — [g12_stats.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g12_stats.py) (pre-registered 88-test Holm-Bonferroni & non-inferiority), [g5_g6_diagnostics.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g5_g6_diagnostics.py), [g8_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g8_calibration.py), [g11_calibration.py](file:///d:/Hoc-Bayesian/DOAN/src/evaluation/g11_calibration.py).
  - `src/utils/` — [paths.py](file:///d:/Hoc-Bayesian/DOAN/src/utils/paths.py), [metrics.py](file:///d:/Hoc-Bayesian/DOAN/src/utils/metrics.py) (`compute_nis`, `mean_euclidean_error`, `holm_bonferroni`).
- `demo/` — Visual comparison script [visual_comparison.py](file:///d:/Hoc-Bayesian/DOAN/demo/visual_comparison.py) (`B0` vs `M2_asg_nis_dz`).
- `tests/` — Unit tests [test_asg_filter.py](file:///d:/Hoc-Bayesian/DOAN/tests/test_asg_filter.py).
- `kaggle/` — Exact Kaggle T4 scripts and `kernel-metadata.json` for `G1–G12` (`p3o_g12_ld2d`, `p3o_g12_tri_g9`, `p3o_g12_g9_m2`).
- `results/` — Raw JSON outputs, Kaggle logs, `g12_stats_summary.json`, and `demo/` plot.
- `research/` — Organized single source of truth:
  - `research/literature/` — [LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/research/literature/LITERATURE_REVIEW.csv) (`54 × 21`), [LITERATURE_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/research/literature/LITERATURE_REVIEW.md), [REFERENCES.bib](file:///d:/Hoc-Bayesian/DOAN/research/literature/REFERENCES.bib), [PRIOR_ART_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/literature/PRIOR_ART_AUDIT.md), [RESEARCH_GAP_VERIFICATION.md](file:///d:/Hoc-Bayesian/DOAN/research/literature/RESEARCH_GAP_VERIFICATION.md)
  - `research/methodology/` — [MATHEMATICAL_DERIVATION.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/MATHEMATICAL_DERIVATION.md), [REPRODUCIBILITY.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/REPRODUCIBILITY.md), [THESIS_REPORT_VI.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/THESIS_REPORT_VI.md), [MANUSCRIPT_DRAFT.md](file:///d:/Hoc-Bayesian/DOAN/research/methodology/MANUSCRIPT_DRAFT.md)
  - `research/protocols/` — [G11_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/protocols/G11_PROTOCOL.md), [G12_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/protocols/G12_PROTOCOL.md)
  - `research/audits/` — [STATE.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/STATE.md), [DECISION_LOG.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/DECISION_LOG.md), [FINAL_SCIENTIFIC_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/FINAL_SCIENTIFIC_AUDIT.md), [GO_NO_GO_REPORT.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/GO_NO_GO_REPORT.md), [FINAL_CONTRIBUTIONS.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/FINAL_CONTRIBUTIONS.md), [G12_FINAL_VALIDATION.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/G12_FINAL_VALIDATION.md)
- `external/` — Pinned `Sahel13/particle-pomdp` (`f700fc759eb805f7dacefe5363a804ef1d2d4df3`).
- `archive/` — Retired pre-G0 code/docs and helper scripts (see [FILE_MIGRATION_MAP.md](file:///d:/Hoc-Bayesian/DOAN/FILE_MIGRATION_MAP.md)).

## Quick Start (Local CPU)
```bash
python -m pytest tests/test_asg_filter.py
python -m src.evaluation.g12_stats
python -m demo.visual_comparison
```
