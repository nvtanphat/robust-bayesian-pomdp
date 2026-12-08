# Misspecification-Robust Active Perception in Continuous SMC-POMDPs

**Single Source of Truth:** All research documentation, literature audits, protocols, reports, and manuscript drafts reside in [`research/`](file:///d:/Hoc-Bayesian/DOAN/research/STATE.md).  
**Locked Method:** `M2_asg_nis_dz` — Epistemic-Normalized Deadzone-Gated Covariance Scaling ($\tau_{\text{fast}}=3.0, \tau_{\text{slow}}=1.8, \gamma_{\text{up}}=0.20, \gamma_{\text{down}}=0.50, c_{\text{cap}}=25.0, \alpha_{\min}=0.05$, unscaled $\ell_{\text{det}}$).

## Repository Structure
- `src/` — Core filter implementation ([asg_filter.py](file:///d:/Hoc-Bayesian/DOAN/src/asg_filter.py)), pre-registered statistics ([g12_stats.py](file:///d:/Hoc-Bayesian/DOAN/src/g12_stats.py)), visual demo ([demo_visual_comparison.py](file:///d:/Hoc-Bayesian/DOAN/src/demo_visual_comparison.py)), and calibration scripts.
- `tests/` — Deterministic unit tests ([test_asg_filter.py](file:///d:/Hoc-Bayesian/DOAN/tests/test_asg_filter.py), `6/6` passed).
- `kaggle/` — Exact Kaggle T4 scripts and `kernel-metadata.json` for `G0–G12` (including `p3o_g12_ld2d`, `p3o_g12_tri_g9`, `p3o_g12_g9_m2`).
- `outputs/` — Raw JSON outputs and Kaggle execution logs for `G1–G12` (`p3o_g12_ld2d_results.json`, `p3o_g12_tri_g9_results.json`, `g12_stats_summary.json`).
- `external/particle-pomdp/` — Pinned upstream `Sahel13/particle-pomdp` (`f700fc759eb805f7dacefe5363a804ef1d2d4df3`).
- `research/` — Single source of truth:
  - [STATE.md](file:///d:/Hoc-Bayesian/DOAN/research/STATE.md) & [DECISION_LOG.md](file:///d:/Hoc-Bayesian/DOAN/research/DECISION_LOG.md)
  - [LITERATURE_REVIEW.md](file:///d:/Hoc-Bayesian/DOAN/research/LITERATURE_REVIEW.md), [LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/research/LITERATURE_REVIEW.csv) (`54` papers × `21` cols), [REFERENCES.bib](file:///d:/Hoc-Bayesian/DOAN/research/REFERENCES.bib)
  - [PRIOR_ART_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/PRIOR_ART_AUDIT.md) & [RESEARCH_GAP_VERIFICATION.md](file:///d:/Hoc-Bayesian/DOAN/research/RESEARCH_GAP_VERIFICATION.md)
  - [G12_PROTOCOL.md](file:///d:/Hoc-Bayesian/DOAN/research/G12_PROTOCOL.md), [G12_FINAL_VALIDATION.md](file:///d:/Hoc-Bayesian/DOAN/research/G12_FINAL_VALIDATION.md), [FINAL_SCIENTIFIC_AUDIT.md](file:///d:/Hoc-Bayesian/DOAN/research/FINAL_SCIENTIFIC_AUDIT.md)
  - [GO_NO_GO_REPORT.md](file:///d:/Hoc-Bayesian/DOAN/research/GO_NO_GO_REPORT.md), [FINAL_CONTRIBUTIONS.md](file:///d:/Hoc-Bayesian/DOAN/research/FINAL_CONTRIBUTIONS.md)
  - [REPRODUCIBILITY.md](file:///d:/Hoc-Bayesian/DOAN/research/REPRODUCIBILITY.md), [THESIS_REPORT_VI.md](file:///d:/Hoc-Bayesian/DOAN/research/THESIS_REPORT_VI.md), [MANUSCRIPT_DRAFT.md](file:///d:/Hoc-Bayesian/DOAN/research/MANUSCRIPT_DRAFT.md)

## Quick Start (Local CPU)
```bash
python -m pytest tests/test_asg_filter.py
python src/g12_stats.py
python src/demo_visual_comparison.py
```
See [REPRODUCIBILITY.md](file:///d:/Hoc-Bayesian/DOAN/research/REPRODUCIBILITY.md) for Kaggle T4 execution and full provenance.
