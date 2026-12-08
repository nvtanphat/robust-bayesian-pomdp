# Changelog

## [1.0.0] - 2026-12-08 (Final Repository Cleanup & Refactoring)
- **Repository Structure:** Reorganized into `configs/`, `src/{filters,evaluation,utils}`, `demo/`, `tests/`, `kaggle/`, `results/`, `research/{literature,methodology,protocols,audits}`, and `archive/` (with `FILE_MIGRATION_MAP.md` preserving `G0–G12` provenance).
- **Packaging & Config:** Added `pyproject.toml`, `requirements.txt`, `.gitignore`, and `configs/default.yaml` decoupling hyperparameters from code.
- **Clean Code & Portability:** Removed hardcoded `d:/Hoc-Bayesian/DOAN` paths across `src/evaluation/` and `demo/`; extracted shared `compute_nis`, `mean_euclidean_error`, `holm_bonferroni`, and `paired_ci_and_p` into `src/utils/metrics.py`.
- **Scientific Preservation:** Zero changes to `M2_asg_nis_dz` equations, hyperparameters, random seeds, or `G0–G12` raw JSON/log artifacts.
