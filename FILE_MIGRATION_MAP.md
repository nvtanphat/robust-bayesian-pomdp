# File Migration Map (Provenance Preserved)

Mapping between pre-cleanup paths (`G0–G12`) and standardized repository paths:

| Previous Path | New Standardized Path | Rationale |
|---|---|---|
| `src/asg_filter.py` | `src/filters/asg_filter.py` | Modular filter package (`M2_asg_nis_dz` & `B8`) |
| `src/g12_stats.py` | `src/evaluation/g12_stats.py` | Separate evaluation/statistics from filters |
| `src/g5_g6_diagnostics.py`, `g8_calibration.py`, `g8_nis_check.py`, `g11_calibration.py` | `src/evaluation/` | Group all diagnostics & calibration under `src/evaluation/` |
| `src/demo_visual_comparison.py` | `demo/visual_comparison.py` | Dedicated `demo/` directory with `mean_euclidean_error` label |
| `outputs/` (all `G1–G12` JSONs, logs, `demo/`) | `results/` | Standard results directory (raw JSONs/logs preserved byte-for-byte) |
| `research/config.yaml` | `configs/research_config.yaml` | Centralize configuration files under `configs/` |
| `research/{LITERATURE_REVIEW.*,REFERENCES.bib,PRIOR_ART_AUDIT.md,RESEARCH_GAP_VERIFICATION.md}` | `research/literature/` | Group literature & prior-art audits |
| `research/{MATHEMATICAL_DERIVATION,THESIS_REPORT_VI,MANUSCRIPT_DRAFT,REPRODUCIBILITY}.md` | `research/methodology/` | Group methodology, thesis, manuscript, and reproduction docs |
| `research/{EXPERIMENT,G11,G12}_PROTOCOL.md` | `research/protocols/` | Group pre-registered experimental protocols |
| `research/{STATE,DECISION_LOG,FINAL_SCIENTIFIC_AUDIT,GO_NO_GO_REPORT,FINAL_CONTRIBUTIONS,G5..G12_*}.md`, `research/reports/` | `research/audits/` | Group gate reports, audits, and decision logs |
| `src/{adaptive_bayesian_conformal,lightdark_pomdp_pilot,run_lightdark_full}.py`, `tests/test_{adaptive_conformal,lightdark_pomdp}.py` | `archive/prior_g0_code/` | Archive retired pre-G0 / toy fallback code |
| `research/{archive_prior_g0,SCIENTIFIC_AUDIT.md,LITERATURE_NOVELTY_MATRIX.md,literature_matrix.csv,candidates.csv,search_ledger.csv,field_map.md,notebook.md,cards,runs}` | `archive/prior_g0_docs/` | Archive retired pre-G0 / 11-paper screening docs |
| `scratch/` | `archive/scratch/` | Archive helper build/verification scripts |

## Metric & Baseline Naming Note
- Historical raw JSON files in `results/` retain the original key `mean_belief_rmse` (which computes mean Euclidean distance $\frac{1}{NT}\sum \|\hat{\mu}_t - s_t\|_2$). New/refactored code (`src/utils/metrics.py`, `src/evaluation/g12_stats.py`, `demo/visual_comparison.py`) names this `mean_euclidean_error` while reading `mean_belief_rmse` via `extract_belief_error()` for full backward compatibility.
- Baseline `B7_wolf_imq` (using `min_i r_i`) is preserved alongside `B7_wolf_pred` (predictive NIS `z2`) added in `G12` (`D8`).
