# Advanced evaluation and uncertainty

Choose the estimand before the interval method. Define evaluation population, independent sampling unit, metric implementation/version, weighting, direction and practical effect threshold. Pair systems on identical samples whenever possible and preserve within-group dependence.

| Metric/design | Appropriate approach |
|---|---|
| Per-item accuracy, Dice, loss | Paired independent-group bootstrap of the declared mean (item or group weighting) |
| Corpus WER or additive error/reference totals | Recompute ratio of sums in each paired resample; zero denominators must be handled explicitly |
| Detection mAP | Resample independent images/scenes/patients, keep predictions and annotations together, recompute official AP; remap duplicated image IDs consistently |
| Macro-F1, AUROC, ECE | Recompute complete metric from paired raw predictions each resample; predefine missing-class/undefined cases and bins |
| Stochastic training | Report per-seed outcomes and dispersion; use matched seeds where meaningful; consider hierarchical resampling when design supports it |
| Deterministic inference | Repeat only to measure runtime nondeterminism or another genuine source of variation; quantify data-sampling uncertainty where appropriate |
| External domain shift | Report per-domain results and sampling design; an IID interval does not establish robustness to unseen domains |

`paired_bootstrap.py` implements means and ratios of additive totals only. Never feed per-image AP, per-item F1 or per-item AUC into it as a substitute for the dataset-level metric. For non-additive metrics use a validated scorer wrapper and regression tests against official results. Report invalid resample counts; if frequent, intervals conditional on valid replicates may be misleading. Few independent groups warrant descriptive conclusions regardless of number of bootstrap repetitions.

Predeclare the primary endpoint and confirmatory comparisons. Use multiplicity adjustment or explicitly exploratory labels for additional comparisons; do not pick favorable seeds, slices or thresholds on test. An interval crossing zero is not evidence of equivalence; equivalence/noninferiority needs a predeclared margin and suitable analysis. Report absolute effect, uncertainty, counts, compute and trade-offs; distinguish significance from practical usefulness. Document missing-data exclusions and sensitivity to them.
