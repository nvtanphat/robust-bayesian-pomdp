# Experimental integrity checklist

Use only relevant checks; do not expand a small pilot into a full study.

## Dataset and splits
- Define independent grouping before splitting: patient, speaker, identity, device, site, source video/recording, document, time series, scene or simulation seed as appropriate. Detect duplicate/near-duplicate leakage and contamination from preprocessing, augmentation and pretrained data where feasible. Disclose what cannot be audited.
- Fit normalization, imputation, feature selection, class weights, resampling, pseudo-label filters, calibration and thresholds on allowed training/development data. Freeze held-out test. Use chronological splits where forecasting requires them. Preserve manifests, split hashes and exclusions.
- Verify labels, mapping, sample alignment, input/target shapes, missing values, data rights and class distribution. For multimodal or paired data verify alignment and identity. Never assume an archive contains stems, masks or annotations without inspection.

## Training controls
- Document architecture, pretrained initialization, trainable/frozen parameters, input resolution/length, augmentation, optimizer, LR schedule, warmup, effective batch, epochs and actual steps, early stopping, precision, random seeds and checkpoint selection.
- Confirm model.train()/eval(), gradient flow, no unexpected frozen layers, correct loss masks, proper padding and normalization, stable mixed precision, no train/test preprocessing mismatch, and correct metric units. Verify overfit sanity test where appropriate; failure may have legitimate task-specific causes.
- Use matched initialization, data, effective batch, optimization opportunities and evaluation. For extra training or distillation compare a continued-training baseline. For added data compare data-volume-matched controls. For architecture/loss claims compare a capacity/compute-aware baseline; if costs differ report them explicitly.
- Record actual hyperparameter search and failed runs; do not give proposed method more tuning opportunities than baselines without disclosure. Keep best checkpoint selection rule equal. Fix test thresholds on dev.

## Metrics and statistics
- Define the estimand: population, grouping, metric implementation/version, weighting, aggregation, direction and comparator. E.g. macro-F1 over classes is not accuracy; percentage points differ from relative percent; latency per image differs from throughput.
- Use paired comparisons on the same independent examples/groups when possible. Resample independent groups and keep variants/conditions together. For group bootstrap recompute the actual metric difference each replicate, not a pooled signed average if the target is a difference of means. Check point estimate and interval correspond to the same statistic and subset.
- Few groups cannot support confident population inference; more bootstrap iterations do not create independent groups. Report raw per-group results and descriptive uncertainty when inference is weak. Choose suitable intervals/tests for metric and design. Do not manufacture p-values from interval signs or use non-significance as proof of equivalence.
- Predefine a practically meaningful effect and the uncertainty needed to decide. If interval overlaps materially positive and negligible effects, consider INCONCLUSIVE. To support negligible effect use a justified equivalence/futility criterion, not simply p > 0.05. Exploratory slices and multiple comparisons must be labeled or controlled.
- Separate sample uncertainty, run/seed variance, and distribution shift. Three seeds are a common starting point, not a universal guarantee. Report per-run metrics and dispersion. Single-seed pilots cannot establish reproducibility.

## Evaluation examples by domain
| Domain | Typical metrics | Key leakage/confound |
|---|---|---|
| Classification | macro-F1, AUROC/AUPRC, balanced accuracy, calibration | class imbalance, duplicate entities, thresholds |
| Detection/segmentation | mAP with specified IoU, Dice/IoU, small-object slices | same scene/patient across splits, postprocessing |
| Speech/audio | WER/CER, SI-SDR, task-specific AUC/pAUC | speaker/recording overlap, noise reuse, normalization |
| Forecasting | MAE/RMSE, horizon-wise errors | temporal leakage, future covariates |
| Generation | task metrics, human or automatic evaluation with known limitations | prompt/test contamination, stochastic sampling |
| Efficiency | latency, throughput, memory, parameters/FLOPs | hardware, batch size, precision, warmup, timing scope |

## Mechanism and paper audit
- A correlation, probe, attention map, t-SNE or saliency plot is not causal proof. Control confounds and use intervention if claiming causality. A failed probe does not prove information is absent.
- An oracle that uses target labels or clean sources unavailable at inference measures diagnostic headroom, not deployable performance. A failed oracle need not disprove every possible method.
- Ablations must test the claimed component, not just remove capacity or compute. Cumulative ablations are order-dependent. Report interaction if important.
- Preserve results, scripts, configs, predictions, environment, exact code revision and runtime. Distinguish reproduced, published, exploratory, confirmed and planned values. Verify citation, table, figure and abstract consistency. Never leak private code, data, credentials or unpublished work to outside services without authorization.
