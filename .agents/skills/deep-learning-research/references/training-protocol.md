# Training Protocol — Progressive Training Ladder

Read this before writing or changing training code, and before any run longer than a smoke test. Train small before large: each level has an exit criterion and a saved artifact, and a level is skipped only when the same code (same commit or config hash) already passed it. A failed level sends you to `training-debugging.md`, not to the next level.

## The ladder

| Level | Purpose | Typical cost | Exit criterion | Artifact |
|---|---|---|---|---|
| L0 Unit tests | Each new module, loss and metric does what the equation says | seconds, CPU | Tests pass against a reference implementation (`math-to-code.md`) | test file in repo |
| L1 Data audit | Inputs, labels, splits and preprocessing are what you think | minutes | Data card written; samples inspected; split/group checks pass | `runs/<id>/data_audit.md`, sample dump |
| L2 Single-batch step | The training step is wired correctly | seconds | Checks in §L2 pass | check log |
| L3 Tiny-subset overfit | The model can learn at all | minutes | Task-appropriate fit to tiny subset; deviations explained | loss curve |
| L4 Short training | Learning dynamics, speed and cost are sane | ≤ 5–10% of planned steps | Task-appropriate learning signal, no divergence; measured throughput/VRAM/ETA | curves, cost estimate |
| L5 Matched baseline pilot | Does the method beat the baseline under equal budget? (G5) | locked budget | Locked GO/NO-GO rule applied | pilot report |
| L6 Full training | Final runs (G6) | separate budget | All planned seeds finished; resumable; checkpoints selected on dev | run dirs, ledger rows |
| L7 Independent evaluation | Locked test, ablations, robustness, cost | as planned | All planned metrics reported, including regressions | metrics.json, raw predictions |

### L0 — Unit tests
- Shapes and dtypes for every new module, including batch size 1, odd sizes and fully padded items.
- Loss: hand-computed value on a tiny example; minimum reached for perfect predictions; correct reduction (mean over what?).
- Metric: compare with the official scorer on a few examples; edge cases (empty masks, no positives, empty references).
- Custom differentiable ops: `torch.autograd.gradcheck` in float64 on tiny inputs.

### L1 — Data audit
- Load real samples; look at them (images, overlays of masks, spectrograms, listen to audio, read text). Check label mapping, units, value ranges, sample rate, spacing/orientation for medical volumes.
- Confirm the split manifest, group IDs (patient/speaker/source) and that no group crosses splits.
- Augmentation only on train; train and eval preprocessing identical otherwise; normalization statistics computed on train only.
- Batch collation: padding, masks and lengths are correct; class distribution of a few batches is plausible.

### L2 — Single-batch step
Run one forward, backward and optimizer step and check:
- Loss is finite, and the initial loss is near its expected value (for C-class cross-entropy with an untrained head, about ln C).
- Every trainable parameter is in the optimizer and receives a gradient, except parameters documented as unused.
- Parameters actually change after the step; the update-to-weight ratio is not zero or enormous (around 1e-3 is a common heuristic, not a rule).
- Pretrained weights loaded: missing and unexpected keys are none or explained.
- `model.eval()` disables training-mode behavior where applicable; separately control RNG and deterministic operations when needed. Save → load reproduces outputs within a defined tolerance under the same evaluation conditions.
- With AMP, the gradient scaler is not skipping every step.

### L3 — Tiny-subset overfit
- Disable augmentation, dropout, weight decay and early stopping. Define expected fit given the objective, loss floor, label smoothing and model capacity; test one batch, then a tiny subset. Treat near-zero loss and near-perfect train metrics as diagnostic heuristics, not universal thresholds.
- If fit falls short of the declared expectation, investigate implementation, optimization and task constraints. Legitimate exceptions (heavy label noise, a deliberately frozen backbone with a tiny head) must be argued, not assumed.

### L4 — Short training
- Run a few percent of the planned steps with the real config. Check loss, gradient norms and learning signals against the expected warmup and convergence regime. A flat early dev metric alone is not proof of a bug.
- Start from the baseline's or paper's learning rate (cite its source); use a short LR range test only if no reference exists.
- Measure throughput, peak VRAM and evaluation time after warm-up; compute the full-run ETA and check it against the budget before launching anything longer.
- Run the full dev evaluation once with the official scorer to prove the evaluation path works end to end.

### L5–L7
Follow G5–G6 in `SKILL.md`, `experiment-design.md` and `experimental-integrity.md`. Full training (L6) starts only after a GO at L5.

## Cross-cutting rules

**Config-driven runs.** One config file per run (YAML/JSON), a run id, the config hash and git commit in the run ledger. No hyperparameters hidden in notebook cells. Never edit a config after its run started; create a new run.

**Reproducibility.** Seed Python, NumPy and PyTorch (CPU and CUDA) and DataLoader workers; log library versions and GPU type. GPU kernels can be non-deterministic, so rely on multiple seeds rather than bitwise reproducibility.

**Logging (to files in the run dir, not only notebook output or a dashboard).** Per step: each loss component, LR, gradient norm before clipping, AMP scale, throughput, VRAM. Per evaluation: dev metrics and a few saved predictions. Log scalars with `.item()` only at logging intervals; calling it every step forces GPU synchronization.

**Checkpointing.** Keep `last` (for resume) and `best` (by the pre-declared dev criterion). Save model, optimizer, scheduler, scaler, RNG states, step and config. Test resume once: load `last`, continue a few steps, and confirm the loss continues smoothly.

**Hyperparameters.** Start from the baseline's published values. Tune baseline and method with the same number of trials and search breadth on dev. Record every trial, including failed ones, in the run ledger.

**Fine-tuning pretrained models.**
- Match the pretraining preprocessing exactly: normalization mean/std, resolution, sample rate, tokenizer, feature extractor.
- Use a smaller LR for pretrained layers than for new layers, or freeze first and unfreeze later; document which.
- With very small per-GPU batches, BatchNorm statistics are unreliable: freeze BN statistics or use GroupNorm/LayerNorm, and apply the same choice to the baseline.
- New modules inserted into a pretrained network often start as an identity (zero-initialized output layer or gate) so the network initially behaves like the pretrained one; confirm the gate actually moves during training.

**Effective batch and learning rate.** With gradient accumulation, divide the loss by the number of accumulation steps and step the scheduler per optimizer step, not per micro-batch. If the effective batch differs from the reference, state how LR was adjusted.

**Throughput on a T4.** fp16 autocast with a gradient scaler, gradient checkpointing for memory, `channels_last` for CNNs, enough DataLoader workers with `pin_memory=True`, cached or precomputed features when preprocessing dominates, and less frequent evaluation. Verify each speed-up in L4 instead of assuming it.

**Early stopping and checkpoint selection.** Pre-declare the dev criterion and patience, and use the same rule for every method.

**Detached / remote GPU runs.** Only if explicitly authorized and supported by the execution environment, launch multi-hour runs inside a detached session (`tmux`/`screen` or background job) redirecting `stdout`/`stderr` to a log file and writing a periodic `status.json` heartbeat (step, epoch, elapsed time, latest dev metric). Separate launch from monitoring/collection, and verify the final exit code plus `metrics.json` before reporting completion.
