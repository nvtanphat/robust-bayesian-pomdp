# Training Debugging — Diagnose Before You Change Anything

Read this whenever a ladder level fails (`training-protocol.md`) or a run behaves unexpectedly: loss flat or exploding, NaN/Inf, train/val gap, suspiciously good results, OOM, slow training, or a baseline that does not reproduce.

## Rules

1. **Reproduce, localize, hypothesize, change one thing, verify.** Never change learning rate, loss, architecture and data at once. Never "fix" by trying random settings until a number looks good: that is tuning on noise and often on the evaluation set.
2. **Instrument boundaries first.** Trace step-by-step across boundaries (raw data → collation/mask → forward → loss → backward → optimizer → eval metric) using per-module gradient norms, optimizer coverage, prediction histograms, and inspected samples.
3. **Check recent diffs & bisect.** Inspect `git diff` and config diffs back to the last known-good state when a previously working pipeline breaks. Say *"I don't understand X"* and gather data rather than guessing random tweaks.
4. **Log the investigation** in the run dir (`debug.md`): symptom, hypothesis, test, result. A fix without a confirmed cause is a workaround; label it.
5. **Keep fairness.** A fix applied to the method (clipping, warmup, a memory trick) is applied to the baseline too, or the difference is documented.

The instrumentation snippet at the end of this file covers the most common checks; copy it into the project's training code or tests.

## First ten minutes: the usual suspects

- Inputs and labels misaligned (shuffled separately, wrong join key, off-by-one in time alignment).
- Wrong preprocessing or normalization; train and eval pipelines differ.
- `model.train()` / `model.eval()` in the wrong place; dropout or BatchNorm behaving unexpectedly.
- Loss fed the wrong thing: probabilities instead of logits, softmax applied twice, wrong class dimension, wrong target dtype or index range, `ignore_index` or mask dropping everything.
- `optimizer.zero_grad()` missing or misplaced; accumulation without dividing the loss.
- Parameters not registered (a Python list instead of `nn.ModuleList`), or the optimizer built before new modules were attached.
- Gradient cut by `.detach()`, `torch.no_grad()`, `.item()`, `.numpy()`, `argmax` or in-place operations.
- Scheduler stepped per batch when it was designed per epoch (or the reverse); warmup or decay to zero.
- Metric bug: wrong averaging, empty masks counted as perfect, string normalization differences in WER/CER.

## Symptom → causes → diagnostics

| Symptom | Likely causes | Diagnostics |
|---|---|---|
| Loss flat from the start | LR far too low/high; gradient not reaching parameters; params frozen or missing from optimizer; loss fully masked; labels independent of inputs | L3 single-batch overfit; per-module gradient norms; optimizer coverage; loss at perfect predictions equals the minimum |
| Loss falls, then plateaus high (underfitting) | Too much regularization/augmentation; LR decayed too early; too much frozen; capacity; noisy or wrong labels; predicting the majority class | Compare train vs dev metric; prediction histogram; disable regularization on a subset; plot the LR schedule |
| Divergence, spikes, gradient explosion | LR too high or no warmup; a corrupt or extreme batch; unstable loss term; fp16 overflow | Log gradient norm per step and find the offending batch index; inspect that batch; anomaly detection on a short repro; then warmup or clipping as a documented fix |
| NaN / Inf | log(0), sqrt at 0, division by a zero norm, softmax over a fully masked row, fp16 overflow in logits/attention/reductions, NaN in input data | Assert finite inputs; forward hooks to find the first non-finite activation; compute loss and normalizations in fp32; count skipped AMP steps. `nan_to_num` hides the bug, it does not fix it |
| Vanishing gradients | Deep stack without residual or normalization; saturating activations; bad initialization; tiny LR for a new parameter group | Per-layer gradient norms and activation statistics |
| New module does nothing | Not in the optimizer; output not connected to the loss; zero-initialized gate never moves; LR for its group is zero | Gradient is None or zero after backward; parameter unchanged after steps; ablating the module leaves outputs identical |
| Representation or mode collapse | Missing negatives or stop-gradient; temperature; too strong regularization; LR | Embedding standard deviation per dimension; effective rank of embeddings; prediction histogram |
| Overfitting (train up, dev down) | Small data; weak augmentation/regularization; training too long | First confirm the dev pipeline equals the train pipeline (next row); then augmentation, regularization, early stopping, more data |
| Train good, dev bad from the start | Preprocessing mismatch; augmentation at eval; BatchNorm statistics; label mapping differs; resolution or sample rate differs; distribution shift | Evaluate a train subset through the eval pipeline: if it is poor, the pipeline is the bug |
| Dev/test suspiciously good | Leakage (duplicates, same patient/speaker/source across splits); test used for selection; metric bug; label information in the input | Deduplicate; check groups across splits; shuffled-label sanity run should collapse to chance; compare with published numbers |
| Out of memory | Batch, resolution or sequence length; activations stored for logging; eval without `no_grad`; fragmentation | Measure `torch.cuda.max_memory_allocated`; AMP; gradient checkpointing; accumulation; `no_grad` and `.detach().cpu()` in eval; apply the same reductions to the baseline |
| Slow training | Data loading bound (low GPU utilization); synchronization every step (`.item()`, printing); tiny batches; heavy CPU augmentation | Time data loading vs compute separately; profile a few steps; more workers, `pin_memory`, caching, fewer sync points |
| Large variation across seeds | Small data; unstable optimization; nondeterministic evaluation | Report it; run more seeds; paired seeds across arms; check the evaluation is deterministic |
| Baseline does not reproduce the paper | Effective batch, LR scaling, epochs/steps, augmentation, resolution, normalization, pretrained weight version, evaluation script, post-processing, test-time augmentation, metric version | Evaluate the official checkpoint first to separate training from evaluation differences; diff your config against the official one line by line; read the repo's issues; check seed variance; report the deviation instead of tuning until it matches |

## Mixed precision notes

- Keep softmax, log-sum-exp, losses and normalization statistics in fp32 (autocast does this for many ops; custom ops may not).
- A gradient scaler whose scale keeps shrinking means persistent Inf/NaN gradients: find their source.
- T4 has no native bf16. Do not "fix" fp16 overflow by switching to bf16 on a T4.

## Minimal instrumentation (PyTorch)

```python
# after loss.backward(), before optimizer.step()
norms = {n: p.grad.norm().item() for n, p in model.named_parameters() if p.grad is not None}
no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]

# optimizer coverage
in_opt = {id(p) for g in optimizer.param_groups for p in g["params"]}
missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in in_opt]

# parameters that did not move after one optimizer step
before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
optimizer.step()
unchanged = [n for n, p in model.named_parameters() if n in before and torch.equal(p, before[n])]

# modules hidden in plain Python lists/dicts (never trained, never saved)
hidden = [f"{mn + '.' if mn else ''}{a}" for mn, m in model.named_modules() for a, v in vars(m).items()
          if not a.startswith("_") and isinstance(v, (list, tuple, dict))
          and any(isinstance(x, torch.nn.Module) for x in (v.values() if isinstance(v, dict) else v))]

# first module that emits a non-finite output (hooks fire in execution order)
names = {m: n for n, m in model.named_modules()}
def hook(mod, inp, out):
    if isinstance(out, torch.Tensor) and out.is_floating_point() and not torch.isfinite(out).all():
        bad_in = any(isinstance(i, torch.Tensor) and not torch.isfinite(i).all() for i in inp)
        raise RuntimeError(f"non-finite output in {names[mod] or '<root>'}"
                           + (" (its input was already non-finite)" if bad_in else ""))
handles = [m.register_forward_hook(hook) for m in model.modules()]
try:
    loss_fn(model, batch)
finally:
    for h in handles:
        h.remove()
```

Single-batch overfit (L3): repeat `zero_grad → loss → backward → step` on one fixed batch with augmentation and regularization off, and check that the loss approaches its minimum.
