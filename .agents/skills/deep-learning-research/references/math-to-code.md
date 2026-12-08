# Math to Code — From Paper Equations to Tested PyTorch

Read this when implementing a published method, a new loss, layer or metric, or when official code is missing or disagrees with the paper. Path: **paper → equation with defined symbols → tensor operations with shapes → reference implementation → vectorized PyTorch → unit tests → training**. Do not skip the reference implementation for anything non-trivial.

## 1. Transcribe the equation

- Define every symbol, its shape with named dimensions (B batch, T time, C channels/classes, H, W, D depth, N tokens, h heads), its dtype and its range.
- State what each sum or mean runs over. Mean over the batch, over valid tokens, over pixels, or over classes gives different losses and gradient scales, and changes the effective learning rate.
- Mark which quantities are constants, which are learned, and where gradients stop (stop-gradient, EMA teachers, target networks, straight-through estimators).
- List everything the paper leaves unspecified (epsilon values, normalization axis, initialization, temperature) as UNKNOWN in the evidence card, then take it from official code or label your choice as a local decision.

## 2. Reference implementation (slow, obviously correct)

Write a direct transcription in float64: explicit loops or `torch.einsum` with index letters that match the equation. It is used only in tests. Its value is that a reader can check it against the paper line by line.

## 3. Vectorized implementation

- Assert shapes at function boundaries (`assert x.shape == (B, T, C)`), at least in debug mode.
- Prefer `einsum` or explicit `unsqueeze` over implicit broadcasting. The classic silent bug: a `(B,)` tensor combined with `(B, 1)` broadcasts to `(B, B)`.
- Use `keepdim=True` for reductions that are later broadcast back.

## 4. Equivalence and gradient tests

- Compare vectorized vs reference on random inputs and edge cases: B = 1, odd sizes, fully padded items, empty masks, extreme values. Typical tolerances: float64 `atol≈1e-10`, float32 `≈1e-5`, fp16 `≈1e-2` (relative).
- `torch.autograd.gradcheck(fn, inputs_float64_requires_grad)` on tiny inputs for custom differentiable code.
- Check invariances the math implies: permutation equivariance, scale invariance, symmetry of a distance, loss = 0 at perfect prediction, known closed-form values.
- Check that tensors which should not receive gradients have `grad is None` after backward, and those that should have non-zero gradients.

## 5. Numerical stability

- `F.log_softmax` / `torch.logsumexp` instead of `log(softmax(x))`; `F.cross_entropy` on logits; `F.binary_cross_entropy_with_logits` instead of sigmoid + BCE.
- Place epsilon where it prevents the singularity: `sqrt(x + eps)` rather than `sqrt(x) + eps` when the gradient at 0 matters; `x / (norm + eps)` or `F.normalize(x, dim=..., eps=...)`.
- Masked softmax: fill masked logits with a large negative number of the right dtype, and handle rows where everything is masked (otherwise NaN).
- Compute exponentials, variances and large reductions in fp32 under AMP.
- Parameterize constrained quantities: positive via `softplus` or log-space (for example a learnable temperature as `exp(log_tau)`), probabilities via `softmax`/`sigmoid`.

## 6. Masks, padding and API conventions

- Padded positions must be excluded from the loss, from attention, and from normalization denominators (mean over valid elements only).
- Mask semantics differ between APIs. In `torch.nn.MultiheadAttention`, `key_padding_mask=True` means ignore that key. In `F.scaled_dot_product_attention`, a boolean `attn_mask=True` means the position takes part in attention. Check the documentation of the version you use and test with a toy example.
- Know the axis for each normalization: LayerNorm over the last dims; "L2-normalize features" along the feature dimension, not the batch.
- Convolution padding and stride arithmetic; `align_corners` in interpolation; resampling order for medical volumes and audio.

## 7. Common translation details by domain

- **Segmentation:** Dice/IoU per image vs per batch; smoothing constant; empty-mask convention (both empty → 1 or excluded); per-class vs mean over classes; background included or not; 2.5D slice stacking and how predictions are reassembled into volumes.
- **Speech:** frame rate and hop length when aligning frame-level features (F0, energy) with encoder frames; padding masks after downsampling convolutions; CTC blank index and input lengths; WER text normalization identical for all systems.
- **Contrastive / metric learning:** which pairs are positives, temperature placement, symmetric loss, removal of self-similarity on the diagonal.
- **Transformers:** scaling by `sqrt(d_head)`, pre-norm vs post-norm, positional encoding indexing, causal mask direction.

## 8. Complexity and cost

Derive time and memory complexity from the equations (for example O(N²) attention memory) and check it against the paper's claims. Count parameters with `sum(p.numel() for p in model.parameters() if p.requires_grad)`. Measure latency and memory in L4 instead of trusting the claims.

## 9. Paper vs official code

When the official code differs from the paper (a different normalization, an extra term, a different reduction), record the conflict in the evidence card. For reproduction, follow the code that produced the reported numbers; for your method, decide explicitly and state the choice in the paper.

## 10. Unit test template (pytest)

```python
import torch, pytest
from mymodel.losses import my_loss            # vectorized
from tests.reference import my_loss_reference # loop / einsum transcription, float64

@pytest.mark.parametrize("B,T,C", [(1, 1, 2), (3, 7, 5), (4, 16, 10)])
def test_matches_reference(B, T, C):
    torch.manual_seed(0)
    x = torch.randn(B, T, C, dtype=torch.float64)
    y = torch.randint(0, C, (B, T))
    mask = torch.rand(B, T) > 0.3
    mask[0] = False                            # a fully padded item
    assert torch.allclose(my_loss(x, y, mask), my_loss_reference(x, y, mask), atol=1e-10)

def test_gradcheck():
    x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, 4, (2, 3)); mask = torch.ones(2, 3, dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda t: my_loss(t, y, mask), (x,))

def test_perfect_prediction_is_minimum():
    y = torch.tensor([[0, 1, 2]]); x = torch.full((1, 3, 3), -30.0, dtype=torch.float64)
    x[0, torch.arange(3), y[0]] = 30.0
    assert my_loss(x, y, torch.ones(1, 3, dtype=torch.bool)) < 1e-6
```
