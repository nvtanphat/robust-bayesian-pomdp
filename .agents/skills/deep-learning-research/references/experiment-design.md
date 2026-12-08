# Experiment Design — Minimum Decisive Experiments and Fair Comparisons

Read this when planning any experiment (G3–G6): choosing what to run next, designing controls and ablations, deciding seeds, allocating the compute budget. `experimental-integrity.md` covers validity checks and statistics; this file covers what to run and in which order.

## A. Minimum Decisive Experiment (MDE)

**Every experiment must answer a question whose answer can change a research decision. If no plausible outcome would change the GO/NO-GO/PIVOT decision, do not run it.**

Before launching a run (or a batch of runs), write its decision card, in the pilot protocol or in `STATE.md`:

```
Question:      the one thing this run tells us
Decision:      which decision it informs (continue route / stop / pivot / choose variant / claim X)
Outcome map:   if [result A] → [action]; if [result B] → [different action]; if unclear → [one bounded follow-up or stop]
Thresholds:    practical effect δ and required uncertainty, fixed now
Cost:          GPU-hours and wall-clock, measured or estimated (label which)
Cheaper alternative considered: [what, and why it cannot decide this]
```

Run it only if at least two outcomes lead to different actions. Among candidate experiments, pick the highest (probability the outcome changes the decision × value of that change) / cost. In practice:

1. **Falsification first.** Run first the cheap experiment most likely to kill the idea (does the baseline actually fail here? does an oracle show headroom? does a shuffled or random version of the signal do just as well?).
2. **Cheapest informative proxy before expensive runs.** Official-checkpoint evaluation (minutes) → slice/error analysis → oracle or upper bound → tiny pilot → matched pilot → full training.
3. **Stop when the decision is made.** More runs that cannot overturn a clear NO-GO, or that only polish a GO before the full study, are waste.
4. **Experiments that only make a figure prettier, add a dataset nobody asked about, or tune for a tiny gain are not decisive.** Defer them until the paper's claims require them.

## B. Fairness matrix

Fill before the pilot; mark each cell "matched" or "intentionally different (reason)".

| Factor | Baseline | Method | Controls |
|---|---|---|---|
| Initialization / pretrained weights | | | |
| Training data and amount | | | |
| Optimization steps / epochs | | | |
| Effective batch, LR schedule | | | |
| Tuning trials and search space | | | |
| Augmentation / regularization | | | |
| Trainable parameters, FLOPs, memory | | | |
| Evaluation protocol, scorer, post-processing | | | |
| Checkpoint selection rule | | | |
| Seeds | | | |

## C. Controls that defend the claim

Choose the ones that rule out the most plausible alternative explanations of a gain:

- **Continued-training control:** baseline trained for the same extra steps. Rules out "it just trained longer".
- **Capacity-matched control:** the same number of added parameters without the proposed mechanism (an MLP or identity branch of equal size). Rules out "more parameters".
- **Information control:** feed a shuffled, random or constant version of the new input or signal (for example random F0 contours instead of real ones, or shuffled auxiliary labels). If it helps just as much, the information is not what matters.
- **Simple alternative:** the obvious cheaper fix (data augmentation, longer context, a loss reweighting) under the same budget.
- **Data-volume control:** when the method adds data, give the baseline the same amount of extra data.
- **Tuning-budget control:** the same number of hyperparameter trials for every arm.

## D. Ablations

- **Leave-one-out from the full method** is the default: remove or replace one component at a time.
- **Replacement beats removal:** replacing a component with a simple alternative of similar size keeps capacity constant; removing it changes capacity and confounds the result.
- **Additive builds from the baseline** are order-dependent; do not read cumulative increments as independent effects.
- **Small factorial designs** (2^k with k ≤ 3) when components plausibly interact.
- Run ablations under the locked protocol and state which split they are reported on. Specify confirmatory test ablations before test access; never use test outcomes for selection. Post-hoc test analyses are exploratory, with all attempted comparisons disclosed.

## E. Seeds and sample size

- A single-seed pilot is screening evidence.
- Estimate seed-to-seed standard deviation `sd` from baseline runs. For a two-arm comparison with `n` seeds per arm, the 95% interval half-width is about `1.96 · sd · sqrt(2/n)`. Choose `n` so this is smaller than the practical effect δ, i.e. `n > 2 · (1.96 · sd / δ)²`. Three seeds is a starting point, not a guarantee.
- Pair seeds across arms (same data order and initialization seed) to reduce variance.
- Seed variance and data-sampling uncertainty are different. Report both when relevant, with an interval method appropriate to the estimand and dependence. Deterministic inference does not require arbitrary repeated seeds. For non-additive metrics, recompute the metric per resample; see `advanced-evaluation.md`.
- If the budget cannot reach the required precision, say so and plan an INCONCLUSIVE-aware decision instead of overstating.

## F. Hyperparameter search

- Same search space breadth and the same number of trials for baseline and method, on dev data.
- Random search usually beats grid search beyond two hyperparameters; a small equal search for all arms is better than a large search for one.
- Record every trial in the run ledger, including failures and early-stopped runs.

## G. Budget allocation

List planned experiments with cost and decision value; keep about 20% contingency for reruns and debugging. When over budget, cut the experiments with the lowest decision value per GPU-hour first, never the controls that defend the main claim.

| Experiment | Decision it informs | Cost (GPU-h, est./measured) | Priority | Status |
|---|---|---|---|---|
| | | | | |

## H. Pre-mortem before the pilot

Imagine the finished paper was rejected. Write the three most likely reasons (weak baseline, missing control, effect within noise, no novelty over X, leakage). Add the control or check that answers each one to the plan now, while it is still cheap.
