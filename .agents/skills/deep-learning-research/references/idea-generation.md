# Idea Generation — Finding Gaps Worth a Paper

Read this when choosing, generating or reframing a research topic (G0). Ideas are cheap; evidence is expensive. Generate broadly from evidence, kill fast, and spend reading and compute only on survivors. Nothing here replaces the reading protocol in `paper-reading.md` or the novelty check.

## A. Where publishable gaps come from (strongest evidence first)

1. **A failure you reproduced.** Run a strong public baseline with released weights and do error analysis by slice (class, size, length, site/scanner, speaker/accent/dialect, noise, domain, rare cases). A failure measured locally under the official protocol is the best starting point and becomes your Q0 evidence.
2. **Stated limitations and public peer reviews.** Limitations sections, future-work paragraphs and appendix failure cases are author-documented gaps. OpenReview reviews and meta-reviews, where a venue makes them public, list weaknesses and missing controls that reviewers already care about. Treat both as leads to verify, not facts.
3. **Contradictions.** Two papers report opposite conclusions under seemingly comparable settings. Explaining the difference (data, preprocessing, metric implementation, tuning budget) is an empirical contribution.
4. **Broken assumptions.** A method assumes plenty of data, clean labels, a high-resource language, a single acquisition site, large compute, short inputs or i.i.d. test data. Test where the assumption fails (low-resource languages such as Vietnamese, cross-site medical data, label noise, long-tail classes, small GPUs). The gap must be shown to matter, not just be untested.
5. **Evaluation flaws.** Leakage between splits, duplicated or contaminated test items, metrics that disagree with the stated goal, saturated benchmarks, or unvalidated LLM judges. Fixing evaluation can yield a diagnostic or benchmark paper.
6. **Efficiency frontiers.** Match quality with less memory, data, labels or latency, measured on a cost-quality frontier against fair baselines. Realistic on a T4 when the analysis is thorough.
7. **Mechanism transfer with a reason.** Moving a mechanism to another domain is a contribution only when you argue a shared structure (for example, the same failure mode exists) and verify the mechanism's assumptions hold. "Apply method X to dataset Y" without a question is not.

**Idea operators (how to turn a gap into candidates instead of stacking modules):**
- *Constraint manipulation:* Relax or tighten one key assumption (e.g., noisy labels, 10× smaller GPU memory, streaming input).
- *Analogical transfer:* Borrow a mechanism from another subfield that solves the exact same mathematical failure mode.
- *Inversion / locus shift:* Flip what is learned vs fixed, or move intervention from architecture/loss to data curation or inference time.
- *Bottleneck isolation:* Decompose a coupled objective so only the failing sub-component changes.

## B. Anti-patterns reviewers reject

- Stacking modules (attention A + block B + loss C) with no question each one answers.
- Dataset swap with no scientific question, or a "first application to Y" framing.
- Gains inside seed or sampling noise; one seed; no interval.
- Weak, outdated or under-tuned baselines; the proposed method gets more tuning, data or compute.
- Chasing state of the art on a saturated benchmark with far less compute than the leaders.
- Novelty by renaming an existing idea; missing the obvious nearest prior work.
- Mechanism claims from attention maps, t-SNE or saliency without intervention.

## C. Idea card (one per idea, keep it to five lines)

```
Gap:        under [condition], [method/class] shows [limitation]  — evidence: [paper §/table or local run id]
Idea:       [intervention or empirical question]
Decisive:   [smallest experiment that would decide it] — cost estimate: [GPU h], data/ckpt status: [verified?]
Prior art:  [nearest 1–3 works and how this differs]          — novelty risk: [low/med/high after search on date]
Paper:      [contribution type] → [plausible venue type]
```

## D. Scoring rubric (rank, do not prove)

Score 1–5 on each axis after a quick targeted search. Drop any idea scoring 1 on evidence or feasibility.

| Axis | 1 | 5 |
|---|---|---|
| Evidence of the problem | speculation | reproduced locally or documented by several independent groups |
| Significance | nobody would change practice | affects a common setting, cost or safety-relevant outcome |
| Novelty (inverse risk) | nearest work already does it | targeted searches with synonyms and follow-ups find no equivalent |
| Feasibility under budget | data/checkpoints unavailable or too large | public data and weights verified, fits the GPU and time budget |
| Identifiability | many confounds, no clean test | one controlled comparison can decide |
| Headroom | within noise of baseline | oracle/slice analysis shows a gap well above variation |
| Venue fit | no venue would want this framing | matches a named venue's scope and evidence bar |

Prefer the idea with the best (evidence × feasibility × identifiability), then significance. Record scores and kill reasons in `research/STATE.md` so later sessions do not regenerate dead ideas.

## E. Matching contribution to venue

Evidence strength decides the venue, not ambition. As rough guidance, verify against each venue's call for papers:

- **Workshop or regional conference:** a clean empirical finding, a reproduced failure with analysis, a small but careful method on one benchmark, a low-resource adaptation study.
- **Journal (domain or general ML):** thorough experiments over several datasets, strong baselines, ablations, multiple seeds, cost analysis; slower but values completeness.
- **Main ML/CV/NLP/speech conference:** a clear, general insight or method with strong baselines, broad evaluation and analysis that would interest people outside the sub-area.

Realistic paths on one T4: careful diagnostic or empirical studies; efficient adaptation (PEFT, distillation, data selection) with rigorous analysis; datasets or benchmarks with clean protocols, especially for under-served languages or domains; simple methods with thorough ablations. Pretraining large models or beating heavily tuned leaderboards is usually not feasible; do not pick topics that require it.

## F. Speed habits

- Start from a strong public baseline with released weights, official splits and an evaluation that runs in minutes.
- Build and validate the evaluation harness before any method work.
