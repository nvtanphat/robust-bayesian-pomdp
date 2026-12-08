# Method development: failure to falsifiable intervention

Use for G3–G5 or IDEATION on a verified problem. Start from measured failure, not a fashionable module. A plausible story is not a demonstrated mechanism.

1. Specify the failure slice, metric, independent unit, baseline configuration and artifact locator. Quantify practical headroom and sampling uncertainty where feasible.
2. Write at least two plausible explanations, including an implementation/evaluation confound. For each, predict an observable pattern that distinguishes it from the others. Use negative controls or a counterexample when possible.
3. Formulate the problem: inputs, outputs, objective, constraints, assumptions, tensor dimensions and computational bottleneck. Separate what is observed from what is assumed. State where the formulation breaks.
4. Generate candidate interventions at different loci (data, objective, architecture, optimization, inference, evaluation). Include a simple non-learned or existing-method control if applicable. Identify nearest work, not just papers using the same keywords; compare mechanism and assumptions.
5. For each candidate, write a prediction and a falsifier, expected costs, confounds, and matched controls. A larger model or extra training alone cannot identify the claimed mechanism. Choose the minimum decisive experiment using `experiment-design.md`.
6. Implement only the chosen bounded route after permission checks. Use `math-to-code.md`, numerical reference tests and the training ladder. Freeze outcome-independent decisions before inspecting results.
7. Assess both the primary effect and the mechanism prediction. A performance gain without mechanism evidence supports a narrower empirical claim, not a causal explanation. A null result may be inconclusive if power or implementation validity is insufficient.

## Candidate card

- Observed failure / artifact:
- Hypotheses H1, H2, confound H0:
- Mathematical formulation / assumptions:
- Intervention and simpler control:
- Predictions by hypothesis / falsifier:
- Nearest prior art / distinction / search limits:
- Decisive comparison, cost, uncertainty, stop rule:
- Decision and next action:

Before GO, challenge the strongest alternative explanation. If a separately authorized reviewer is available, give it the evidence and rubric without anchoring it to the proposed conclusion. Reconcile disagreements by additional evidence, not by averaging confidence scores. Otherwise label the critique self-review.
