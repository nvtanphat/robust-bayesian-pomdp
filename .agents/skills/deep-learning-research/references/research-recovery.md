# Bounded research recovery

Failure is evidence, not permission to change the target. Keep immutable run artifacts and prior locked protocols. Record the gate, symptom, exact artifact, failure class, alternative explanation, proposed action, estimated resource cost and required authorization in the decision log.

| Failure class | Recovery | Return gate |
|---|---|---|
| Resource unavailable | Verify access/license/version; propose a labeled proxy or stop | G1 |
| Baseline mismatch | Compare split, preprocessing, scorer, initialization, schedule; isolate one difference | G1/G2 |
| No evidence of failure | Inspect predeclared slices or abandon question; do not hunt test slices | G0/G3 |
| Mechanism unsupported | Retain negative result; formulate competing explanation or narrow claim | G3 |
| Pilot crashes | Reproduce smallest failure, write failing test, patch and rerun targeted checks | G4/L0–L4 |
| Valid pilot misses practical target | NO-GO if precise enough; otherwise INCONCLUSIVE | G5 |
| Full results contradict pilot | Report all runs; audit confounds, uncertainty and protocol deviations | G2–G6 |
| Manuscript overclaim | Narrow claim or obtain authorized additional evidence | G6/G7 |

Default: one bounded diagnostic pass for an INCONCLUSIVE decision, then report and request a new budget/decision if needed. Do not endlessly tune, rerun seeds selectively or treat failure as invalid without evidence. A changed hypothesis, dataset, primary metric or protocol requires a new version and appropriate advisor approval; previous outcomes remain visible. Do not return to development after seeing test outcomes and then reuse the same holdout as fresh confirmatory evidence. Use independent data or label new analyses exploratory.

## Completion checklist

- Original failure artifact retained; regression test when applicable.
- Fix verified by fresh targeted checks; unrelated tests run where feasible.
- New protocol/permissions recorded; budget and stopping criteria updated.
- Report unresolved risks, what was not run, and next minimal action.
