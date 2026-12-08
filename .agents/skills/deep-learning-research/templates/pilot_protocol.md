# Locked pilot protocol

Status: DRAFT / LOCKED / COMPLETED

## Question and evidence
- Project / contribution type:
- Documented failure / unmet objective:
- Primary sources (URL, section/table, numbers):
- Nearest prior art and remaining gap:
- Falsifiable hypothesis and alternative explanation:
- What result would make us stop:

## Resources and reproducibility
- Dataset/version/license/actual files/size:
- Split manifest and independent grouping:
- Code commit / environment:
- Model/checkpoint/hash / loading evidence:
- Smoke-test log / benchmark throughput / peak VRAM:
- Resource status (VERIFIED/UNVERIFIED/BLOCKED):

## Decision card (minimum decisive experiment)
- Decision this pilot informs (continue / stop / pivot / choose variant / support claim):
- Outcome map: if [result] → [action]; if [result] → [different action]; if unclear → [one bounded follow-up or stop]:
- Cheaper experiment considered and why it cannot decide this:
- Pre-mortem: three most likely rejection reasons and the control or check answering each:
- Fairness matrix attached (references/experiment-design.md §B): yes / no
- Training ladder L0–L4 passed for every arm (commit/config hash):

## Design (freeze before evaluation)
- Training data and development evaluation data:
- Held-out final test (not used for selection):
- Primary metric, implementation, direction and aggregation:
- Secondary metrics / acceptable regressions:
- Strong baseline and simple alternative:
- Proposed intervention and confound controls:
- Initialization, data access, effective batch, steps, tuning budget, seeds:
- Sample count / selection rule / independent groups:
- Practical effect size and justification:
- Uncertainty method, estimand and grouping:
- GO rule:
- NO-GO rule (including required precision):
- INCONCLUSIVE rule:
- BLOCKED rule:
- Divergence/futility/time stopping rule:
- Lock date and config hash:

## Budget
| Stage | Limit | Actual | Result artifact |
|---|---:|---:|---|
| Setup/audit | | | |
| Q0 reproduction | | | |
| Q1 mechanism/headroom | | | |
| Q2 method pilot | | | |
| Analysis | | | |
| Total | | | |

## Results (fill after execution)
- Actual completed runs and deviations:
- Baseline and proposed result with units:
- Paired effect, uncertainty, independent group count:
- Regression/cost metrics:
- Evidence artifacts and raw prediction paths:
- Decision and justification:
- Next minimal action or stop:

Changes after lock must be versioned and labeled exploratory; never retroactively change the original gate.
