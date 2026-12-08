# Research operating modes

Select the smallest scope matching the request. Explicit user constraints and existing project decisions override defaults. Ask only when a missing decision prevents safe or valid work; otherwise proceed with bounded, reversible tasks and report assumptions.

| Mode | Scope | Expected output |
|---|---|---|
| QUICK | Explain or inspect one issue; no project initialization | Answer with evidence and uncertainty |
| SURVEY | Literature and evidence synthesis | Search ledger, taxonomy, gaps and source locators |
| IDEATION | G0–G3 as applicable | Ranked candidates, competing hypotheses and decisive tests |
| REPRODUCTION | G1–G2 | Protocol comparison, verified run or conditional plan |
| EXPERIMENTAL | Applicable gates G0–G7 | Versioned protocol, artifacts and decisions |
| AUDIT | Existing code, claims, metrics and protocols | Severity-ranked findings with locators and fixes |
| MANUSCRIPT | Evidence-backed writing or review | Scoped draft/review, unresolved claims and citations |

## Permissions and effort

Record applicable choices in `research/STATE.md` or `research/config.yaml` (copied from `templates/research_config.yaml`) when working on a long-lived project. Read-only local inspection is the default; modify source files only when requested/authorized, keep original evidence. Public literature lookup is allowed when requested and tools permit; do not send unpublished titles, claims, private identifiers, logs or datasets to external APIs without permission. Review scripts before executing third-party code. Never infer authorization for paid API calls, training jobs, held-out access, external uploads, or publication from a gate pass. User may pre-authorize a bounded run plan and budget; approval must cover its specific actions. Stop when budget or permissions are exhausted. Use no-tool conditional plans when execution is unavailable.

For quick work do not force arbitrary numbers of papers, ideas, reviewers or runs. For deep work agree or record limits on search scope, compute, number of review rounds and required artifacts. Report whether an independent reviewer was actually available; a second self-review is not independent evidence.
