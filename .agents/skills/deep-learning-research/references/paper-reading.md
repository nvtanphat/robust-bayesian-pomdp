# Paper Reading Protocol — From Literature to Trainable Experiments

Read this reference when selecting a topic, assessing novelty, reproducing a baseline, borrowing a method, or reviewing a manuscript. This is an operational procedure, not a request to summarize abstracts. Read only the depth needed for the current decision, but never claim full-paper verification from snippets.

Hard rule: never cite a paper, or quote a number from it, unless you opened it in this session or the project ledger records the exact location you read. Model memory is a source of search queries, not of evidence. Titles, authors, years and venues recalled from memory are often wrong; look them up.

## A. Define the search before searching

Record the task, dataset/domain, model family, intended contribution, target metric and constraints. Formulate one or two questions the reading must answer. Example: "Which published failure of small-object detection under fixed resolution remains after current augmentation and multiscale methods? Can it be reproduced and improved under 16 GB VRAM?"

Search using combinations of (task + failure/limitation), (task + robustness/negative transfer/error analysis), (mechanism + competing method), (dataset + baseline), (method + official implementation/checkpoint), and (proposed gap + solution synonyms). Search against your preferred idea as actively as for it. Include foundational work, nearest technical competitors, recent papers, and follow-ups; verify current publication dates rather than assuming a fixed year cutoff. Search by citations forward/backward where accessible. Use primary venues, publisher/proceedings pages, arXiv, and official code/data repositories; search summaries are discovery aids only.

Search tools (use what the environment can reach; every hit is a lead until opened):
- **Semantic Scholar Graph API:** relevance search, title match, and reference/citation lists for backward and forward snowballing. `scripts/s2_search.py` writes deduplicated CSV and can append to the search ledger.
- **arXiv API and listings** for preprints and version history; **OpenAlex** and **Crossref** for metadata and DOIs; **DBLP** for clean computer-science BibTeX.
- **OpenReview:** public reviews and meta-reviews, where a venue publishes them, are among the best sources of documented weaknesses and missing controls. Reviewer statements are opinions to verify.
- **Hugging Face Papers, model and dataset hubs**, and official GitHub repositories for code, checkpoints, dataset cards and licenses.
- **Papers with Code was shut down in July 2025** and its leaderboards are no longer maintained. Build comparison tables from the papers themselves under matched settings, citing the table you read.
- General web search and AI summaries are for discovery only; take every cited fact from the primary source.

Maintain a search ledger (`templates/search_ledger.csv`): date, query, source, filters, results, candidates kept, exclusion reasons, unresolved searches. Do not claim systematic-review completeness without a reproducible search and screening protocol. If the user wants a quick targeted review, label it as such. As an adjustable starting point, screen 10–20 abstracts/records, deeply read 3–6 closest papers, then expand only if uncertainty about novelty or implementation remains. Counts are planning guidance, not quality criteria. Stop screening when the same nearest methods recur and the relevant gap is adequately checked, or when the reading budget is reached; document residual uncertainty.

## B. Three-pass reading procedure

### Pass 1 — Triage (roughly 3–8 min per candidate)

1. Confirm title, authors, date/version, venue or preprint status, DOI/arXiv identifier, and whether the paper has a correction or later version. Deduplicate preprint/conference/journal variants; they are not independent confirmations.
2. Read abstract, introduction/contributions, conclusion, key tables/figures and stated limitations if available. Identify the exact task, input/output, data, contribution and relevant failure or trade-off.
3. Find official code/checkpoint/data links. Record apparent availability, not verified runtime status.
4. Label CORE (closest evidence/competitor), SUPPORT (background/independent evidence), EXCLUDE (irrelevant or duplicative), or UNVERIFIED (insufficient text/access). Save the reason. Abstract-only screening is acceptable here, not in the final evidence gate.

### Pass 2 — Technical and evidence reading (roughly 15–40 min per core paper)

Read the full method, experimental setup, relevant result tables, ablations, limitations and linked supplement. If a PDF is available, inspect the actual page images for equations, tables, plots, architecture figures and ambiguous extracted text. Use text extraction/search to navigate, not as a substitute for visual verification. Check table footnotes, legends, axes, units, metric direction, row/column definitions and whether the best entry is actually the claimed baseline. Do not guess hidden or unreadable content.

For each section, extract the following:

| Section | Required extraction |
|---|---|
| Abstract / Introduction | Problem, claimed contributions, importance, scope; treat as author claims until checked. |
| Related work | Closest competing method, distinctions, alternative terminology, cited primary sources; do not inherit novelty claims uncritically. |
| Problem formulation | Input/output, task distribution, supervision, objective, assumptions, constraints and inference-time information. |
| Method | End-to-end data flow, tensor shapes, architectural changes, trainable/frozen modules, equations, losses, hyperparameters, train/inference differences. |
| Experiments | Dataset versions, splits, sample/group counts, preprocessing, augmentation, metrics, backbone/pretraining, optimizer/schedule, budget, seeds, model selection, baselines and evaluation protocol. |
| Results | Exact relevant values and units, absolute/relative effects, condition/split, variation, compute, regressions and exceptions; record table/figure/page. |
| Ablations | What changed, which comparator, what remained fixed, interaction/order effects, statistical uncertainty, whether the evidence isolates the claimed component. |
| Failure cases / Limitations | Observed failures, explicit limitations, missing controls, untested conditions, negative results and boundaries of generalization. Separate these categories. |
| Appendix / Supplement | Missing implementation details, additional ablations, preprocessing, hyperparameters, per-seed results, cost and limitations. |
| Code / Data | Official repo and commit, actual config path, download assets, dataset schema and evaluation entrypoint; record what still requires execution. |

#### Read the model as a trainable system

For a method paper, reconstruct the forward pass from raw inputs to outputs. Define each equation's symbols, shapes, operations, normalization, masks, reductions and coefficients where stated. Distinguish mathematical objective from actual optimization implementation. Trace gradient flow: which tensors are detached, which parameters receive gradients, whether auxiliary heads are training-only, and what is required at inference. Check whether claimed parameter/latency savings exclude training-only or external components. Map each key equation to code functions/config keys if available. Do not fill missing details from intuition without labeling them assumptions.

Produce concise pseudocode for training and inference, including batch construction, data transformations, loss terms and update steps. Highlight ambiguities that could change reproduction. Never copy a complete implementation merely to paraphrase a paper; link to source and respect its license.

#### Read results like a reviewer

- Compare the same dataset, split, metric implementation, backbone, data access, resolution/length, pretraining, evaluation and tuning budget. If these differ, state the comparison is unmatched.
- For percentage metrics, distinguish percentage points from relative change. Report denominator and direction; calculate changes from original values rather than authors' rounded prose when practical.
- A reported mean without seed count, dispersion or statistical design is not evidence of significance. A single table row does not establish a causal mechanism. A negative result under one condition does not establish universal failure.
- Distinguish error share from error rate; distinguish predictive correlation from causal explanation. For group-correlated examples, identify actual independent units.
- Read both the strongest competitor and the simplest baseline. Check whether gains disappear when data, compute, continued training or tuning are matched. Identify the strongest evidence against your proposed gap.
- Distinguish a published result, the authors' interpretation, your interpretation, an untested hypothesis, and a local reproduction. Never treat a paper's reported score as your own measured baseline.

### Pass 3 — Reproduction reconstruction (core baseline and nearest competitors only)

Trace paper → supplement → official repository → pinned commit/config → data/checkpoint → training/evaluation commands. Prefer original code; check whether release tags, model versions and preprocessing match the paper, inspect open/closed GitHub issues for known reproduction bugs, and verify actual train/eval entrypoints directly (README commands often drift from `main`). If the repo differs from the paper, document the conflict and which version is used. Identify exact command, hardware, dependencies, file layout and expected outputs. Check licenses for reuse/distribution. Record missing settings as UNKNOWN, not default guesses presented as official.

Write a reproduction recipe that another agent can execute: prerequisites; data URL and expected real files/splits; checkpoint release and load path; preprocessing; commands; expected metric and tolerance; hardware and measured or estimated runtime; smoke checks; known deviations; failure reproduction protocol. Actual resource verification and GPU use are G1/G2 tasks. Do not spend GPU at G0 without authorization or claim a checkpoint is loadable based on a link.

## C. Evidence extraction and claim provenance

Use `templates/paper_evidence_card.md` for each core paper and `templates/literature_matrix.csv` for cross-paper comparison. Keep one matrix row per relevant result or claim, not just one row per paper when settings differ. Each important numerical claim must point to a specific section/table/figure/page in the version actually read, with link and access status. For source code use commit/path/function/line when available. For plots, label visually estimated values as estimates; do not manufacture precision. Quote sparingly; paraphrase with citations.

Evidence classes:
- PUBLISHED-MEASURED: direct result from paper; not independently verified locally.
- AUTHOR-INTERPRETATION: authors' explanation, hypothesis, or claim.
- INFERRED: your reasoning from evidence, with explicit assumptions.
- LOCAL-REPRODUCED: actual local run with artifact, config and metric provenance.
- PROPOSED: experiment, method, threshold or expected outcome not yet measured.
- UNVERIFIED: full text, relevant result, or implementation details inaccessible/unconfirmed.

Evidence access levels: metadata-only, abstract-only, partial full text, full relevant sections inspected, code/data inspected, runtime verified. These are distinct from resource status. If paywalled, look for lawful author preprints, accepted manuscripts, institutional repositories and official supplements. If still inaccessible, state exactly which conclusions cannot be verified. Do not circumvent access controls or fabricate missing data. Do not disclose private project material in external search queries.

## D. Synthesize a research gap, not a stack of summaries

1. Compare studies by comparable conditions, not raw leaderboard ranks. Identify consensus, contradictions, trade-offs and evidence strength. Where findings conflict, check differences in population, data, preprocessing, metric, training and model selection before synthesizing.
2. Create a nearest-prior-art table: what each work solves; how it solves it; strongest result; conditions where it succeeds/fails; what remains unresolved; how the proposed contribution differs. Include competing methods that might eliminate the gap with a simple change.
3. Classify the candidate gap: documented failure, unresolved trade-off, missing empirical evidence, theoretical limitation, or proposed mechanism. An untested setting is not automatically a significant gap. Distinguish author-stated limitations from your own inferred gaps.
4. Seek independent corroboration (different research groups and/or data where appropriate). A repeated citation or multiple versions of one paper do not count as independent evidence. If no corroboration exists, mark lower confidence and decide whether reproduction is worth the bounded cost.
5. Attempt to falsify novelty with targeted searches for alternative names, recent follow-ups, benchmark submissions and existing straightforward methods. Absence in a search is not proof of global novelty. State search scope and date.
6. Formulate a precise gap in one sentence: under [specific condition], [current methods] exhibit [documented limitation/trade-off], while [nearest prior art] has not demonstrated [specific capability] under [fair comparison/constraint]. Cite supporting evidence. Do not assert a causal root cause unless evidence supports it.
7. Define research question, measurable hypothesis or empirical objective, competing explanation, practical effect size rationale and disconfirming evidence. For efficiency/data-centric/diagnostic work, a clear trade-off or empirical question can suffice without an invented mechanism.

Reject candidates when the relevant failure is not supported, nearest work already addresses the exact contribution, prerequisites are unavailable, the intervention is not identifiable, or the budget is unsuitable. If access is incomplete, mark UNVERIFIED rather than reject solely on uncertainty. Rank at most three candidates and select at most one qualified route. No forced winner.

## E. Translate reading into a training plan

For the selected candidate, generate a handoff with:
1. One-sentence gap and citations, one research question, contribution type and prospective claims.
2. Baseline paper, exact reproduction recipe, dataset/split, weights, config, metric and failure target.
3. Smallest experiment that reproduces the published failure/trade-off, with measured runtime smoke test planned first.
4. One bounded headroom/mechanism test only if needed, strongest alternative explanation and appropriate control.
5. Minimal proposed method only after evidence allows; describe training/inference changes, gradient flow, loss/data changes, and comparable baselines.
6. Fairness matrix (data, steps, capacity, effective batch, tuning budget, pretraining, evaluation, compute); note intentional trade-offs.
7. Proposed GO/NO-GO/INCONCLUSIVE/BLOCKED criteria; freeze after baseline evidence and before examining pilot evaluation results. Do not impose arbitrary universal gains.
8. Budget, expected artifacts, unresolved dependencies and exact next gate. Cite the source of every reused hyperparameter; mark chosen defaults as local decisions.

Use `templates/pilot_protocol.md` for the actual preregistration. Do not launch training as a side effect of reading a paper. If tools permit only reading, deliver the recipe and mark runtime verification pending.

## F. Required reading deliverables and exit checklist

- Search ledger (`search_ledger.csv`) and shortlist/exclusion reasons.
- Evidence cards for core papers and cross-paper literature matrix.
- Nearest-prior-art comparison, with explicit novelty uncertainty and contrary evidence.
- Baseline reproduction recipe with unknowns and resource status.
- A single recommended next gate/action (or none), estimated cost labeled as such, and the most important reviewer risks.

Before reporting G0 GO, check: primary relevant evidence read; numbers and citations traceable; strongest competing method considered; unsupported claims labeled; candidate feasibility assessed without faking execution; proposed novelty differentiated; no more than one selected route. G0 GO only authorizes G1 resource verification, not training or publication claims.
