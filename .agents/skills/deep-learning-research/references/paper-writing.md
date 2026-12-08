# Paper Writing, Internal Review and Submission (G7)

Read this before drafting a manuscript, rebuttal or camera-ready. A paper is a compressed, honest argument from evidence. Write it from the claim-to-evidence matrix, never from memory of what the results "roughly" were.

## A. Entry requirements

Do not start full drafting until these exist (draft an outline earlier if useful):

- `paper/claims.csv` (from `templates/claim_evidence_matrix.csv`): each intended claim, its evidence class, artifact or source, metric, value, uncertainty, independent units and support status.
- Locked final results with raw predictions and `metrics.json` per run, listed in the run ledger.
- A verified bibliography (`paper/refs.bib`, checked by `scripts/verify_bib.py`).
- The target venue's call for papers, template and checklist, read from the official site.

## B. Claim types and the evidence each needs

| Claim | Minimum evidence |
|---|---|
| "X improves Y" | Matched comparison against strong and simple baselines, several seeds or an interval over independent units, effect larger than variation |
| "Significant" | A stated statistical procedure appropriate to the design, on independent units; otherwise do not use the word |
| "State of the art" | Same dataset, split, metric implementation and protocol as the compared published results, which you have opened and cited; dated |
| "First to ..." | Documented targeted search (dates, queries, synonyms, follow-ups) in the search ledger; prefer "to our knowledge" with scope |
| Causal / mechanism | Intervention or adequate causal design with confound controls; visualizations only illustrate |
| Efficiency | Same hardware, precision, batch and timing scope; report memory, latency or throughput and quality together |
| Generalization | Held-out domains, sites, speakers or datasets not used for any selection |

Downgrade wording to match evidence: "improves" → "improves on the evaluated benchmark", "outperforms" → "is competitive with", "explains" → "is consistent with".

## C. Section by section

- **Title and abstract.** Problem, gap, approach, the main quantitative result with its comparator and uncertainty, and scope. No numbers that are not in a table.
- **Introduction.** Problem and why it matters → what current methods do and where they fail (cited evidence, ideally including your reproduction) → the question → the approach → 2–4 contributions, each pointing to the section and table that supports it.
- **Related work.** Organize by approach, not as a list of summaries. For each group of nearest work, state fairly what it achieves and the specific difference from yours. Include the strongest competitor even if it weakens the story.
- **Method.** Notation, data flow, equations, algorithm or pseudocode, trainable vs frozen parts, training vs inference differences, complexity and parameter count.
- **Experimental setup.** Dataset versions, splits and independent units, preprocessing, augmentation, baselines and how each was tuned, hyperparameters with their source, seeds, checkpoint selection rule, hardware, software versions and compute cost. Enough for someone else to rerun.
- **Results.** Main table against strong and simple baselines with mean ± dispersion or intervals and the number of seeds; targeted ablations that isolate each claimed component; cost table; robustness or out-of-distribution slices; failure cases and qualitative examples chosen by a stated rule, not cherry-picked.
- **Limitations.** Real ones: settings not tested, assumptions, compute limits, single-dataset evidence, metric limitations. Reviewers trust papers that state them.
- **Ethics, data and licenses.** Data rights, consent or de-identification where relevant (especially medical and speech data), licenses of datasets, code and checkpoints, potential misuse.
- **Reproducibility statement and AI-use disclosure** as the venue requires.

## D. Numbers, tables, figures and prose discipline

- Generate LaTeX or Markdown tables deterministically via a single script (e.g. `paper/build_tables.py`) reading `runs/*/metrics.json`; never type measured values by hand. Re-run the generator after any change.
- State metric direction (↑/↓), units, decimals consistently, and whether changes are absolute points or relative percent.
- Bold "best" only when the difference exceeds the reported uncertainty, or say that differences are within noise.
- Generate core ML figures (learning curves with seed dispersion bands, ablation/Pareto frontier plots, error-slice heatmaps) directly from saved logs/`metrics.json` by script, using colorblind-safe palettes, vector PDF/SVG, readable print-size labels, axis units, and self-contained captions. Build diagrams locally (`matplotlib`, `TikZ`, `Mermaid`, `graphviz`); never send unpublished manuscripts or data to external diagram/AI tools.
- Before finishing, search the manuscript for every number and confirm it against an artifact or a cited source location.
- **Anti-slop:** Cut formulaic openers (*"In recent years..."*, *"With the rapid development of..."*), empty hype (*"novel paradigm"*, *"groundbreaking"*, *"sheds light on"*), meta-narrative (*"In this subsection, we discuss..."*), coined fake-component labels (*"verification pipeline"*, *"safeguard layer"*), cue colons (*"The key insight is: ..."*), defensive apologies (*"our modest attempt"*), and vague size words (*"extensive experiments"*, *"substantial gain"*). Replace size words with exact counts/numbers, or insert `[[EVIDENCE: what is needed]]` if missing—never guess plausible values.
- **Invariant lock & consistency:** When revising prose, keep all numbers, math blocks, `\cite{}`, `\ref{}`, `\label{}`, theorem assumptions, and genuine uncertainty qualifiers verbatim. Unify symbols, dataset/method names, hyperparameters, and reported metrics across Abstract, Intro, Method, Tables, and Conclusion.

## E. Citations

- Get BibTeX from DBLP, the publisher, Crossref or arXiv pages, never generate it. Upgrade `arXiv` preprints to the accepted archival conference/journal entry when published; never fabricate volume/pages for online-first papers.
- Run `python scripts/verify_bib.py paper/refs.bib --strict` for authorized public metadata. Resolve every non-VERIFIED status by checking the primary source; retain manual verification records for offline/API failures. VERIFIED covers approximate title, first author and year only; independently check complete author list, venue, identifiers, exact version and cited claim. Do not treat missing index results as evidence of fabrication.
- Open every cited source and confirm it actually supports the specific sentence. Do not cite a paper for a claim you saw only in another paper's related work.
- Paraphrase. Do not copy sentences from sources or from your own previous publications without disclosure; run a similarity check if the user has a tool for it.

## F. Independent internal review (own draft)

Use `templates/internal_review.md` for pre-submission self-review of your own draft (for third-party confidential manuscripts, require explicit authorization and venue AI-policy clearance first). Best done by a fresh agent or subagent given only the draft, the claims matrix, and the venue's review criteria, not the drafting conversation. The reviewer must:

1. Summarize the claims in its own words; mismatches with the authors' intent reveal unclear writing.
2. Score soundness, significance, novelty against named prior work, clarity, reproducibility and ethics.
3. List major weaknesses with locations and what would resolve each, and the questions a real reviewer would ask.
4. Audit each contribution claim against `claims.csv`.

The drafting agent then responds to each major weakness with existing evidence, a bounded new experiment under the same locked protocol (new protocol version, labeled), a narrower claim, or a stated limitation. Cap the review–revision loop explicitly (e.g., at most 2–3 rounds), stopping once zero `Critical` weaknesses remain or budget is exhausted.

## G. Pre-submission checklist

- [ ] Scope, page limit, template, font and margin rules of the venue respected (cut words, not formatting).
- [ ] Anonymity for double-blind venues: no names, acknowledgements, grant numbers, self-identifying links or metadata; anonymized code link; self-citations in third person.
- [ ] Every number traced to an artifact or cited location; tables regenerated from final results.
- [ ] Bibliography verified; every citation supports its sentence.
- [ ] Scoop check: nearest-prior-art searches rerun for papers newer than the last search date; novelty statements updated.
- [ ] Venue checklist (for example a reproducibility or paper checklist) answered truthfully.
- [ ] Dual-submission and preprint policies checked; AI-assistance disclosed as the venue requires.
- [ ] Dataset, code and checkpoint licenses allow the use and any release.
- [ ] Supplementary material and code package build and run from a clean environment.
- [ ] The user has read the final PDF and approves submission. The user submits.

## H. Rebuttal and revision

- Build a numbered response matrix (`Comment ID → Core Concern → Type [new experiment / clarification / scope] → Action → Exact Manuscript Location`), answering most important points first. Thank reviewers once at the top (avoid repetitive praise on every item).
- Run new experiments only within the remaining budget and under the same protocol; label them as added during review.
- Concede valid points and state how the camera-ready changes; do not promise analyses you cannot deliver.
- Keep `.cls`/`.sty` margins and spacing untouched (cut words, never hack formatting), and maintain a change log mapping each reviewer point to the edit made.
