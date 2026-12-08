# Literature Review & Survey Synthesis (AI / Deep Learning)

Read this when writing a standalone **survey paper**, **systematic/scoping literature review**, or **thesis background / related-work chapter**. This extends `references/paper-reading.md` (3-pass reading, evidence classes, locator rules) and reuses `templates/search_ledger.csv`, `templates/literature_matrix.csv`, `scripts/s2_search.py`, and `scripts/verify_bib.py`.

## 1. Protocol & Eligibility (Before Screening)

Define and freeze the review scope before screening candidates:
- **Review type:** Systematic review (exhaustive reproducible search + PRISMA counts), Scoping review (map landscape/taxonomy), or Narrative survey / Related work (thematic synthesis; do not claim systematic completeness without a reproducible protocol).
- **Research Questions (`RQ1..RQk`):** Concrete questions the review answers (e.g., mechanisms, datasets/protocols, failure regimes, compute trade-offs).
- **Inclusion / Exclusion criteria:** Date window, languages, modalities/tasks, publication status (peer-reviewed vs preprints), minimum methodological/evaluation requirements (e.g., exclude abstract-only entries or unverified non-archival blog posts from quantitative comparisons).

## 2. Multi-Source Search & Reproducibility

Avoid single-source bias by combining complementary AI/CS indexes:
- **Semantic Scholar / OpenAlex / Crossref:** Relevance search plus forward/backward snowballing (`scripts/s2_search.py`).
- **arXiv (`cs.*`, `stat.ML`, `eess.AS`):** Latest preprints; check whether a peer-reviewed venue later superseded the preprint and cite the archival version when available.
- **DBLP / ACL Anthology / IEEE Xplore / ACM DL:** Authoritative venue metadata and clean BibTeX.
- **OpenReview:** Public reviews/meta-reviews for documented baseline weaknesses and missing controls.

Log **every** query string, source, date, filters, hit count, and exclusion summary in `templates/search_ledger.csv`. A review that cannot reproduce its search is not systematic.

## 3. Screening, Deduplication & Study-to-Report Linking

1. **Deduplicate records** by DOI, arXiv ID, and normalized title.
2. **Link reports to distinct studies:** An arXiv preprint, a workshop paper, and a journal extension of the same method are **multiple reports of one study**—link them in a study-to-report map so one method is not double-counted in counts or tables.
3. **Screen systematically** (`Title → Abstract → Full text`) and reconcile counts at every step (PRISMA 2020 flow):
   - `Records identified (by source)` → `Duplicates removed` → `Records screened` → `Records excluded` → `Reports sought / not retrieved` → `Full-text reports assessed` → `Reports excluded (with reasons & counts)` → `Included reports / distinct studies`.
4. Never infer eligibility or technical claims from search snippets or abstracts alone; mark inaccessible full texts explicitly as `Not retrieved` / `UNVERIFIED`.

## 4. Thematic Synthesis & Quality Appraisal

**Do NOT write disconnected paper-by-paper summaries** (*"Author A proposed X. Author B proposed Y."*), **and do NOT write vague prose without concrete study details.** Group studies into a **thematic taxonomy**, and within each theme synthesize across papers while explicitly stating **4 elements** for every included study/method (pulled from `templates/literature_matrix.csv` with exact locators):
1. **What they addressed (Problem & Objective):** Exact task, setting, or bottleneck targeted.
2. **How they did it (Method & Setup):** Core mechanism/architecture/loss, supervision & data assumptions, training/inference pipeline, datasets & splits.
3. **What results they got (Empirical Outcomes):** Exact metric values (± SD/CI, seed count), which baseline/comparator was beaten (and by how much), plus compute/latency/memory cost.
4. **What limitations exist (Weaknesses & Failure Modes):** Author-stated limitations, observed failure cases, missing controls, unmatched protocols, leakage risks, or reproducibility gaps.

**Cross-study appraisal rules:**
- **Compare like with like:** Explicitly flag when papers differ in dataset splits, backbone, pretraining, input resolution, or tuning budget (`unmatched comparison`).
- **Appraise study validity** (do not treat every paper as equal evidence): split/group leakage checked, strong & simple baselines under matched compute/tuning, multi-seed variance, released code/checkpoints, and full-text vs abstract-only access.

## 5. Gap Taxonomy & Writing

Classify identified gaps honestly without inflating novelty:
1. **Sparse evidence:** Few controlled evaluations in the target regime (domain, low-resource language, hardware constraint).
2. **Inconsistent findings:** Conflicting results caused by differing splits, preprocessing, metrics, or tuning budgets.
3. **Methodological weakness:** Missing controls, data leakage, uncalibrated metrics, or unmatched compute.
4. **Theoretical disconnect:** Empirical heuristics lacking formal boundary conditions or causal verification.

Draft using `templates/survey_outline.md`, bind quantitative claims to `templates/literature_matrix.csv` / `paper/claims.csv` with exact section/table locators, verify all citations with `scripts/verify_bib.py`, and use `templates/internal_review.md` with a genuinely independent reviewer if authorized and available; otherwise label self-review and disclose the limitation.
