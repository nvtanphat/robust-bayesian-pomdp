# [Survey / Literature Review Title]

- **Review Type:** Systematic / Scoping / Narrative Survey / Thesis Chapter
- **Search Cutoff & Window:** [YYYY-MM-DD to YYYY-MM-DD, executed on YYYY-MM-DD]
- **Databases Searched:** [Semantic Scholar, arXiv, DBLP, ACL Anthology, IEEE, ACM, OpenAlex]
- **PRISMA / Reproducible Screening:** Yes / Scoping-only (disclose limits)

## Abstract
- **Background & Scope:**
- **Objectives (`RQ`s):**
- **Methods:** [Sources, search date, eligibility criteria, screening & validity appraisal]
- **Results:** [N distinct studies (M reports) included; main thematic clusters]
- **Key Gaps & Conclusions:**

## 1. Introduction
- **1.1 Motivation & Scope:** Why this synthesis is timely; comparison with prior surveys (what newer works or axes they miss).
- **1.2 Research Questions (`RQ1..RQk`):**

## 2. Review Methodology (omit PRISMA counts if narrative-only, keep search log)
- **2.1 Search Strategy & Queries:** Reference `search_ledger.csv` (exact strings, dates, filters).
- **2.2 Inclusion & Exclusion Criteria:**
  - *Include:*
  - *Exclude:*
- **2.3 Screening & Study-to-Report Reconciliation:**
  - Identified: `n=` | Duplicates removed: `n=` | Screened: `n=` | Excluded (title/abstract): `n=`
  - Reports sought: `n=` | Not retrieved: `n=` | Full-text assessed: `n=` | Excluded (with reasons): `n=`
  - Included reports: `n=` | Distinct studies (after linking preprints + archival versions): `n=`
- **2.4 Quality & Validity Appraisal Criteria:** Split/leakage hygiene, baseline parity, seed dispersion, code/checkpoint availability, access level (full-text vs abstract).

## 3. Taxonomy & Thematic Synthesis
*(Organize by theme/mechanism/problem—NOT sequential paper-by-paper summaries.)*

### 3.1 Proposed Taxonomy
*(Tree, diagram, or summary table grouping all included studies by mechanism, supervision, and assumptions.)*

### 3.2 Theme 1: [Name]
*(Within the theme, compare across studies rather than listing isolated abstracts, while explicitly stating for each work: what they targeted, how they did it, what results they got, and what limitations remain.)*
- **What problems this cluster targets:**
- **How methods work (mechanisms, assumptions, datasets/splits):**
- **Results achieved (exact metrics ± SD/CI vs baselines, compute cost):** *(flag unmatched splits/backbones/compute)*
- **Limitations, failure regimes & missing controls:**
- **Representative comparison:**

| Study (Year, Venue) | Problem / Objective | How They Did It (Mechanism & Setup) | Results (Dataset/Split, Metric ± SD/CI vs Baseline, Cost) | Limitations & Failure Cases | Code / Access & Validity |
|---|---|---|---|---|---|
| | | | | | |

### 3.3 Theme 2: [Name]
*(Repeat structure; add Theme 3..k as needed.)*

## 4. Cross-Cutting Benchmark, Compute & Reproducibility Audit
- **Evaluation fragmentation:** Differing splits, metrics, or post-processing across papers.
- **Compute & resource profile:** Training/inference cost trends, low-resource feasibility.
- **Reproducibility status:** Share of studies with released code, checkpoints, and multi-seed results.

## 5. Open Problems & Research Gaps
- **Sparse evidence:**
- **Inconsistent findings:**
- **Methodological weaknesses:**
- **Actionable future directions (tied to `RQ`s):**

## 6. Review Limitations & Threats to Validity
- Search cutoff date, database/language coverage, preprint vs peer-reviewed status, single-screener or partial-access limitations.
