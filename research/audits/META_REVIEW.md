# Meta-Review — Independent Scientific Peer Review Panel

- **Project Audited:** `robust-bayesian-pomdp` (`M2_asg_nis_dz`, `G0–G12`, `M3`, `M4`, `PS-GB-SMC`)
- **Review Inputs:** [REVIEWER_1_BAYESIAN_ML.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_1_BAYESIAN_ML.md), [REVIEWER_2_ALGORITHMIC_NOVELTY.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_2_ALGORITHMIC_NOVELTY.md), [REVIEWER_3_EXPERIMENTAL_RIGOR.md](file:///d:/Hoc-Bayesian/DOAN/research/audits/REVIEWER_3_EXPERIMENTAL_RIGOR.md)

---

## 1. Panel Score Synthesis (1–10 Scale)

| Dimension | Reviewer 1 (Bayes ML) | Reviewer 2 (Novelty) | Reviewer 3 (Exp. Rigor) | **Panel Mean** | Primary Bottleneck |
|---|---|---|---|---|---|
| **Bayesian Relevance** | 6 | 5 | 6 | **5.7** | `M2` is a causal plug-in covariance multiplier, not Bayesian posterior inference; Bayesian depth lies in diagnostics (`G5/G8/G11`, Prop. 2–4) & negative pilots. |
| **Research Significance** | 6 | 6 | 6 | **6.0** | Valid characterization of `ESS` blindness & clean-vs-robust trade-off, narrowed by 2 toy POMDPs + 1 synthetic 2D SSM. |
| **Algorithmic Novelty** | 3 | 2 | 3 | **2.7** | **Critical bottleneck:** `M2` is a combination of `Mehra1970`, `Zheng2018_RAUKF`, `Ozkan2013_MAPF`; `M3`, `M4`, `PS-GB-SMC` all failed `NO-GO`. |
| **Mathematical Soundness** | 7 | 7 | 7 | **7.0** | Prop. 1–5 algebra is sound under ideal assumptions; `g12_stats.py` parametric `t`-test distorted by `Tri seed=4` (`-5914`). |
| **Experimental Rigor** | 6 | 6 | 6 | **6.0** | `G7->G12` tuning reuse, `Tri seed=4` NI margin inflation (`33.31`), `n=3` `G9` confounding, disabled `G12` particle sensitivity. |
| **Baseline Fairness** | 5 | 5 | 6 | **5.3** | Missing upstream `RAUKF`/`MAPF`/`EMU-AMCPF`; `M2` loses on `6/8` `LD2D` regimes to simpler baselines (`B0`/`B2`/`B4`/`B5`/`B8`). |
| **Reproducibility** | 8 | 8 | 8 | **8.0** | Strongest asset: deterministic code, `16/16` unit tests, preserved raw JSONs, honest negative results. |
| **Publication Readiness** | 4 | 3 | 4 | **3.7** | **Not ready for manuscript writing.** |

---

## 2. Separate Panel Decisions

### Track A — Bayesian Machine Learning Coursework: **`MAJOR REVISION`**
*Do NOT present the current repo framing ("novel M2 method + GO for paper") directly at defense.*  
The engineering, diagnostics (`G5/G6`), posterior calibration (`G8/G11`), `G12` empirical evaluation, and disciplined falsification (`M3`, `M4`, `PS-GB-SMC`) easily exceed standard coursework execution **IF** the student repairs the scientific framing and statistical reporting first:
1. Reframe `M2_asg_nis_dz` strictly as a **plug-in adaptive covariance-scaled SMC filter** inside a **diagnostic & empirical Bayesian filtering study**, rather than claiming a novel Bayesian inference algorithm.
2. Correct terminology (`state-prediction dispersion` vs. conflating it with parameter epistemic uncertainty) and separate `Triangulation seed=4` (`-5914`) using non-parametric Wilcoxon/median/IQR statistics alongside the full `10`-seed summary.
3. Explicitly disclose `G7->G12` development–test overlap and `G9 Protocol B` (`n=3`) limitations.

### Track B — International Scientific Publication: **`NO-GO`**
*Do NOT start writing an international manuscript around `M2` or `PS-GB-SMC`.*  
- **Algorithmic track:** Unanimous **Reject** (`Novelty = 2.7/10`). Every component of `M2` (`R/\alpha_t`, predictive NIS, deadzone threshold, asymmetric EMA) is known prior art; `M2` loses to simpler baselines on `6/8` `LD2D` regimes and `5/8` `Triangulation` regimes in `G12`; `M2` degrades clean return (`-8.4%`) and active strip visits (`-49%`) under retraining; and all three extensions aimed at novelty (`M3`, `M4`, `PS-GB-SMC`) failed pre-registered benchmarks (`NO-GO`).
- **Diagnostic/Benchmark track (Hypothetical):** Even pivoting to a pure benchmark/diagnostic paper is **not ready (`Publication Readiness = 3.7/10`)** without independent held-out environments, exact upstream prior-art baselines (`RAUKF`, `MAPF`, `EMU-AMCPF`), and `10`-seed `G9 Protocol B` retraining—and still faces high desk-reject/borderline risk at selective venues.

---

## 3. Classification of Revisions & Resource Estimates

| Priority Category | Specific Action | Est. Compute Cost | Verdict |
|---|---|---|---|
| **1. Mandatory for Scientific Correctness** | - Recompute `Triangulation` `G12` stats cleanly: report `9/10` converged seeds (`0..3, 5..9`) + non-parametric Wilcoxon/median/IQR separately from diverged `seed=4` (`-5914`).<br>- Disclose `G7->G12` hyperparameter leakage (`tau_slow=1.8` tuned on `LD2D` seeds `0..2`).<br>- Rename `epi_var` in prose from "epistemic uncertainty" to "state-prediction dispersion" (reserve "epistemic" for parameter/model uncertainty). | **`0` GPU hours**<br>(`~1 hr` local CPU JSON post-processing + doc edits) | **Do before Coursework Defense** |
| **2. Mandatory to Defend Contribution** | - Strip all remaining implicit/explicit algorithmic novelty phrasing for `M2`; position the project strictly around **(i) ESS blindness & Epistemic Dilution diagnostics**, **(ii) empirical characterization of covariance scaling vs. generalized-Bayes tempering under heteroscedasticity**, and **(iii) disciplined falsification of `M3`, `M4`, and `PS-GB-SMC`**.<br>- Update `GO_NO_GO_REPORT.md` / `FINAL_CONTRIBUTIONS.md` / `README.md` so no claim exceeds what `G12` + `G11` actually support. | **`0` GPU hours**<br>(`~2 hrs` doc alignment) | **Do before Coursework Defense** |
| **3. Useful but Not Essential (Track A)** | - Run an independent unseen synthetic SSM (e.g., 4D bearings-only tracking / non-Gaussian transition) on CPU comparing `M2`, `B0`–`B8`, `RAUKF`, and `MAPF` across `M \in \{32, 128, 512\}` with calibration (`CRPS`, `cov90`) to give clean held-out evidence without `P3O` tuning overlap. | **`0` GPU hours**<br>(`~1–2 hrs` local CPU) | **Optional enrichment for Defense / Technical Report** |
| **4. Not Worth Executing** | - **Do NOT** tune `M2` or `PS-GB-SMC` hyperparameters further.<br>- **Do NOT** run new `G13/G14` Kaggle GPU sweeps to "rescue" `M2` or `PS-GB-SMC` (`est. 2.5–4.5 T4 GPU hours`).<br>- **Do NOT** attempt an international algorithmic paper submission on `M2` or `PS-GB-SMC`. | Save **`2.5–4.5` GPU hours** | **Skip (`NO-GO`)** |
