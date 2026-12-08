import csv
from pathlib import Path

csv_p = Path("research/literature/LITERATURE_REVIEW.csv")
bib_p = Path("research/literature/REFERENCES.bib")

rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
fields = list(rows[0].keys())
existing_ids = {r["id"] for r in rows}

NEW = [
    {
        "id": "LacosteJulien2011",
        "title": "Approximate inference for the loss-calibrated Bayesian",
        "authors": "S. Lacoste-Julien, F. Huszar, Z. Ghahramani",
        "year": "2011",
        "venue": "AISTATS (PMLR 15, pp. 416-424)",
        "identifier": "Not Reported",
        "publication_status": "Published (Conference)",
        "research_problem": "Task-agnostic approximate Bayesian inference (VI/EP) can yield suboptimal decisions under asymmetric task loss",
        "methodology": "Loss-calibrated variational inference maximizing utility-weighted lower bound over posterior approximations",
        "bayesian_formulation": "Maximizes E_q[log p(y,theta)/q(theta) + log max_h E_{p(y*|theta)}[u(y*,h)]]",
        "dataset_env": "Classification and asymmetric decision benchmarks (full details Not Verified)",
        "baselines": "Standard VI / EP",
        "protocol": "Decision-loss comparison on finite-action tasks",
        "hyperparameters": "Variational family parameters (Not Verified)",
        "metrics": "Expected task loss / utility",
        "quantitative_results": "Outperforms standard KL-VI on asymmetric decision losses (exact numbers Not Verified)",
        "compute_requirements": "Not Reported",
        "limitations": "Finite discrete actions and static batch inference; no sequential SMC or observation misspecification",
        "source_code": "Not Reported",
        "evidence_location": "AISTATS 2011 PMLR 15 pp. 416-424 (secondary verified via Kusmierczyk2019 & Cobb2018)",
        "verification_status": "Metadata + Formulation Verified via Secondary Primary Texts; Original PDF Not Locally Inspected",
    },
    {
        "id": "Cobb2018",
        "title": "Loss-Calibrated Approximate Inference in Bayesian Neural Networks",
        "authors": "A. D. Cobb, S. J. Roberts, Y. Gal",
        "year": "2018",
        "venue": "arXiv",
        "identifier": "arXiv:1805.03901",
        "publication_status": "Preprint (arXiv)",
        "research_problem": "Task-agnostic BNN variational posteriors ignore asymmetric downstream decision costs",
        "methodology": "Loss-calibrated ELBO via Jensen bound on expected utility for BNNs with MC dropout / VI",
        "bayesian_formulation": "L_LC = L_VI + E_q[log sum_h ...] calibrating posterior around decision boundaries",
        "dataset_env": "Asymmetric classification / medical & safety-critical BNN benchmarks",
        "baselines": "Standard VI BNN, MC dropout",
        "protocol": "Asymmetric cost matrices on synthetic and real datasets",
        "hyperparameters": "Dropout rate, utility matrix U",
        "metrics": "Expected decision loss / cost",
        "quantitative_results": "Reduces expected decision cost vs standard VI under asymmetric utilities (exact tables in PDF)",
        "compute_requirements": "GPU BNN training (exact specs Not Verified)",
        "limitations": "Static supervised BNN classification; not sequential state-space filtering or POMDPs",
        "source_code": "Not Reported",
        "evidence_location": "arXiv:1805.03901: Sec 1-3, p.2 (12-page PDF inspected)",
        "verification_status": "Full Text Inspected (12-page arXiv PDF)",
    },
    {
        "id": "Kusmierczyk2019",
        "title": "Variational Bayesian Decision-making for Continuous Utilities",
        "authors": "T. Kusmierczyk, J. Sakaya, A. Klami",
        "year": "2019",
        "venue": "NeurIPS",
        "identifier": "arXiv:1902.00792",
        "publication_status": "Published (Conference)",
        "research_problem": "Extending loss-calibrated variational inference from discrete actions to continuous utility/decision spaces",
        "methodology": "Reparameterized loss-calibrated VI for continuous utilities analyzing linear utility shift invariance (beta -> 0)",
        "bayesian_formulation": "E_q[log(beta + alpha int p(y|theta,D)u(y,h)dy)] + ELBO (Sec 3.1, p.4)",
        "dataset_env": "Continuous regression and user-preference prediction benchmarks",
        "baselines": "Standard VI",
        "protocol": "Held-out expected continuous utility evaluation",
        "hyperparameters": "Utility shift beta, scaling alpha",
        "metrics": "Expected utility, predictive log-likelihood",
        "quantitative_results": "Improves Bayes-optimal continuous decisions while remaining close to standard VI (Fig 1, Sec 6.2)",
        "compute_requirements": "Gradient-based VI",
        "limitations": "Assumes well-specified likelihood p(y|theta); static batch setting rather than robust SMC filtering",
        "source_code": "Not Reported",
        "evidence_location": "arXiv:1902.00792 / NeurIPS 2019: Sec 2.2-3.1, Fig 1 (pp.2-4) (11-page PDF inspected)",
        "verification_status": "Full Text Inspected (11-page arXiv PDF)",
    },
    {
        "id": "Ma2020_DPFRL",
        "title": "Discriminative Particle Filter Reinforcement Learning for Complex Partial Observations",
        "authors": "X. Ma, P. Karkus, D. Hsu, W. S. Lee, N. Ye",
        "year": "2020",
        "venue": "ICLR",
        "identifier": "arXiv:2002.09884",
        "publication_status": "Published (Conference)",
        "research_problem": "Generative observation models in particle-filter RL waste capacity on task-irrelevant observation features",
        "methodology": "End-to-end differentiable particle filter with learned observation-conditioned transition f_trans and discriminative compatibility f_obs trained via RL loss",
        "bayesian_formulation": "h_t^i ~ f_trans(h_{t-1}^i, a_t, o_t), w_t^i propto f_obs(h_t^i, o_t) w_{t-1}^i (Eqs 3-5, p.4)",
        "dataset_env": "Visual continuous POMDP navigation and Atari flickering benchmarks",
        "baselines": "DVRL, RNN/LSTM RL, QMDP-net",
        "protocol": "End-to-end RL training and evaluation returns",
        "hyperparameters": "Particle count K, soft-resampling alpha, MGF features m",
        "metrics": "Episode return",
        "quantitative_results": "Outperforms DVRL on complex visual partial observations (exact tables in PDF)",
        "compute_requirements": "GPU RL training",
        "limitations": "Replaces exact likelihood with learned discriminative network; does not preserve calibrated Bayesian uncertainty or test exogenous sensor corruption",
        "source_code": "https://github.com/Yusufma03/DPFRL",
        "evidence_location": "arXiv:2002.09884 / ICLR 2020: Sec 3, Figs 1-2, Eqs (1)-(5) (pp.2-4) (18-page PDF inspected)",
        "verification_status": "Full Text + Official GitHub Link Inspected (18-page arXiv PDF)",
    },
]

added = 0
for item in NEW:
    if item["id"] not in existing_ids:
        rows.append(item)
        added += 1

with csv_p.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

# Append BibTeX entries if missing
bib_txt = bib_p.read_text(encoding="utf-8")
for item in NEW:
    if f"{{{item['id']}," not in bib_txt:
        etype = "inproceedings" if item["publication_status"] == "Published (Conference)" else "article"
        venue_key = "booktitle" if etype == "inproceedings" else "journal"
        extra = f"  eprint = {{{item['identifier'].replace('arXiv:', '')}}},\n  archivePrefix = {{arXiv}},\n" if item["identifier"].startswith("arXiv:") else ""
        bib_txt += (
            f"\n@{etype}{{{item['id']},\n"
            f"  title = {{{item['title']}}},\n"
            f"  author = {{{item['authors']}}},\n"
            f"  year = {{{item['year']}}},\n"
            f"  {venue_key} = {{{item['venue']}}},\n"
            f"{extra}"
            f"}}\n"
        )
bib_p.write_text(bib_txt, encoding="utf-8")
print(f"Added {added} papers; total CSV rows = {len(rows)}")
