import csv
import json
from pathlib import Path

OUT_DIR = Path("d:/Hoc-Bayesian/DOAN/research")
VER_PATH = Path("d:/Hoc-Bayesian/DOAN/scratch/verified_metadata.json")

# Load existing 46 papers from build_lit_review.py without executing its file-write tail
src = Path("d:/Hoc-Bayesian/DOAN/scratch/build_lit_review.py").read_text(encoding="utf-8")
ns = {}
exec(src.split("out_path =")[0], ns)
papers = list(ns["PAPERS"])
ver = json.loads(VER_PATH.read_text(encoding="utf-8"))

FIELDS = [
    "id", "title", "authors", "year", "venue", "identifier",
    "publication_status", "research_problem", "methodology",
    "bayesian_formulation", "dataset_env", "baselines", "protocol",
    "hyperparameters", "metrics", "quantitative_results",
    "compute_requirements", "limitations", "source_code",
    "evidence_location", "verification_status"
]

# Fixes for metadata errors & project-leakage found during quality audit
FIXES = {
    "DelMoral2012": {
        "title": "On adaptive resampling strategies for sequential Monte Carlo methods",
        "authors": "P. Del Moral, A. Doucet, A. Jasra",
        "year": 2012,
        "venue": "Bernoulli",
        "identifier": "10.3150/10-BEJ335",
        "research_problem": "Optimal adaptive resampling schedule for Sequential Monte Carlo methods based on ESS",
        "methodology": "Theoretical and algorithmic analysis of adaptive resampling triggered when ESS drops below threshold",
        "bayesian_formulation": "Sequential importance resampling triggered when ESS(w_t) < N/2; proves CLT and L_p convergence",
        "quantitative_results": "Proves CLT and variance properties for adaptive ESS resampling (exact benchmark numbers Not Verified)",
    },
    "Mehra1972": {
        "title": "Approaches to adaptive filtering",
        "authors": "R. K. Mehra",
        "year": 1972,
        "venue": "IEEE Transactions on Automatic Control",
        "identifier": "10.1109/TAC.1972.1100100",
        "research_problem": "Survey and taxonomy of adaptive Kalman filtering under unknown noise covariances Q and R",
        "quantitative_results": "Taxonomy of Bayesian, ML, correlation, and covariance-matching adaptive filtering (exact numbers Not Verified)",
    },
    "Sage1969": {
        "title": "Adaptive filtering with unknown prior statistics",
        "authors": "A. P. Sage, G. W. Husa",
        "year": 1969,
        "venue": "Proceedings of the Joint Automatic Control Conference (JACC)",
        "identifier": "10.1109/JACC.1969.4169325",
        "research_problem": "Sequential adaptive estimation of unknown prior noise mean and covariance in discrete-time Kalman filtering",
        "quantitative_results": "Derives exponential-forgetting Sage-Husa covariance estimator (exact benchmark numbers Not Verified)",
    },
    "Ting2007": {
        "title": "A Kalman filter for robust outlier detection",
        "authors": "J.-A. Ting, E. Theodorou, S. Schaal",
        "year": 2007,
        "venue": "IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)",
        "identifier": "10.1109/IROS.2007.4399158",
        "research_problem": "Outlier-robust Kalman filtering via per-step scalar precision weights on observations",
    },
    "Matsubara2022": {
        "title": "Robust generalised Bayesian inference for intractable likelihoods",
        "authors": "T. Matsubara, J. Knoblauch, F.-X. Briol, C. J. Oates",
        "year": 2022,
        "venue": "JRSS-B",
        "identifier": "10.1111/rssb.12500",
        "research_problem": "Outlier-robust generalized Bayesian inference when likelihood normalizing constants are intractable",
    },
    "Somani2013": {
        "title": "DESPOT: Online POMDP Planning with Regularization",
        "authors": "N. Ye, A. Somani, D. Hsu, W. S. Lee",
        "year": 2017,
        "venue": "JAIR",
        "identifier": "10.1613/jair.5328",
    },
    "Huang2017": {
        "year": 2018,
    },
    "Igl2018": {
        "quantitative_results": "Outperforms RNN baselines on Mountain Hike and continuous POMDP tasks (exact table Not Verified)",
    },
    "Wang2020": {
        "quantitative_results": "Outperforms DVRL and standard RL on continuous navigation benchmarks (exact table Not Verified)",
    },
    "DuranMartin2024": {
        "venue": "ICML (PMLR 235, pp. 12138-12171)",
        "publication_status": "Published (Conference)",
        "hyperparameters": "IMQ soft threshold c > 0 (e.g. c=2.0 / 4.0); TMD threshold c; zero inner iterations",
        "quantitative_results": "Table 2 (p.7): WoLF-IMQ & WoLF-TMD 1.0x KF runtime vs KF-B 2.0x-3.7x and KF-IW 1.2x-5.3x; Figs. 4-5, 14-16: lower RMSE/RMedSE under Student-t & mixture outliers",
        "compute_requirements": "O(m^3) per step (same as KF/EKF); JAX implementation",
        "evidence_location": "arXiv:2405.05646 / ICML 2024: Sec 3.1-3.4, Alg 1, Eqs (16)-(19), Thm 3.2, Table 1-2 (pp.4-7), App B-E",
        "verification_status": "Full Text + Appendix Verified (34-page PDF inspected)",
    },
    "Boustati2020": {
        "venue": "NeurIPS (Vol. 33, pp. 418-429)",
        "publication_status": "Published (Conference)",
        "hyperparameters": "beta in [1e-4, 0.8] (e.g. beta=0.1 predictive selection, beta=0.2); particle count N",
        "quantitative_results": "Table 1 (p.9, London PM2.5 GP, 100 runs): NMSE Kalman(RTS)=0.144, BPF=0.116, beta=0.1 BPF=0.061, beta=0.2 BPF=0.059; 90% EC: 0.685, 0.650, 0.760, 0.803",
        "compute_requirements": "SMC O(N) per step; no iterative inner VB loop",
        "evidence_location": "arXiv:2002.09998 / NeurIPS 2020: Sec 3-5, Fig 1 (p.7), Table 1 (p.9), App Table 2 & Figs 6-26",
        "verification_status": "Full Text + Appendix Verified (36-page PDF inspected)",
    },
    "Altamirano2023": {
        "venue": "ICML",
        "publication_status": "Published (Conference)",
        "hyperparameters": "IMQ scale c, learning rate omega* via KL matching on first t* obs",
        "quantitative_results": "Table 1-3, Figs 3-7 (pp.7-9): Dm-BOCD avoids false changepoints on Well-log, Crypto-crash, UK bond yield with bounded PIF",
        "compute_requirements": "JAX autodiff for omega*; wall-clock linear in T (Fig 5, Table 2)",
        "evidence_location": "arXiv:2302.04759 / ICML 2023: Sec 3-4, Prop 3.1, Figs 3-5, Table 1 (p.7), App A-C (pp.13-22)",
        "verification_status": "Full Text + Appendix Verified (22-page PDF inspected)",
    },
    "Roth2017": {
        "hyperparameters": "DOF nu, nu' (e.g. nu=3, 6, 10), scaling factor c via KLD/moment matching",
        "quantitative_results": "Figs 15-20 (pp.25-28, 500 MC 2D drone runs, T=0.2s, 151 steps, Qman=20^2 Qnom, Rout=25^2): TF avoids divergence unlike gated KF",
        "compute_requirements": "Closed-form Gaussian/t moment matching (low CPU)",
        "evidence_location": "arXiv:1703.02428: Sec 3-5, Eqs (68a)-(68b) (p.25), Figs 15-20 (pp.25-28)",
        "verification_status": "Full Text + Appendix Verified (34-page PDF inspected)",
    },
    "Abdulsamad2025": {
        "venue": "NeurIPS",
        "publication_status": "Published (Conference)",
        "hyperparameters": "N belief particles (e.g. 16/32), policy temp eta, GRU encoder + MLP decoder (App Tables 1-4)",
        "quantitative_results": "Fig 2 (p.9, 10 seeds, 1024 eval rollouts): P3O outperforms QMDP-based SLAC and DualSMC on Light-Dark and Triangulation",
        "compute_requirements": "JAX GPU/CPU; ~85-112s/seed on T4 for LightDark2D/Triangulation",
        "evidence_location": "arXiv:2505.16732 / NeurIPS 2025: Alg 1-2 (pp.5-6), Figs 1-5 (pp.8-10), App Tables 1-4 (pp.21-22) + external/particle-pomdp",
        "verification_status": "Full Text + Appendix + Local Code Verified (22-page PDF inspected)",
    },
    "Tan2026": {
        "hyperparameters": "Particles J in {8..128}, rollout depth d, App Tables 3-8",
        "quantitative_results": "Table 10 (p.61, Item search K=32): collapse rate 0.773 (J=8) to 0.017 (J=128) while Mean ESS/J stays ~0.031; Table 14 (p.64): Ant 40k-49.2k return 893+-177",
        "compute_requirements": "Table 15 (p.64, RTX 3090): 86.3s init + 15.8s / 1k steps (63.4 steps/s)",
        "evidence_location": "arXiv:2610.27575: Sec 4-5, Thm 1, Fig 12 & Table 10 (p.61), Tables 14-15 (p.64)",
        "verification_status": "Full Text + Appendix Verified (64-page PDF inspected)",
    },
    "Knoblauch2022": {
        "venue": "JMLR",
        "publication_status": "Published (Journal)",
        "evidence_location": "arXiv:1904.02063 / JMLR 2022 (103-page PDF inspected)",
        "verification_status": "Full Text + Appendix Verified (103-page PDF inspected)",
    },
    "Matsubara2022": {
        "evidence_location": "arXiv:2104.07359 / JRSS-B 2022 (65-page PDF inspected)",
        "verification_status": "Full Text + Appendix Verified (65-page PDF inspected)",
    },
    "DuranMartin2025": {
        "evidence_location": "arXiv:2505.07267 PhD Thesis (136-page PDF inspected)",
        "verification_status": "Full Text + Appendix Verified (136-page PDF inspected)",
    },
    "Ozkan2013_MAPF": {
        "venue": "Automatica (Vol. 49, No. 6, pp. 1566-1575)",
        "evidence_location": "CrossRef 10.1016/j.automatica.2013.02.046 (Vol. 49, Issue 6, pp. 1566-1575)",
    },
    "Sarkka2009": {
        "venue": "IEEE Transactions on Automatic Control (Vol. 54, No. 3, pp. 596-600)",
        "evidence_location": "CrossRef 10.1109/TAC.2008.2008348 (pp. 596-600)",
    },
    "Qiao2026_STVIARKF": {
        "venue": "Digital Signal Processing (Vol. 182, 106329)",
        "evidence_location": "CrossRef 10.1016/j.dsp.2026.106329 (Vol. 182, 106329)",
    },
}

NEW_PAPERS = [
    {
        "id": "Ozkan2013_MAPF",
        "title": "Marginalized adaptive particle filtering for nonlinear models with unknown time-varying noise parameters",
        "authors": "E. Ozkan, V. Smidl, S. Saha, C. Lundquist, F. Gustafsson",
        "year": 2013,
        "venue": "Automatica",
        "identifier": "10.1016/j.automatica.2013.02.046",
        "publication_status": "Published (Journal)",
        "research_problem": "Nonlinear state-space filtering with unknown time-varying process and measurement noise parameters",
        "methodology": "Rao-Blackwellized / marginalized adaptive particle filter tracking conjugate sufficient statistics per particle with forgetting factor",
        "bayesian_formulation": "Joint state-noise posterior p(x_t, R_t | y_{1:t}) approximated analytically for R_t conditioned on particle trajectory using Inverse-Wishart forgetting",
        "dataset_env": "Nonlinear target tracking with time-varying measurement noise (full details Not Verified)",
        "baselines": "Standard PF, augmented state PF (Not Verified)",
        "protocol": "Synthetic nonlinear tracking simulations (Not Verified)",
        "hyperparameters": "Forgetting factor lambda in (0, 1], particle count N (exact values Not Verified)",
        "metrics": "State RMSE, noise parameter tracking error (Not Verified)",
        "quantitative_results": "Analytic marginalization reduces particle variance over augmented-state PF (exact numbers Not Verified)",
        "compute_requirements": "Not Reported / Not Verified",
        "limitations": "Assumes conjugate exponential-family noise structure; does not handle closed-loop POMDP policy learning",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.automatica.2013.02.046",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Li2021_RPF",
        "title": "Robust particle filtering with enhanced outlier resilience and real-time disturbance compensation",
        "authors": "W. Li, B. Tian, X. Liu, L. Guo",
        "year": 2021,
        "venue": "Journal of the Franklin Institute",
        "identifier": "10.1016/j.jfranklin.2021.01.021",
        "publication_status": "Published (Journal)",
        "research_problem": "Particle filter degeneracy under measurement outliers and unknown external disturbances",
        "methodology": "Outlier-resilient particle filtering with real-time disturbance compensation",
        "bayesian_formulation": "Modified likelihood/importance weighting with disturbance estimation and outlier mitigation (exact equations Not Verified)",
        "dataset_env": "Nonlinear state estimation with outliers and disturbances (Not Verified)",
        "baselines": "Standard PF and robust PF variants (Not Verified)",
        "protocol": "Simulation experiments (Not Verified)",
        "hyperparameters": "Not Verified",
        "metrics": "Estimation RMSE (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "State estimation only; no active perception or POMDP control loop",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.jfranklin.2021.01.021",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Yang2024_VBGM",
        "title": "Variational Bayesian and generalized maximum-likelihood based adaptive robust nonlinear filtering framework",
        "authors": "B. Yang, H. Wang, Z. Shi",
        "year": 2024,
        "venue": "Signal Processing",
        "identifier": "10.1016/j.sigpro.2023.109271",
        "publication_status": "Published (Journal)",
        "research_problem": "Adaptive robust nonlinear filtering under both inaccurate noise covariances and measurement outliers",
        "methodology": "Combines Variational Bayesian covariance adaptation with Generalized Maximum-Likelihood (Huber/M-estimation) outlier suppression",
        "bayesian_formulation": "VB coordinate-ascent over Inverse-Wishart noise covariance coupled with GM-estimator weighting on innovations (exact equations Not Verified)",
        "dataset_env": "Nonlinear tracking / navigation benchmarks (Not Verified)",
        "baselines": "UKF/CKF, VB-KF, GM-KF (Not Verified)",
        "protocol": "Monte Carlo simulations (Not Verified)",
        "hyperparameters": "VB iterations, GM tuning constant, forgetting factor (exact values Not Verified)",
        "metrics": "Position/velocity RMSE (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "Gaussian/sigma-point moment approximation; not formulated for particle POMDP policies",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.sigpro.2023.109271",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Wang2024_PT7",
        "title": "An adaptive outlier-robust Kalman filter based on sliding window and Pearson type VII distribution modeling",
        "authors": "K. Wang, P. Wu, X. Li, S. He, J. Li",
        "year": 2024,
        "venue": "Signal Processing",
        "identifier": "10.1016/j.sigpro.2023.109306",
        "publication_status": "Published (Journal)",
        "research_problem": "Outlier-robust Kalman filtering with time-varying unknown heavy-tailed measurement noise",
        "methodology": "Sliding-window covariance estimation combined with Pearson Type VII heavy-tailed mixture modeling via VB",
        "bayesian_formulation": "Hierarchical Gaussian scale-mixture (Pearson Type VII) observation likelihood with sliding-window noise adaptation (exact equations Not Verified)",
        "dataset_env": "Target tracking / navigation under heavy-tailed noise (Not Verified)",
        "baselines": "Student-t VB-KF, Huber KF (Not Verified)",
        "protocol": "Simulation and/or navigation dataset (Not Verified)",
        "hyperparameters": "Window length, Pearson Type VII shape/DOF parameters (Not Verified)",
        "metrics": "RMSE, ARMSE (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "Linear/Gaussian-mixture KF framework; does not address non-Gaussian multimodal SMC or POMDP control",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.sigpro.2023.109306",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Yu2024_RAFS",
        "title": "Robust Adaptive Filters and Smoothers for Linear Systems With Heavy-Tailed Multiplicative/Additive Noises",
        "authors": "X. Yu, Z. Qu, G. Jin",
        "year": 2024,
        "venue": "IEEE Transactions on Aerospace and Electronic Systems",
        "identifier": "10.1109/TAES.2024.3405928",
        "publication_status": "Published (Journal)",
        "research_problem": "Filtering and smoothing for linear systems subject to both multiplicative and additive heavy-tailed noises",
        "methodology": "Variational Bayesian robust adaptive filtering and RTS smoothing under Student-t / heavy-tailed noise",
        "bayesian_formulation": "Auxiliary Gamma precision variables for additive and multiplicative heavy-tailed process/measurement noises (exact equations Not Verified)",
        "dataset_env": "Linear aerospace/tracking systems with multiplicative+additive outliers (Not Verified)",
        "baselines": "Standard KF/RTS, Student-t VB filters (Not Verified)",
        "protocol": "Monte Carlo simulations (Not Verified)",
        "hyperparameters": "DOF parameters, VB iterations (Not Verified)",
        "metrics": "RMSE (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "Restricted to linear state-space models; no POMDP policy optimization",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1109/TAES.2024.3405928",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Qiao2026_STVIARKF",
        "title": "Strong tracking-based variational innovation adaptive robust Kalman filter with inaccurate noise covariances",
        "authors": "S. Qiao, Y. Fan, G. Wang, H. Xing",
        "year": 2026,
        "venue": "Digital Signal Processing",
        "identifier": "10.1016/j.dsp.2026.106329",
        "publication_status": "Published (Journal)",
        "research_problem": "Adaptive robust Kalman filtering when both process/measurement noise covariances are inaccurate and outliers occur",
        "methodology": "Strong tracking fading factor (orthogonal innovation principle) combined with variational Bayesian innovation-based adaptive robust KF",
        "bayesian_formulation": "Variational Bayes noise covariance estimation coupled with innovation-based strong tracking inflation factor (exact equations Not Verified)",
        "dataset_env": "Navigation / maneuvering target tracking (Not Verified)",
        "baselines": "STF, VB-KF, IAKF (Not Verified)",
        "protocol": "Simulations (Not Verified)",
        "hyperparameters": "Forgetting factor, softening factor, VB iterations (Not Verified)",
        "metrics": "RMSE (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "Kalman/Gaussian approximation; not a particle filter or active-perception POMDP controller",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.dsp.2026.106329",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Zhang2026_VBISPF",
        "title": "Variational Bayesian importance-sampling particle filter",
        "authors": "X. Zhang, X. Zou, M. Ren, W. Li, X. Liu, J. Liang",
        "year": 2026,
        "venue": "Digital Signal Processing",
        "identifier": "10.1016/j.dsp.2026.106531",
        "publication_status": "Published (Journal)",
        "research_problem": "Improving proposal distribution and noise adaptation in particle filtering via Variational Bayes",
        "methodology": "Uses Variational Bayesian inference to construct adaptive importance-sampling proposals for particle filtering",
        "bayesian_formulation": "VB posterior approximation q(x_t) serves as importance proposal for SMC weights (exact equations Not Verified)",
        "dataset_env": "Nonlinear state estimation benchmarks (Not Verified)",
        "baselines": "Standard PF, UPF, VBPF (Not Verified)",
        "protocol": "Monte Carlo simulations (Not Verified)",
        "hyperparameters": "Particle count N, VB iterations (Not Verified)",
        "metrics": "RMSE, ESS (Not Verified)",
        "quantitative_results": "Not Verified (Full text not locally inspected)",
        "compute_requirements": "Not Verified",
        "limitations": "Focused on proposal quality and filtering accuracy rather than dual-timescale tempering in POMDP control",
        "source_code": "Not Reported",
        "evidence_location": "CrossRef DOI 10.1016/j.dsp.2026.106531",
        "verification_status": "Metadata Verified (CrossRef); Full Text Not Locally Inspected",
    },
    {
        "id": "Kalif2026",
        "title": "Online Planning for Continuous Robust POMDPs with Formal Guarantees",
        "authors": "E. C. Kalif, V. Indelman",
        "year": 2026,
        "venue": "arXiv",
        "identifier": "arXiv:2612.05173",
        "publication_status": "Preprint (arXiv)",
        "research_problem": "Online planning for continuous-state, continuous-observation Robust POMDPs with transition/observation model uncertainty",
        "methodology": "Reduces continuous Robust POMDP to Robust Belief MDP, dual-optimizable ball-based uncertainty sets, and Robust Particle-Belief MDP using nominal particle belief transitions",
        "bayesian_formulation": "Minimax Robust Belief MDP with ball-based ambiguity sets around nominal transition/observation models and nominal particle belief transitions",
        "dataset_env": "Continuous-state/observation Robust POMDP planning benchmarks (details Not Verified)",
        "baselines": "Nominal POMDP / non-robust particle-belief planners (Not Verified)",
        "protocol": "Theoretical suboptimality bounds + online planning evaluation (Not Verified)",
        "hyperparameters": "Uncertainty ball radius, tree search / particle parameters (Not Verified)",
        "metrics": "Worst-case expected return, suboptimality bound (Not Verified)",
        "quantitative_results": "Proves formal suboptimality bounds at all three reduction stages (empirical numbers Not Verified)",
        "compute_requirements": "Not Reported / Not Verified",
        "limitations": "Online tree-search planner (not end-to-end differentiable RL policy); does not use innovation-gated generalized Bayes tempering",
        "source_code": "Not Reported",
        "evidence_location": "arXiv:2612.05173: Sec 2-4, Fig 1 (p.2), Thm 1-4, App A Eq (26) (p.8)",
        "verification_status": "Full Text + Appendix Verified (25-page PDF inspected)",
    },
]

def infer_pub_status(venue, ident):
    v = venue.lower()
    if "thesis" in v:
        return "PhD Thesis"
    if "arxiv" in v or ident.startswith("arXiv:"):
        return "Preprint (arXiv)"
    if any(k in venue for k in ["NeurIPS", "ICML", "ICLR", "IJCAI", "CoRL", "RSS", "ICAPS", "IROS", "JACC", "PESGM", "MLSP", "ICASSP"]):
        return "Published (Conference)"
    return "Published (Journal)"

audited = []
for p in papers:
    pid = p["id"]
    if pid in FIXES:
        p.update(FIXES[pid])
    # Default audit columns for existing 46 papers
    p.setdefault("publication_status", infer_pub_status(p["venue"], p["identifier"]))
    p.setdefault("research_problem", p["methodology"])
    if pid == "Abdulsamad2025":
        p["evidence_location"] = "arXiv:2505.16732 + Local Repo (external/particle-pomdp)"
        p["verification_status"] = "Metadata Verified + Local Code Inspected"
    elif p["identifier"].startswith("arXiv:"):
        p["evidence_location"] = f"{p['identifier']} (arXiv HTML Metadata)"
        p["verification_status"] = "Metadata Verified (arXiv); Full Text / Quantitative Table Not Locally Inspected"
    elif p["identifier"].startswith("10."):
        p["evidence_location"] = f"DOI {p['identifier']} (CrossRef/OpenAlex)"
        p["verification_status"] = "Metadata Verified (CrossRef/OpenAlex); Full Text / Quantitative Table Not Locally Inspected"
    else:
        p["evidence_location"] = f"Venue Record ({p['venue']}, {p['year']})"
        p["verification_status"] = "Metadata Verified (Secondary Search); Full Text Not Locally Inspected"
    audited.append(p)

audited.extend(NEW_PAPERS)

out_csv = OUT_DIR / "LITERATURE_REVIEW.csv"
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for p in audited:
        w.writerow({k: p.get(k, "Not Reported") for k in FIELDS})

print(f"Wrote {len(audited)} audited papers ({len(FIELDS)} columns) to {out_csv}")
