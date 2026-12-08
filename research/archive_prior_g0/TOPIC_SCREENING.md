# TOPIC_SCREENING.md — Candidate Screening (Problem-First)

## 1. Surveyed Candidates (2024–2026)

| # | Candidate | Venue / Year | Domain | Official Repo | Compute / API Fit | Bayesian Role | Decision |
|---|---|---|---|---|---|---|---|
| 1 | **Bayesian Online Conformal Prediction** (*The Benefit of Being Bayesian in Online Conformal Prediction*) | arXiv / ML 2024–2025 | Bayesian Sequential Decision-Making & Online Uncertainty | `zhiyuzz/Bayesian-Conformal` | **High** (Python, CPU/T4, public benchmarks) | **Core** (Bayesian posterior over quantile/shift dynamics vs frequentist ACI) | **TOP 1** |
| 2 | **Particle POMDP** (*Sequential Monte Carlo for Policy Optimization in Continuous POMDPs*) | NeurIPS 2025 | POMDP / Belief-State Sequential Control | `Sahel13/particle-pomdp` | **Medium-High** (PyTorch/Gymnasium, T4/CPU) | **Core** (SMC particle belief filtering + POMDP policy) | **TOP 2** |
| 3 | **Conformal Bayesian Optimization** | ML 2024–2025 | Bayesian Optimization & Sequential Querying | `samuelstanton/conformal-bayesopt` | **High** (Python/BoTorch, CPU/T4) | **Core** (GP/BNN posterior + conformalized acquisition) | **TOP 3** |
| 4 | **TRU-POMDP** | NeurIPS 2025 | Embodied AI / Open-Ended POMDP | `RoboticSJTU/tru_pomdp` | **Low** (requires LLM APIs & robotics simulator) | High | Rejected (API/sim) |
| 5 | **ROMA** | ICML 2025 | Multi-Sensory Active Perception | `GeWu-Lab/ROMA` | **Low** (LLM + multi-sensory hardware/sim) | Medium | Rejected (API/hardware) |
| 6 | **BOPRO** | ICLR 2025 | Bayesian Optimization for LLM Prompts | `amazon-science/BOPRO-ICLR-2025` | **Low** (LLM-heavy evaluation) | High | Rejected (LLM cost) |
| 7 | **Induced Model Matching (IMM)** | NeurIPS 2024 | POMDP-to-MDP RL | `uicdice/imm-reinforce` | Medium | Medium (auxiliary) | Backup |

## 2. Selection Strategy

Clone **Top 1 (`Bayesian-Conformal`)** and **Top 2 (`particle-pomdp`)** first into `external/` to verify actual code, dependencies, datasets, and baseline reproducibility before committing.
