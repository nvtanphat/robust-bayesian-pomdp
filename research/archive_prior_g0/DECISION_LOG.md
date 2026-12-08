# DECISION_LOG.md — Scientific GO / NO-GO

| Candidate / Gate | Decision | Rationale |
|---|---|---|
| **Candidate 1: `Bayesian-Conformal` (`BMA_DiscBayes`)** | **`NO-GO` for Research (Retire)** | (1) High novelty overlap with `arXiv:2607.20239`; (2) quantization ablation proves 100 vs 1000 bins is not the issue; (3) `BMA_Adaptive` loses to single `Fixed_0.95` (`0.02902 vs 0.02800` on `AMD` $\tau=0.90$) and `ACI`/`OGD`. Track A coursework artifacts preserved. |
| **Candidate 3: `conformal-bayesopt`** | **`NO-GO` (Blocked)** | Clone yielded no usable repo/README. |
| **Candidate 2: `particle-pomdp` (NeurIPS 2025, `P3O`)** | **`GO` (Pivot Target)** | Clean NeurIPS 2025 codebase (`external/particle-pomdp`) with SMC belief filtering, continuous POMDP active-perception tasks (`lightdark2d`, `triangulation`, `pendulum`), and 3 baselines (`DVRL`, `SLAC`, `DualSMC`) runnable on Kaggle T4 GPU. |
