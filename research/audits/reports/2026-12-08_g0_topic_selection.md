# Advisor Report — Gate G0 Topic Screening & Route Selection

**Date:** 2026-12-08 | **Project:** Bayesian AI Coursework & Research (`D:\Hoc-Bayesian\DOAN`) | **Gate:** G0 Exit (Checkpoint — Needs Advisor Decision)

## 1. One-Paragraph Summary
Following the retirement of `Bayesian-Conformal` (`NO-GO` due to novelty overlap with `arXiv:2607.20239` and empirical underperformance vs `Fixed_0.95`/`ACI`) and recognizing that the local NumPy `LightDark2D` script (`src/lightdark_pomdp_pilot.py`) is only a minimal coursework illustration rather than a publishable research route, we conducted a comprehensive Gate G0 survey across **58 arXiv records (2023–2026)** and **11 full-text primary papers** spanning Continuous SMC-POMDPs, Sequential Bayesian Experimental Design (sBED), Bayes-Adaptive/Epistemic World Models, and Visual/Factored Active Perception. From 10 concrete candidate routes, **3 routes pass all feasibility, data/code, and Bayesian-integrity gates**, and **Route 1 (`P3O` NeurIPS 2025 + `PF-MCTQ` NeurIPS 2026 — Robust & Learned-Model SMC Policy Optimization for Active Perception)** emerges as the strongest primary candidate (`score 33/35`) with verified Kaggle T4 speed, clear author-documented failure modes, strong CV differentiation from existing Vision/ASR/Tabular projects (`qucthai` Kaggle profile), and a rock-solid coursework fallback.

## 2. Bottleneck & Evidence Across Candidate Routes

| Candidate Route | Core Bayesian Mechanism | Official Baselines & Benchmarks | Verified Failure / Research Gap (Primary Source) | Novelty & Scoop Risk | T4 Compute & Deps | Score |
|---|---|---|---|---|---|---|
| **Route 1 (TOP 1): Robust & Learned-Model SMC-POMDPs (`P3O` + `PF-MCTQ`)** | Nested Feynman–Kac SMC (`P3O`) + learned-model SMC belief planning (`PF-MCTQ`) | `Sahel13/particle-pomdp` (`P3O`, `DVRL`, `SLAC`, `DualSMC` on `LightDark2D`, `Triangulation`, `CartPole`, `Pendulum`) + `pypomp/pf_control` (`PF-MCTQ`, `Recurrent SAC`, `GRU-PPO` on partial-obs `MuJoCo`, `LQR`) | (1) `P3O` uses oracle Gaussian obs likelihood (`2505.16732` §5–6); zero robustness to heavy-tailed outliers/misspecification. (2) `PF-MCTQ` (`2610.27575` App. F) proves `d=0` QMDP **never senses** (`0.500` vs `0.798`) and bootstrap PF collapses `77.3%` silently with ESS blind (`0.031*N`). | **LOW-MED** (No published tempered/misspecification-robust `P3O` or active-sensing `PF-MCTQ` found) | **VERIFIED:** `P3O` already ran 10 epochs in `~2.15s/epoch` on Kaggle T4; `PF-MCTQ` Ant `~15.8s/1k steps` (RTX 3090) | **33/35** |
| **Route 2 (TOP 2): Misspecification-Robust Constrained Sequential BED (`COPEx` + `Maximin BED` + `POLAR`)** | Amortized posterior / TabICL belief encoder + online multi-step scenario-tree lookahead + Sibson-$\alpha$ tilted Bayes | `yujiag21/COPEx` (`ALINE`, `RL-BOED`, `VPCE`, `GP-EPIG` on `Location`, `CES`, `Cost-AL`) + `huangdaolang/POLAR` (`HPO-B`, `Dockstring` 260k molecules) | `COPEx` (`2605.26990` §5) flags model misspecification & surrogate compounding (`L=2` drops `7.03->6.36` on `CES`) as open; `Maximin BED` (`2603.14094` §8) is 1-step myopic only with untuned $\alpha$. | **MEDIUM-HIGH** (Oxford/Aalto/Helsinki published `Step-DAD`, `Forster et al. 2025`, `COPEx`, `POLAR`, `IMBUE` in 2025–2026) | **VERIFIED (PyTorch):** `COPEx` online eval takes 10–30s; training takes minutes–2h on T4 | **29/35** |
| **Route 3 (BACKUP): Factored / Visual Active Inference (`rho_aif` + `SR-AIF`)** | Expected Free Energy (`w=1` nats) equivalence to $\rho$-POMDP; world-model active inference | `PatrickAllenCooper/rho_aif` (`Tiger`, `Diagnosis`, `RockSample`, `Inspection` 65k states) + `NACLab/self-revising-active-inference` (pixel continuous control) | `rho_aif` (`2607.16981` §6) requires exact discrete generative matrices & degrades at `>25%` obs mismatch; `SR-AIF` uses RSSM world models (shown in `2611.34830` to attenuate small perturbations). | **MEDIUM** | `rho_aif` CPU-only tabular; `SR-AIF` needs headless MuJoCo EGL on T4 | **25/35** |

### Killed Candidates (Brief Rationale — Details in [STATE.md](file:///d:/Hoc-Bayesian/DOAN/research/STATE.md))
- `Bayesian-Conformal` (`BMA_DiscBayes`): `NO-GO` (reproduced locally; loses to `Fixed_0.95` & `ACI`; overlaps `arXiv:2607.20239`).
- `Not all world models can doubt` (`2611.34830`): no public code in preprint + training 10 pixel world models exceeds screening budget.
- `BA-MCTS` (`2410.11234`, `Offline-RL-Kit`): saturated D4RL MuJoCo leaderboard (`80.3` across 19 baselines), C++ build + Google Drive checkpoints + restricted Tokamak data.
- `ESCORT` (`2510.21107`): requires `Python >= 3.14` & `PyTorch >= 2.11`, no policy learning, known model only.
- `PBP` (`2602.05679`): discrete tabular HSVI solver; `POMCP` baseline degraded; repo link unverified.
- `GenNBV`/`Hestia-NBV`: blocked by Isaac Sim/Gym on Kaggle headless T4.
- `TRU-POMDP`/`ROMA`/`BOPRO`/`BED-LLM`/`Pinductor`: requires paid LLM APIs or >7B LLM loops.

## 3. Deep Dive on Recommended Route 1 (`P3O` + `PF-MCTQ`)

### Why Route 1 Wins on All Mandatory Criteria
1. **Scientific Bayesian Core:** Sequential Monte Carlo belief filtering + Feynman–Kac trajectory inference (`P3O`) + learned-model particle planning (`PF-MCTQ`). Every action directly depends on posterior belief uncertainty and Value of Information.
2. **Concrete Research Questions (Falsifiable & Testable):**
   - **RQ1 (Misspecification Robustness in Continuous POMDPs):** Under sensor misspecification (heavy-tailed Student-$t$ / contamination outliers, or miscalibrated dark-region variance in `LightDark2D` and `Triangulation`), how severely do `P3O`, `DVRL`, `SLAC`, and `DualSMC` suffer particle weight collapse (`ESS` blindness), and does replacing exact Gaussian `obs_model.log_prob` with **generalized-Bayes ($\alpha$-tempered / adaptive-ESS) belief reweighting** prevent collapse while preserving active information-gathering trajectories?
   - **RQ2 (Learned-Model Active Perception vs QMDP Bias):** When `P3O`'s oracle transition/observation models are replaced by learned models (or when `PF-MCTQ` is evaluated on dual-effect active perception tasks instead of passive `d=0` MuJoCo locomotion), does incorporating **belief-entropy / expected information-gain value** or **1-step belief lookahead** overcome `PF-MCTQ`'s `d=0` QMDP active-sensing failure (`2610.27575` App. F Table 9)?
3. **Strongest Counter-Evidence & Risks (Pre-Mortem):**
   - *Risk 1 (Trivial clipping suffices):* What if simple likelihood clipping or fixed Student-$t$ obs likelihood beats adaptive $\alpha$-tempering? **Control:** Include fixed-$\alpha$, Student-$t$ likelihood, and log-likelihood clipping as mandatory ablations in G3/G4!
   - *Risk 2 (Low-D benchmark ceiling):* `P3O`'s 4 envs (`2D–4D` state) can look small to reviewers unless paired with `PF-MCTQ`'s partial-obs `CartPole` / `MuJoCo` (`Ant`, `HalfCheetah`) OR a scaled-up 10D/multi-sensor active perception task. **Control:** Test BOTH `particle-pomdp` (`LightDark2D`, `Triangulation`, `CartPole`) and `pf_control` (`CartPole` / `MuJoCo`)!
   - *Risk 3 (Compute/JAX stability):* In our prior smoke log ([p3o-smoke.log](file:///d:/Hoc-Bayesian/DOAN/outputs/p3o_smoke/p3o-smoke.log)), `p3o_attention` trained cleanly for 10 epochs (`~2.15s/epoch`) and only failed on line 259 (`jnp.linalg.eigh` cuSolver call during plotting). **Control:** Use `experiments/p3o_*_experiment.py` (no `eigh` plotting) and transfer arrays to CPU NumPy before diagnostics.
4. **CV & Coursework Value:**
   - **CV Upgrade:** Existing Kaggle kernels (`qucthai`) cover Vision (YOLO/D-FINE, SegFormer/Swin), ASR (Whisper/PhoWhisper), and Tabular ML. Route 1 adds **JAX, Sequential Monte Carlo, POMDP Policy Optimization, Active Perception, and MuJoCo Control**.
   - **Coursework Fallback (Guaranteed Track A):** Even if novel extensions show zero gain over baselines, reproducing NeurIPS 2025 `P3O` + `DVRL` + `SLAC` + `DualSMC` across 4 benchmarks + NeurIPS 2026 `PF-MCTQ` + publishing a quantitative diagnostic audit of particle collapse & QMDP myopia yields a complete, rigorous Bayesian Decision-Making project.

## 4. Decision Needed (G0 Exit Checkpoint)
- **Question for Advisor:** Which route should we authorize for **Gate G1–G3 (Kaggle T4 baseline reproduction + Minimum Decisive Failure Pilot)** before locking the final thesis topic?
- **Options:**
  1. **Option A (Recommended):** Commit G1–G3 budget (`<= 2.5 Kaggle T4 GPU-hours`) to **Route 1 (`P3O` + `PF-MCTQ`)** — fix smoke script, reproduce `P3O` vs `DVRL` vs `SLAC` vs `DualSMC` on `LightDark2D` & `Triangulation` (G2), verify `pf_control` install on T4, and run the **MDE Sensor-Misspecification & QMDP Active-Sensing Failure Pilot** (G3).
  2. **Option B:** Commit G1–G3 budget (`<= 2.0 Kaggle T4 GPU-hours`) to **Route 2 (`COPEx` + `POLAR`)** — reproduce `COPEx` (`CES` + `Cost-Aware AL`) and test **observation/prior misspecification collapse across tree depths `L=0,1,2`**.
  3. **Option C (Compare Top 2 Before Commit):** Spend `~1.0 GPU-hour` total running a **head-to-head G1/G2 mini-smoke + failure reproduction** on **BOTH Route 1 (`P3O`) and Route 2 (`COPEx`)**, then make the final topic commitment strictly from measured local pilot evidence.
- **If no decision arrives:** No Kaggle training jobs will be launched (`config.yaml: launch_training: false`). Local work remains restricted to read-only inspection and documentation.

## 5. Next Minimal Ordered Steps (Post-Approval)
1. **G1 Verification (`~15 min` T4):** Run clean `p3o_attention_experiment.py` + `dvrl_experiment.py` smoke tests (and `pf_control` pytest/smoke if Route 1; or `COPEx` `run_ces.py` / `run_al_benchmark.py` if Route 2) under `qucthai` private Kaggle kernels.
2. **G2 Baseline Reproduction (`~1–2 h` T4):** Reproduce official multi-seed baseline learning curves and verify exact metrics/variance.
3. **G3 Minimum Decisive Failure Test (`~30 min` T4):** Trigger the hypothesized failure mode (misspecified outlier noise / `d=0` QMDP active-sensing gap for Route 1; or misspecified DGP across `L=0,1,2` for Route 2) and inspect effect size before proposing any new method (G4).
