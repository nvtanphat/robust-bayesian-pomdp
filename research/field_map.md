# Field Map — Bayesian Sequential Decision-Making, POMDPs & Active Perception

Last updated: 2026-12-08 — after multi-track arXiv/GitHub reading session (`research/candidates.csv`, 58 records; 11 core papers read in HTML).

## 1. Problem Landscape
- **Core tasks:** Sequential decision-making under partial observability and epistemic uncertainty, where actions simultaneously gather information (reduce posterior entropy) and accumulate task reward (dual control): continuous POMDPs, active perception/sensing, constrained sequential Bayesian experimental design (sBED), and Bayes-adaptive MBRL.
- **Main families of approaches:**
  1. **Nested / Differentiable SMC POMDPs:** Control-as-inference Feynman–Kac nested SMC (`P3O`, `arXiv:2505.16732`), learned-model SMC + QMDP leaf planning (`PF-MCTQ`, `arXiv:2610.27575`), SVGD correlation-aware beliefs (`ESCORT`, `arXiv:2510.21107`).
  2. **Amortized & Constrained Sequential BED:** Semi-amortized fine-tuning (`Step-DAD`, `arXiv:2507.14057`), scenario-tree lookahead over amortized posteriors (`COPEx`, `arXiv:2605.26990`), pretrained PFN belief representations (`POLAR`, `arXiv:2606.25197`), maximin $\alpha$-MI robust BED (`arXiv:2603.14094`).
  3. **Bayes-Adaptive & Epistemic World Models:** Offline BAMDP + continuous MCTS (`BA-MCTS`, `arXiv:2410.11234`), JEPA vs RSSM epistemic sensitivity (`arXiv:2611.34830`), visual/pixel active inference (`SR-AIF`, `arXiv:2409.14216`).
  4. **Factored / Perception-Based POMDPs:** $\rho$-POMDP Expected Free Energy (`rho_aif`, `arXiv:2607.16981`), Perception-Based Beliefs (`PBP`, `arXiv:2602.05679`).

## 2. Benchmarks and Protocols
| Benchmark / Suite | Split & Primary Metric | Unit of Analysis | Known Pitfalls | Source |
|---|---|---|---|---|
| `particle-pomdp` (`lightdark2d`, `triangulation`, `pendulum`, `cartpole`) | Multi-seed rollout average return + belief error | Seed / eval trajectories | Oracle likelihoods used by default; Gaussian noise only | `arXiv:2505.16732` §5–6 |
| `pf_control` (`CartPole`, `LQR`, partial-obs `MuJoCo`: `Ant`, `HalfCheetah`, `Hopper`, `Walker2d`) | Low-sample & 49.2k-step return, 95% CI over 3–5 seeds | Training seed | Ant UTD=1 collapsed after 3k steps; `d=0` QMDP fails active sensing | `arXiv:2610.27575` §5, App. F & H |
| `COPEx` (`Location Finding`, `CES`, `Cost-Aware AL`) | Cumulative EIG / target RMSE vs cost (100 runs, 95% CI) | Test episode | Surrogate error compounds at depth `L=2`; assumes well-specified DGP | `arXiv:2605.26990` §4–5 |
| `POLAR` (`Location Finding`, `CES`, `HPO-B`, `Dockstring`) | sPCE/sNMC EIG (1000 runs); normalized regret across 6 HPO-B spaces / 6 Dockstring targets | Episode / held-out task | Finite pool only; sensitive to deployment shift | `arXiv:2606.25197` §4, §6 |
| `rho_aif` (`Tiger`, `Diagnosis`, `Bandit`, `Tileworld`, `RockSample`, `Inspection`) | Reward, success/accuracy, test count (5 seeds × 200–500 eps) | Seed | Discrete tabular state spaces; assumes exact generative model | `arXiv:2607.16981` §5–6 |

## 3. Strongest Baselines
| Method | Benchmark | Reported Result (published) | Code & Weights | Source | Locally Reproduced? |
|---|---|---|---|---|---|
| `P3O` (`Sahel13/particle-pomdp`) | `lightdark2d`, `triangulation`, `cartpole`, `pendulum` | Outperforms `DVRL`, `SLAC`, `DualSMC` on dual-effect tasks | Official JAX repo (`Sahel13/particle-pomdp`) | `2505.16732` §5 | Smoke-tested on Kaggle T4 (10 epochs ok; plot bug at L259) |
| `PF-MCTQ` (`pypomp/pf_control`) | Partial-obs `MuJoCo` (`Ant`, `HalfCheetah`, `Hopper`, `Walker2d`), `LQR` | Competitive low-sample return vs `Recurrent SAC` & `GRU-PPO` | Official JAX repo (`pypomp/pf_control`) | `2610.27575` §5, App. H | Not yet |
| `COPEx` (`yujiag21/COPEx`) | Constrained `CES` ($B=100,150$), `Location`, `Cost-AL` | `CES B=100`: `7.03±0.55` vs `ALINE 4.46±0.21`, `RL-BOED 4.93±0.26` | Official PyTorch repo + `ALINE` ckpts | `2605.26990` §4, Table 1 | Not yet |
| `POLAR` (`huangdaolang/POLAR`) | `Location`, `CES`, `HPO-B`, `Dockstring` | 100–1000× fewer training samples than `DAD`/`RL-BOED` | Official PyTorch repo + HF ckpts | `2606.25197` §6 | Not yet |

## 4. Open Problems & Documented Failures
1. **Oracle Likelihood & Misspecification Collapse in SMC-POMDPs (`P3O`, `PF-MCTQ`):**
   - `P3O` (`2505.16732` §5–6) assumes oracle transition/observation likelihoods and Gaussian noise; no robustness to heavy-tailed sensor outliers or model mismatch.
   - `PF-MCTQ` (`2610.27575` App. F Table 10) proves bootstrap PF weight collapse reaches `77.3%` ($N=8$) under sharp observation densities while **ESS stays blind at `0.031*N`**.
2. **QMDP Myopic Failure vs Belief-Tree Cost (`P3O`, `PF-MCTQ`):**
   - `PF-MCTQ` uses `d=0` (`QMDP`) in all continuous deep RL (`MuJoCo`) runs (`§5`), and proves in App. F Table 9 that `d=0,1` **never sense** on active-sensing tasks (`0.500` vs optimum `0.798`).
3. **Constrained Sequential BED under Misspecification (`COPEx`, `POLAR`, `Maximin BED`):**
   - `COPEx` (`2605.26990` §5) flags model misspecification and compounding fantasy error (`Table 1`: `L=2` drops `7.03->6.36`) as unresolved.
   - `Maximin Robust BED` (`2603.14094` §8) handles misspecification via Sibson's $\alpha$-MI / $\alpha$-tilted posteriors only myopically and leaves adaptive online $\alpha$ calibration + sequential planning open.

## 5. What Reviewers in This Area Complain About
- Using `QMDP` or certainty-equivalent control on problems without real dual-effect active sensing (cannot verify belief-space planning).
- Unfair compute/tuning or early stopping hiding late training collapse (e.g., `PF-MCTQ` App. H Ant collapse at >3k steps under UTD=1).
- Single-seed runs or gains within Monte Carlo error; missing comparison to strong recurrent model-free baselines (`Recurrent SAC`, `GRU-PPO`).
- Bolting Bayesian uncertainty onto deterministic models without showing how uncertainty changes sequential actions.
