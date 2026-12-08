# Locked Protocol `g1_g3_candidate_screen_v1`

Status: LOCKED (2026-12-08)

## Question and Evidence
- **Purpose:** Execute Gate G1 (repo/dependency verification), Gate G2 (official baseline reproduction), and Gate G3 (Minimum Decisive Failure Diagnostics) concurrently across **Route 1 (`P3O` + `PF-MCTQ`)** and **Route 2 (`COPEx`)** on Kaggle Tesla T4 GPUs before committing to a single research topic.
- **Primary Sources:**
  - `P3O`: `arXiv:2505.16732` (`Sahel13/particle-pomdp`)
  - `PF-MCTQ`: `arXiv:2610.27575` (`pypomp/pf_control`)
  - `COPEx`: `arXiv:2605.26990` (`yujiag21/COPEx`, branch `budget-al`)

## Decision Cards (Minimum Decisive Experiments)

### 1. Kernel `qucthai/p3o-g1-g3-screen` (Route 1A: `P3O`)
- **Question:** Does `P3O` reproduce its dual-effect superiority over `DVRL`/`SLAC`/`DualSMC` on `light-dark-2d` & `triangulation`, AND does `P3O`'s oracle Gaussian particle filter collapse under observation misspecification (heavy-tailed outliers / noise scale mismatch), AND can generalized-Bayes ($\alpha$-tempered) likelihood weighting mitigate the collapse?
- **Outcome Map:**
  - If `P3O` beats `SLAC`/`DualSMC` cleanly on nominal `light-dark-2d` & `triangulation` AND drops `>= 15%` return (or exhibits severe belief RMSE/collapse) under `10%–20%` outliers or `3x` scale mismatch while $\alpha$-tempering recovers part of the gap -> **GO for Route 1A (`Misspecification-Robust SMC-POMDP`)**.
  - If `P3O` already resists outliers completely (`< 3%` drop) OR fails to outperform `SLAC`/`DualSMC` -> **PIVOT to Route 1B (`PF-MCTQ` Active Sensing) or Route 2 (`COPEx`)**.
- **Design:**
  - G1: `pytest -q tests/` inside `Sahel13/particle-pomdp`.
  - G2: Train `P3O (attention)`, `P3O (recurrent)`, `DVRL`, `SLAC`, `DualSMC` for `total_time_steps=500_000` (official `experiments/README.md` budget) across `seeds = [0, 1]` on `light-dark-2d` and `triangulation`.
  - G3 Diagnostic: Evaluate trained `P3O` policies over `1024` trajectories under: `clean`, `outlier_10pct_10x`, `outlier_20pct_10x`, `student_t_df2.5`, `scale_mismatch_3x`, comparing standard Bayes ($\alpha=1.0$) vs $\alpha$-tempered ($\alpha \in \{0.3, 0.5\}$) inference.

### 2. Kernel `qucthai/pfcontrol-g1-g2-smoke` (Route 1B: `PF-MCTQ`)
- **Question:** Does `pypomp/pf_control` install cleanly and pass tests/smoke runs (`LQR`, `CartPole`, `MuJoCo Ant`) on Kaggle Tesla T4?
- **Outcome Map:**
  - If `pytest` passes and `Ant` / `CartPole` trains cleanly within `< 15 min` -> **VERIFIED** as Route 1B learned-model MuJoCo testbed.
  - If `pypomp` / `gymnasium[mujoco]` fails on Kaggle T4 -> **BLOCKED** for Route 1B; keep Route 1 focused on `particle-pomdp` (`P3O`).

### 3. Kernel `qucthai/copex-g1-g3-screen` (Route 2: `COPEx`)
- **Question:** Does `COPEx` reproduce `L=1 > L=0` and `L=2` surrogate compounding on `CES` ($B=100$) and `Location Finding` ($\delta=0.1$), AND does observation/prior misspecification degrade `L >= 1` lookahead more severely than myopic `L=0`?
- **Outcome Map:**
  - If `COPEx` runs cleanly on T4 AND shows severe degradation (`>= 15%` EIG loss or reversed horizon ordering) under misspecification (`Student-t` / `15% outliers` / `prior shift`) -> **Route 2 remains a strong contender** to compare against Route 1.
  - If `COPEx` breaks on Kaggle env or shows negligible misspecification vulnerability -> **NO-GO for Route 2**.
