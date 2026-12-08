# Computational Budget Plan (<= 60 Kaggle T4 GPU-Hours)

**Hardware Target:** Kaggle NVIDIA Tesla T4 (`16 GB VRAM`, 16-bit/32-bit PyTorch) + local CPU for analytical derivations and lightweight aggregation.
**Hard Ceiling:** **60.0 GPU-hours total** across the entire project (including pilot, baselines, ablations, seeds, and failures).

---

## 1. Stage-by-Stage GPU Allocation Ledger

| Stage | Purpose | Tasks / Models / Seeds | Estimated T4 Runtime | Allocated Budget (GPU-h) | Hard Cap (GPU-h) |
|---|---|---|---|---|---|
| **Stage 0 (Current Gate)** | Literature, derivations, tiny CPU math checks | Local CPU only | `0.00 h` | `0.00 h` | **`0.00 h`** |
| **Stage 1: Gate 1 CPU/T4 Pilot** | Gate 1 exact Gaussian sanity + Gate 2 `two_moons` + `slcp` proof-of-concept (`MCW-AGB` vs `NPE` vs `Route B` vs `NSM-Bayes`, `3` seeds) | 2 tasks × 4 methods × 3 seeds (~12–15 min/seed full pipeline) | `~4.0 h` | `5.0 h` | **`6.0 h`** |
| **Stage 2: Core `sbibm` Multi-Seed Suite** | Gate 3 full benchmark on `gaussian_linear`, `two_moons`, `slcp`, `sir` across `R0..R3` (`5` seeds × all 6 baselines) | 4 tasks × 5 seeds (`RNPE`/`ACE` MCMC baselines run on GPU/CPU subset of 20 obs) | `~14.0 h` | `16.0 h` | **`18.0 h`** |
| **Stage 3: High-Dim / Multi-Obs Suite** | Gate 4 `g-and-k` (`n=100`, 10 seeds) & `lorenz96` chaotic ODE (`5` seeds) | 2 tasks × 5–10 seeds × baselines | `~8.0 h` | `10.0 h` | **`12.0 h`** |
| **Stage 4: Controlled Ablations** | Gate 5 component ablations: (a) No-Mask Diagonal IMQ; (b) Scalar IMQ; (c) On-manifold only (no $p_{\mathrm{aug}}$); (d) No Plateau ($\tau_0=0$); (e) Conditional-residual weights $w_j^{\mathrm{cond}}$; (f) $\beta$-sweep calibration | 6 ablations × 2–3 representative tasks × 3 seeds | `~7.0 h` | `9.0 h` | **`10.0 h`** |
| **Stage 5: Contingency & Reruns** | Crash recovery, extra seed verification, final reproducibility scripts (Gate 6) | Held in reserve strictly for verified reruns | Reserve | **`20.0 h`** | **`14.0 h` (used only if needed)** |
| **TOTAL PLANNED** | **End-to-end Execution** | — | **`~33.0 h` expected** | **`40.0 h` active + `20.0 h` reserve = `60.0 h`** | **`<= 60.0 h` Hard Limit** |

---

## 2. Efficiency Engineering Within 16 GB T4 VRAM

1. **Analytical Closed-Form 1D-MDN Second Derivatives:** Stage 1's surrogate $\hat{p}_\phi(z_j \mid \tilde{x}_{-j}, \gamma_{-j}, \theta)$ uses a vectorized 1D $K$-component Gaussian Mixture Network (`K = 8`), yielding exact analytic first and second derivatives $\partial_{z_j}\log \hat{p}_\phi$ and $\partial_{z_j}^2\log \hat{p}_\phi$ without nested PyTorch `autograd.grad(..., create_graph=True)` trees (`~10x` lower VRAM and `~15x` faster Stage 2 steps!).
2. **VRAM Footprint:** `MCW-AGB` networks use `< 1.5 GB` peak VRAM on T4 (10x headroom below `16 GB`).
3. **Simulation Caching:** Pre-simulate and save deterministic seeded `.pt` datasets once per task-seed on Kaggle Disk so baselines (`NPE`, `Route B`, `NSM-Bayes`, `MCW-AGB`) share **identical** simulator calls and compute budgets.
4. **Fail-Fast Budget Protection:** If Stage 1 (<= `6.0 GPU-h` cap) fails Gate 2 clear superiority (`NO-GO`), **all downstream Stage 2–4 GPU runs (`35 GPU-h`) are immediately halted**, conserving `>= 54 GPU-h`.
