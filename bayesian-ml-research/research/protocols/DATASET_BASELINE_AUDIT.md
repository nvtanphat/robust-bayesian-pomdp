# Dataset, Benchmark, and Open-Source Baseline Audit

All repositories and simulators listed below were directly inspected via the GitHub API and source files during this discovery gate.

---

## 1. Benchmark & Simulator Suite (`100%` Public, Self-Contained, Non-Proprietary)

| Benchmark | Source / Package | License | $d_\theta$ | $d_x$ | Regime ($n$) | Why Selected & Reference Posteriori Ground Truth |
|---|---|---|---|---|---|---|
| **`gaussian_linear`** (`sbibm`) | `sbi-benchmark/sbibm` (`PyPI`) | **MIT** | `10` | `10` | `n = 1` | Correlated/conjugate linear Gaussian with exact analytical posterior for clean ground-truth validation + sparse coordinate corruption sensitivity |
| **`two_moons`** (`sbibm`) | `sbi-benchmark/sbibm` (`PyPI`) | **MIT** | `2` | `2` | `n = 1` | Canonical **bimodal / crescent non-Gaussian posterior** (`NSM-Bayes-conj` structurally fails!) with `sbibm` reference MCMC samples |
| **`slcp`** (`sbibm`) | `sbi-benchmark/sbibm` (`PyPI`) | **MIT** | `5` | `8` | `n = 1` | Simple Likelihood Complex Posterior (**4-mode multimodal** & `4` pairs of exchangeable 2D stats — directly stresses sparse coordinate corruption on `1`–`3` coordinates!) |
| **`sir`** (`sbibm` & `nsm-bayes`) | `sbibm` / `simulators.py` | **MIT** | `2` (`sbibm`) / `4` | `10` / `6` summaries | `n = 1` & `n >= 1` | Classic epidemiological simulator; standard misspecification via under-reporting / weekend delay (`ward2022robust`, `bharti2026amortised`) |
| **`g-and-k`** (`simulators.py`) | Reproducible 4-param generator | Open spec | `4` | `1` (or `4` quantiles) | `n = 100` | Standard Huber $\epsilon$-contamination (`90%` clean + `10%` shifted outliers, `bharti2026amortised` Table 1) |
| **`lorenz96`** (`Komorebiww` / Lorenz 1996 ODE) | Standard 8-dim chaotic ODE | Open spec | `3` | `16`–`24` summaries (from `840` path) | `n = 1` | Stiff high-dimensional chaotic dynamical system stress test (`sun2026amortized`) |

**Excluded Unverified Asset:** `TurinModel` in `bharti-ayush/nsm-bayes/nsm-bayes/run_turin.py` loads local pre-cached tensors `rca_sbi/data_turin/turin_theta.pt` and `turin_x_sim.pt` that are NOT included in the GitHub repository (`contents` check confirmed absent). Therefore `Turin` is **excluded** from required Gate 1–5 commitments unless verified public raw measurements are staged later.

---

## 2. Open-Source Baselines & License Audit

| Baseline | Algorithm Role | Primary Repo Inspected | Verified GitHub License | Compute / Implementation Plan |
|---|---|---|---|---|
| **Standard NPE (NSF/MAF)** | Fast amortized unweighted baseline | `mackelab/sbi` | **Apache-2.0** | Direct `sbi` / custom conditional NSF in PyTorch |
| **FIM-NPE** (`gloeckler2023adversarial`) | Local Fisher-trace adversarial defense | Algorithm in `2305.14984` Alg. 1 | **MIT** (clean reimpl) | Implement EMA `Tr(I_x)` penalty cleanly on top of NSF |
| **Route B AGB-NLE / NRE** (`sun2026amortized`) | Amortized power-posterior baseline | `Komorebiww/amortized-generalized-bayes` | **None explicit** (`license: None` on GitHub API) | **Clean-room MIT reimplementation** of Eq. (15)–(16) SNIS weighted NPE using `sbi` (`Apache-2.0`) |
| **NSM-Bayes & NSM-Bayes-conj** (`bharti2026amortised`) | Non-amortized / conjugate scalar-IMQ SM baseline | `bharti-ayush/nsm-bayes` | **None explicit** (`license: None` on GitHub API) | **Clean-room MIT reimplementation** of Eq. (8), (11), & Prop. 1 MDN/MAF + slice sampler (`n >= 2` for `MinCovDet`, plus prior-stat scalar IMQ adaptation for `n=1` comparison!) |
| **RNPE** (`ward2022robust`) | Non-amortized coordinate spike-and-slab baseline | `danielward27/rnpe` | **MIT** | Reference `danielward27/rnpe` (`PyMC`/`NumPyro` mixed-HMC, MIT) on subset of observations due to `>100s/obs` HMC cost |
| **ACE / NeuralGBI** (`gao2023generalized`) | Amortized MMD cost + MCMC baseline | `mackelab/neuralgbi` | **MIT** | Reference `mackelab/neuralgbi` (MIT) |

**License Governance Compliance:** Because `Komorebiww/amortized-generalized-bayes` and `bharti-ayush/nsm-bayes` do not ship an explicit `LICENSE` file on GitHub (`verified via API`), we will **NOT** copy-paste source files from either repository; all baselines will use clean-room PyTorch implementations grounded strictly in the published mathematical equations and `MIT` / `Apache-2.0` packages (`sbibm`, `sbi`, `neuralgbi`, `rnpe`, `PyTorch`).

---

## 3. Data Splitting, Preprocessing, and Zero-Leakage Protocol

1. **Train / Validation / Test Isolation:**
   - Every seed $s$ generates an independent simulator training set $\mathcal{D}_{\mathrm{train}}^{(s)}$ ($M = 50{,}000\text{--}100{,}000$), simulator validation set $\mathcal{D}_{\mathrm{val}}^{(s)}$ ($M_{\mathrm{val}} = 5{,}000$), and fixed **unseen evaluation suite** $\mathcal{D}_{\mathrm{test}}$ ($10$ `sbibm` ground-truth clean observations + $30$ held-out sparse/dense contaminated test observations per regime).
2. **Preprocessing Fitted Strictly on $\mathcal{D}_{\mathrm{train}}^{(s)}$:**
   - All coordinate medians $m_j$, MAD scales $s_j$, Plateau-IMQ thresholds, and Fisher-matched $\beta_0$ are frozen strictly from $\mathcal{D}_{\mathrm{train}}^{(s)} \cup \mathcal{D}_{\mathrm{val}}^{(s)}$ — **zero statistics are ever computed from $\mathcal{D}_{\mathrm{test}}$** (even for `n=1`, unlike `NSM-Bayes`'s `MinCovDet` test-set fit).
3. **Clean vs. Contaminated Evaluation Regimes (No Test Tuning):**
   - `R0_Clean`: Well-specified test draws $x^{\mathrm{obs}} \sim p(\cdot \mid \theta^\star)$.
   - `R1_SparseCoord`: $k \in \{1, 2, \lfloor d_x/3 \rfloor\}$ coordinates corrupted by heavy-tailed shift ($+5\sigma, +15\sigma, +50\sigma$).
   - `R2_DenseShift`: All coordinates shifted by model misspecification (e.g., `SIR` weekend reporting delay `-15%` or variance inflation $\sigma_{\mathrm{obs}} = 2\sigma_{\mathrm{sim}}$; `g-and-k` `10%` Huber contamination).
   - `R3_ExtremeOutlier`: Single-observation extreme spike (`+100\sigma`) testing strict `PIF` boundedness and runtime failure resilience.
