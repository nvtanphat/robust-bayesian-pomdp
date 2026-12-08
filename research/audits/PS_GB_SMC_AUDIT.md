# Rigorous Bayesian ML Audit of `PS-GB-SMC`

> **Scope:** Independent mathematical, algorithmic, and novelty audit of `PS-GB-SMC` (`src/filters/ps_gb_smc.py`) after preserving the `NO-GO` result of the prior active-perception pilot (`results/ps_gb_smc_cpu_pilot.json`).

---

## 1. Implementation & Experimental Bugs Identified in Prior Pilot (`ps_gb_smc_cpu_pilot.py`)

1. **Probability Weights vs. Log-Weights Bug in `M2_asg_nis_dz` and `B8_nis_iae_simple`:**
   - `m2_asg_nis_dz_step` and `b8_nis_iae_simple_step` in `src/filters/asg_filter.py` return normalized **probability weights** `weights` ($\sum_i w_i = 1$), NOT log-weights `lw`.
   - `archive/scratch/ps_gb_smc_cpu_pilot.py` assigned the returned `weights` directly to `lw` and then computed `w = np.exp(lw - logsumexp(lw))` (`exp(w)`), destroying the likelihood signal for both `M2` and `B8` (`RMSE ~ 0.75`, `return ~ -65`).
2. **Unequal Total Particle Budget (`512` vs `128`) & Missing Ensemble Control:**
   - `PS_GB_SMC` ran `K=4` branches × `128` particles = **`512` total particles**, whereas `B0_standard_bayes`, `B3_beta_div`, `M2_asg_nis_dz`, and `B8_nis_iae_simple` only ran **`128` particles**.
   - No **fixed-weight ensemble** (`4 x 128 = 512` particles with static weights $q_0$) was included to isolate whether dynamic CRPS reweighting actually adds value over static BMA across the same $\beta$-grid.

---

## 2. Mathematical Audit (`PSGBSMCFilter`)

| Mathematical Claim | Audit Verdict | Exact Technical Finding |
|---|---|---|
| **Markov Regime Posterior $p(\beta_t \mid y_{1:t})$** | **Imprecise / Approximate** | `q_pred = Pi.T @ state.q` evolves regime probabilities as a Markov chain, **but** particles within branch $k$ propagate independently without IMM/Rao-Blackwellized conditional mixing $p(s_{t-1} \mid \beta_t=k, y_{1:t-1}) = \sum_j P(\beta_{t-1}=j \mid \beta_t=k, y_{1:t-1}) p(s_{t-1} \mid \beta_{t-1}=j, y_{1:t-1})$. Thus `PS-GB-SMC` is mathematically **DMA / online exponential-weights aggregation (`Raftery2010_DMA`) over $K$ independent `Beta-SMC` expert filters**, NOT an exact Markov-switching joint posterior. |
| **Conditional Particle Propagation** | **Branch-Independent Only** | Within each branch $k$, propagation $s_t^{(i,k)} \sim p(s_t \mid s_{t-1}^{(i,k)}, a_{t-1})$ and within-branch resampling are valid SMC updates for fixed $\beta_k$. However, after transient bursts (`burst_5x`), a collapsed branch ($\beta_1=0$) cannot be rejuvenated from healthier branches ($\beta_k > 0$), nor do robust branches contaminate $\beta_1=0$. |
| **CRPS Bounded Score Difference** | **Valid (With Mean-Projection Caveat)** | For fixed predictive distributions $P_k, P_j$ with finite first moments, $\sup_y |S_{\mathrm{CRPS}}(P_k, y) - S_{\mathrm{CRPS}}(P_j, y)| < \infty$ holds by triangle inequality. As $\|y\|_2 \to \infty$ along $u = y/\|y\|_2$, the gap saturates to $-\langle u, \mathbb{E}_{P_k}[X]-\mathbb{E}_{P_j}[X]\rangle + \text{const}$ rather than vanishing identically, so an outlier gives a bounded directional nudge at step $t$ while state bias registers at $t+1$ (1-step causal delay). |
| **Fisher Consistency ($q_t(1) \to 1$)** | **1-Step Expected Propriety Only (No Asymptotic Convergence)** | Prop. 3 shows $\mathbb{E}_{p_0}[S(\hat{p}_t^{(1)}, Y_t)] < \mathbb{E}_{p_0}[S(\hat{p}_t^{(k)}, Y_t)]$ when $\hat{p}_t^{(1)}$ equals the exact Bayes predictive density. It does **not** imply $q_t(1) \to 1$: symmetric Markov leakage $\epsilon_{\text{switch}} > 0$ pulls $q_t$ toward $1/K$, bounding stationary $q_\infty(1)$ strictly below $1$ (observed `clean` `E[beta] = 0.137`). |

---

## 3. Methodological Novelty Audit

| Prior Art Area | Key References | Exact Overlap & Boundary |
|---|---|---|
| **Dynamic Model Averaging (`DMA`)** | `Raftery2010_DMA` (*Technometrics*), `McAlinn2019_BPS` (*J. Econometrics*) | `Raftery2010_DMA` already runs $K$ parallel independent state-space filters and combines them via Markov switching / forgetting factor on $q_t(k)$ using 1-step-ahead predictive evaluation. `PS-GB-SMC` shares this exact parallel-expert DMA architecture. |
| **Generalized Bayesian Predictive Scoring** | `LoaizaMaya2021_FBP` (*JAE*), `Pacchiardi2024_ScoringLFI` (*EJS*), `Pacchiardi2024_ScoringForecast` (*JMLR*), `Grunwald2017_SafeBayes` | `LoaizaMaya2021_FBP` already uses $\exp(-\eta \sum_t \mathrm{CRPS}(\hat{p}_t^{(k)}, y_t))$ for Bayesian predictive model combination; `Pacchiardi2024` formalizes prequential Energy/CRPS generalized Bayes; `Grunwald2017` adapts learning rates prequentially. |
| **Adaptive `Beta-SMC` & Robust GBI Filtering** | `Boustati2020_BetaSMC` (*NeurIPS*), `DuranMartin2024_WoLF` (*ICML*), `Lee2025_LearningRate`, `Tanaka2024_GPC_SMC` | `Boustati2020_BetaSMC` supplies the exact per-branch $\beta$-divergence SMC weight update. Using CRPS-DMA (`Raftery2010` + `LoaizaMaya2021`) over a grid of `Boustati2020` $\beta$-SMC filters is a principled engineering/methodological synthesis, **not** a new fundamental Bayesian inference theorem. |

---

## 4. Audit Conclusion & Next Step

1. **Literature & Math Audit Summary:**
   - **Strengths:** Properly calibrated within-branch $\beta$-SMC updates, valid finite-first-moment bounded CRPS gap (preventing unbounded single-outlier log-score explosion), and a principled Bayesian synthesis avoiding NIS threshold heuristics.
   - **Limitations Disclosed:** Not an exact coupled Markov-switching SMC (it is parallel-expert CRPS-DMA), no asymptotic $q_t(1)\to 1$ convergence under $\epsilon_{\text{switch}}>0$, and modest methodological novelty (incremental synthesis of `DMA` + `Focused Bayesian Prediction` + `Beta-SMC`).
2. **Decision Before Final `GO/NO-GO`:**
   Execute **one** clean, locked, **equal-512-particle** Bayesian filtering CPU benchmark (`PS_GB_SMC_FILTERING_PROTOCOL.md`) fixing the `M2`/`B8` weight bug and adding the `512`-particle `B0`, `B3`, `M2`, `B8`, and `Fixed-Weight Ensemble` controls on primary Bayesian filtering metrics (`RMSE`, `state_CRPS`, `pred_CRPS`, `pred_log_score`, `cov90`), saving raw per-seed JSON—then issue the final unvarnished **`GO/NO-GO`** verdict.


---

## 5. Equal-`512`-Particle Bayesian Filtering Benchmark Results & Final `NO-GO` Verdict

Executed [ps_gb_smc_filtering_benchmark.py](file:///d:/Hoc-Bayesian/DOAN/archive/scratch/ps_gb_smc_filtering_benchmark.py) (`30` paired seeds, exogenous trajectory, equal `512`-particle budget, `M2`/`B8` weight bug fixed). Full per-seed results are saved in [ps_gb_smc_filtering_benchmark.json](file:///d:/Hoc-Bayesian/DOAN/results/ps_gb_smc_filtering_benchmark.json).

### Empirical Summary (30 Seeds, Mean Across Regimes)

| Regime | `B0_512` (`RMSE` / `sCRPS` / `cov90`) | `B3_512` | `M2_asg_512` | `FixedEns_512` | `Abl_LogScore_512` | `PS_GB_SMC_512` |
|---|---|---|---|---|---|---|
| `clean` | **`0.2588` / `0.2355`** / `0.869` | `0.2724` / `0.2481` / `0.890` | `0.2653` / `0.2423` / `0.851` | `0.3004` / `0.2742` / `0.860` | `0.2688` / `0.2436` / `0.883` | `0.2707` / `0.2446` / `0.883` |
| `student_t_df3` | `0.3372` / `0.3197` / `0.735` | `0.2772` / `0.2529` / `0.866` | **`0.2640` / `0.2401`** / `0.850` | `0.3203` / `0.2971` / `0.828` | `0.2876` / `0.2671` / `0.848` | `0.2781` / `0.2562` / **`0.870`** |
| `scale_3x` | `0.8586` / `0.9162` / `0.344` | `0.6195` / `0.5854` / `0.634` | `0.4166` / `0.3875` / `0.709` | `0.7135` / `0.7192` / `0.619` | `0.6586` / `0.6335` / `0.655` | `0.6118` / `0.5887` / `0.697` |
| `burst_5x` | `0.7324` / `0.7451` / `0.550` | `0.3885` / `0.3604` / `0.787` | **`0.3418` / `0.3184`** / `0.773` | `0.6199` / `0.5979` / `0.691` | `0.4299` / `0.4074` / `0.758` | `0.4131` / `0.3840` / **`0.791`** |
| `outlier_20pct` | `0.7829` / `0.8194` / `0.411` | **`0.2497` / `0.2263`** / **`0.920`** | `0.2685` / `0.2433` / `0.848` | `0.5964` / `0.5441` / `0.848` | `0.3681` / `0.3521` / `0.847` | `0.3144` / `0.2849` / `0.910` |

*(Note: on `scale_3x`, `B8_nis_512` achieved `RMSE=0.3755, sCRPS=0.3459, cov90=0.817`.)*

### Protocol Gate Evaluation (`PS_GB_SMC_FILTERING_PROTOCOL.md`)
1. **Clean Parity (`FAIL`):** `PS_GB_SMC_512` fails 5% non-inferiority vs `B0_bayes_512` on `RMSE` (`p = 0.412`) and `state_CRPS` (`p = 0.256`), with `q0_bayes = 0.401` (`E[beta] = 0.139`).
2. **Dynamic CRPS vs Static Ensemble & Log-Score (`PASS`):** `PS_GB_SMC_512` beats `FixedEns_512` (`p_holm <= 0.0228`) and `Abl_LogScore_DMA_512` (`RMSE`/`sCRPS`) across all 4 misspecified regimes.
3. **Competitiveness vs `512`-Particle Baselines (`FAIL`):** Once the weight bug is fixed and particle budget is equalized (`512`), **`M2_asg_512` strictly outperforms `PS_GB_SMC_512` on `RMSE` and `state_CRPS` across all 4 misspecified regimes (`p_holm <= 0.0393`)**, and fixed `B3_beta_512` beats `PS_GB_SMC_512` on `RMSE` in `student_t_df3`, `burst_5x`, and `outlier_20pct`.

### Final Verdict: **`NO-GO` (Confirmed)**
Because `PS-GB-SMC` offers only incremental DMA/FBP/`Beta-SMC` synthesis novelty, lacks exact conditional Markov-switching particle mixing, fails clean 5% parity with `512`-particle Bayes, and is strictly dominated on `RMSE` and `state_CRPS` by the fixed-budget `M2_asg_nis_dz` baseline (`512` particles), we issue a final **`NO-GO`** on `PS-GB-SMC` and retain `M2_asg_nis_dz` + `G0–G12` untouched.
