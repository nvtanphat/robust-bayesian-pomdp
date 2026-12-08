# Minimum Experiment Protocol & Scientific GO / NO-GO Gates

**Protocol Rule:** All hypotheses, corruption severities, metrics, and pass/fail gates below are locked **before** writing full training code or running Stage 1 GPU experiments. No test-set hyperparameter tuning is permitted.

---

## 1. Pre-Locked Falsifiable Hypotheses

- **H1 (Single-Observation Sparse-Coordinate Superiority):** At $n = 1$ under sparse coordinate contamination (`R1_SparseCoord`), `MCW-AGB` achieves strictly lower posterior `MMD^2` and higher true-parameter log-probability ($\log q(\theta^\star \mid x^{\mathrm{obs}})$) relative to the exact censored-coordinate reference posterior than `NPE`, `FIM-NPE`, `Route B AGB`, and scalar-IMQ `NSM-Bayes`, without collapsing clean-coordinate precision.
- **H2 (Bounded PIF Under Extreme Contamination):** Under extreme outlier scaling (`R3_ExtremeOutlier`, $+10\sigma \to +100\sigma$), `MCW-AGB`'s KL drift $\mathrm{KL}(q_\psi(\cdot \mid x_{\mathrm{clean}}) \| q_\psi(\cdot \mid x^{(c)}))$ saturates below a finite ceiling, whereas `NPE` and `Route B AGB` diverge or collapse to zero-width overconfident artifacts.
- **H3 (Multimodal Posterior Expressivity & Well-Specified Preservation):** On clean multimodal (`two_moons`, `slcp`) and correlated (`gaussian_linear`) tasks (`R0_Clean`), `MCW-AGB` preserves `C2ST <= 0.65` (close to target) and calibrated `95% HPD` coverage (`90%–98%`), whereas `NSM-Bayes-conj` fails structurally on multimodal tasks (`C2ST > 0.85`).
- **H4 (Amortization Speedup):** Test-time inference latency per observation (1,000 posterior draws) of `MCW-AGB` is `< 0.05 s` on T4/CPU (`>= 1000x` speedup over MCMC-based `NSM-Bayes`, `ACE`, and `RNPE`).

---

## 2. Primary Evaluation Metrics

1. **Posterior Accuracy vs. Clean / Censored Gold-Standard Reference:**
   - **Maximum Mean Discrepancy (`MMD^2`):** RBF-kernel `MMD^2(q_\psi, p_{\mathrm{ref}})` using `sbibm` / long HMC reference samples (on `R1_SparseCoord`, compared against the **exact oracle posterior conditioned only on clean coordinates $x_{\mathcal{U}}$**!).
   - **Classifier Two-Sample Test (`C2ST`):** `sbibm.metrics.c2st` (`0.50` = indistinguishable from true target).
   - **True Parameter NLL / Log-Prob:** $-\log q_\psi(\theta^\star \mid x^{\mathrm{obs}})$ and posterior RMSE $\sqrt{\mathbb{E}[(\theta - \theta^\star)^2]}$.
2. **Uncertainty Calibration:**
   - **95% & 50% HPD Empirical Coverage** (TARP / `sbibm` HDR) over held-out observations.
   - **Expected Calibration Error (SBC rank uniformity / KS-stat)** on `R0_Clean`.
3. **Diagnostic Criticism & Efficiency:**
   - **Coordinate Corruption Detection AUROC** using diagnostic `1 - w_j(x_j^{\mathrm{obs}})` vs ground-truth mask $\mathcal{C}$.
   - **Amortized Inference Wall-Clock Latency (ms/obs)** and **Effective Sample Size / training cost**.

---

## 3. Mandatory Gate Sequence (Gates 1–6)

| Gate | Stage | Decisive Verification Test | Explicit PASS Criteria | Explicit **NO-GO / PIVOT** Trigger |
|---|---|---|---|---|
| **Gate 1** | Local CPU Sanity (`0 GPU-h`) | Exact closed-form 2D/5D correlated Gaussian (`n=1`) verifying Stage 1 masked 1D-MDN + Stage 2 Reverse-KL flow vs analytical censored & clean posteriors | On `x_1 = 50, x_2 = 1`: clean-coord $\theta_2$ posterior mean within `0.15` of oracle `[0.0, 0.80]`; `MMD^2` `< 0.05` vs oracle | If masked conditional surrogate fails to recover clean-coord marginal or explodes -> fix/halt before GPU |
| **Gate 2** | Fail-Fast Pilot (`<= 6 GPU-h`) | Run full `MCW-AGB` vs `NPE`, `Route B AGB`, scalar `NSM-Bayes` on `two_moons` + `slcp` (`3` seeds) across `R0_Clean` & `R1_SparseCoord` | Beat scalar `NSM-Bayes` & `Route B` on `R1_SparseCoord` `MMD^2` by `>= 25%` AND maintain `two_moons` clean `C2ST <= 0.65` (proving multimodality!) | If `MCW-AGB` collapses modes on `two_moons` OR loses to scalar IMQ / `Route B` on `slcp` sparse corruption -> **NO-GO** |
| **Gate 3** | Main `sbibm` Benchmark (`<= 18 GPU-h`) | Full 5-seed evaluation across `gaussian_linear`, `two_moons`, `slcp`, `sir` vs all 6 baselines (`NPE`, `FIM-NPE`, `Route B`, `NSM-Bayes`, `NSM-Bayes-conj`, `RNPE`/`ACE`) | Statistically significant `MMD^2` / `NLL` win (paired Wilcoxon $p < 0.05$) on `R1` & `R3`, calibrated `95%` coverage (`>= 88%`), `<= 0.05s` latency | If `NPE` / `Route B` matches `MCW-AGB` within noise across corruptions or clean calibration drops below `80%` coverage -> **NO-GO** |
| **Gate 4** | High-Dim & `n>1` Stress (`<= 12 GPU-h`) | `g-and-k` (`n=100`, 10 seeds, `R2_DenseShift` Huber `10%`) & `lorenz96` (`5` seeds, `R1`/`R2`) | Matches or improves `NSM-Bayes` coverage (`>= 90%`) on `g-and-k` at `>1000x` faster inference; beats `Route B` under `lorenz96` corruption | Divergence / collapse on `Lorenz-96` summaries or `g-and-k` -> investigate summary masking or scope boundary |
| **Gate 5** | Mechanism Ablations (`<= 10 GPU-h`) | Remove one piece at a time: (a) No-Mask naive coord IMQ; (b) Scalar IMQ; (c) No $p_{\mathrm{aug}}$ off-manifold training; (d) No Plateau ($\tau_0=0$); (e) Conditional-residual $w_j^{\mathrm{cond}}$; (f) $\beta$ sensitivity | Each core mechanism ((a)–(d)) shows measurable degradation when ablated, confirming non-redundancy | If removing masking or off-manifold augmentation changes nothing -> mechanism is redundant (**Revision/NO-GO**) |
| **Gate 6** | Reproducibility Lock (`<= 4 GPU-h` reserve) | Fresh-seed deterministic reproduction run + exact LaTeX/JSON provenance verification (`0` unverified metrics) | All seeds/scripts run end-to-end from frozen configs | Any discrepancy voids claim until resolved |
