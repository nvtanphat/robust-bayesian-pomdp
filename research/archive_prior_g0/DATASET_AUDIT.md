# DATASET_AUDIT.md — Data Integrity & Protocol Verification

**Primary Benchmark:** `external/Bayesian-Conformal/Data/` (`AMD.csv`, `NVDA.csv`) + Synthetic Regime-Switching Non-Stationary Streams.

## 1. Dataset Characteristics
- **`AMD.csv`:** `9,435` daily OHLCV rows (`Date, Open, High, Low, Close, Volume`), reversed chronological order in raw CSV (must sort chronologically before online sequential evaluation!).
- **`NVDA.csv`:** `5,845` daily OHLCV rows, reversed chronological order in raw CSV.
- **Nonconformity Score:** Standardized one-step-ahead return volatility / absolute return $|r_t|$ or $|y_t - \hat{y}_t|$ normalized to $[0, 1]$ using causal running/initial bounds (no future-data leakage!).

## 2. Leakage & Integrity Checks
1. **Chronological ordering:** Raw CSVs are newest-first (`04/12/22` at row 0); any sequential online conformal experiment MUST sort ascending by `Date` so $t=1, \dots, T$ flows strictly forward in time.
2. **Causal normalization:** Computing $s_t \in [0, 1]$ using global `max(s)` over the full series leaks future volatility! We must use **causal** normalization (e.g., rolling/expanding causal scale or clipped `[0, 1]` score) to prevent look-ahead leakage.
3. **No test-set tuning:** All hyperparameters ($\gamma$ for ACI, `discount` for `DiscountedBayesian`, `n_bins`) must be set a priori or on a strictly causal warmup prefix (`t <= 500`), never tuned on the evaluation horizon.
