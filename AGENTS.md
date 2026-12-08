# AGENTS.md — Autonomous Bayesian Research Agent Rules

1. **Workflow:** Problem-first -> Reproduction-first -> Fail Fast -> Minimum Decisive Experiment -> Scientific GO/NO-GO.
2. **Focus:** Bayesian Decision Models, POMDP, Active Perception, Bayesian Sequential Decision-Making, and related principled Bayesian methods.
3. **Integrity:**
   - Never fabricate citations, datasets, logs, checkpoints, or results.
   - Never tune hyperparameters on test sets or cherry-pick seeds/metrics.
   - Accept negative results and pivot/stop early if a direction fails scientific gates.
4. **Two-Track Strategy:**
   - **Track A (Coursework):** Reproduce and implement a solid Bayesian method so the course project is guaranteed complete.
   - **Track B (Research):** Test a clear, falsifiable research hypothesis; develop an improvement and manuscript only if evidence supports it.
5. **Compute:** Local CPU for lightweight checks/analysis; Kaggle CLI (Tesla T4 GPU / CPU) for training and benchmarks, keeping credentials secure and kernels private.
