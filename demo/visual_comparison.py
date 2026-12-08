"""Visual comparison demo: Standard Bayes (B0) vs M2_asg_nis_dz
on heteroscedastic 2D active-perception tracking under clean and corrupted regimes.
Saves outputs/demo/standard_bayes_vs_m2_demo.png and prints quantitative summary.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.filters.asg_filter import m2_asg_nis_dz_step
from src.utils.paths import RESULTS_DIR


def obs_sigma(pos: np.ndarray) -> np.ndarray:
    """Heteroscedastic LightDark-style observation std: sharp at x=5 (light strip), noisy away."""
    dist_to_strip = np.abs(pos[..., 0] - 5.0)
    sig = 0.08 + 0.35 * (dist_to_strip ** 2)
    return np.stack([sig, sig], axis=-1)


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    M = len(weights)
    positions = (rng.random() + np.arange(M)) / M
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def simulate_regime(regime: str, seed: int = 0, T: int = 30, M: int = 64):
    rng = np.random.default_rng(seed)
    x = np.array([2.0, 2.0])
    # Deterministic active-sensing-like trajectory: move toward light strip x=5, then toward goal (0,0)
    actions = []
    for t in range(T):
        if t < 12:
            a = np.array([0.25, -0.08])
        else:
            a = np.array([-0.26, -0.06])
        actions.append(a)

    # Particle sets for B0 and M2 initialized identically
    p0 = rng.normal(loc=x, scale=0.6, size=(M, 2))
    p_b0, lw_b0 = p0.copy(), np.full(M, -np.log(M))
    p_m2, lw_m2, trk = p0.copy(), np.full(M, -np.log(M)), 1.0

    xs, b0_err, m2_err, alphas, z2s = [], [], [], [], []
    for t, a in enumerate(actions):
        x = x + a + rng.normal(0.0, 0.05, size=2)
        sig_true = obs_sigma(x)
        # Generate observation
        if regime == "clean":
            y = x + sig_true * rng.normal(size=2)
        elif regime == "outlier_20pct":
            if rng.random() < 0.20:
                y = x + 3.0 * rng.normal(size=2)
            else:
                y = x + sig_true * rng.normal(size=2)
        elif regime == "scale_mismatch_3x":
            y = x + (3.0 * sig_true) * rng.normal(size=2)
        elif regime == "unseen_skewed_burst_t5_12":
            if 5 <= t <= 12:
                y = x + 2.5 + (4.0 * sig_true) * rng.normal(size=2)
            else:
                y = x + sig_true * rng.normal(size=2)
        else:
            raise ValueError(regime)

        # Propagate both filters with identical process noise
        proc = rng.normal(0.0, 0.08, size=(M, 2))
        p_b0 = p_b0 + a + proc
        p_m2 = p_m2 + a + proc

        # B0 update
        sig_b0 = obs_sigma(p_b0)
        r_b0 = np.mean(((y[None, :] - p_b0) / sig_b0) ** 2, axis=-1)
        lw_b0 = lw_b0 - 0.5 * 2.0 * r_b0 - np.sum(np.log(sig_b0), axis=-1)
        lw_b0 -= np.max(lw_b0)
        w_b0 = np.exp(lw_b0)
        w_b0 /= np.sum(w_b0)

        # M2 update
        sig_m2 = obs_sigma(p_m2)
        w_m2, trk, alpha_t, z2 = m2_asg_nis_dz_step(y, p_m2, sig_m2, lw_m2, trk)
        lw_m2 = np.log(np.maximum(w_m2, 1e-30))

        mean_b0 = np.sum(w_b0[:, None] * p_b0, axis=0)
        mean_m2 = np.sum(w_m2[:, None] * p_m2, axis=0)
        xs.append(x.copy())
        b0_err.append(float(np.linalg.norm(mean_b0 - x)))
        m2_err.append(float(np.linalg.norm(mean_m2 - x)))
        alphas.append(alpha_t)
        z2s.append(z2)

        # Systematic resample when ESS < M/2
        if 1.0 / np.sum(w_b0 ** 2) < 0.5 * M:
            idx = systematic_resample(w_b0, rng)
            p_b0, lw_b0 = p_b0[idx], np.full(M, -np.log(M))
        if 1.0 / np.sum(w_m2 ** 2) < 0.5 * M:
            idx = systematic_resample(w_m2, rng)
            p_m2, lw_m2 = p_m2[idx], np.full(M, -np.log(M))

    return np.array(b0_err), np.array(m2_err), np.array(alphas), np.array(z2s)


def main():
    regimes = [
        ("clean", "Clean (Nominal Sensor)"),
        ("outlier_20pct", "Outlier 20% (Impulse)"),
        ("scale_mismatch_3x", "Scale Mismatch 3x"),
        ("unseen_skewed_burst_t5_12", "Skewed Burst (t=5..12)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for col, (reg, title) in enumerate(regimes):
        b0_errs, m2_errs, alphas, z2s = [], [], [], []
        for s in range(20):
            be, me, al, z2 = simulate_regime(reg, seed=s)
            b0_errs.append(be)
            m2_errs.append(me)
            alphas.append(al)
            z2s.append(z2)
        b0_m, m2_m = np.mean(b0_errs, axis=0), np.mean(m2_errs, axis=0)
        al_m = np.mean(alphas, axis=0)
        t = np.arange(len(b0_m))

        ax_top = axes[0, col]
        ax_top.plot(t, b0_m, label="B0 (Standard Bayes)", color="#d62728", lw=2)
        ax_top.plot(t, m2_m, label="M2_asg_nis_dz", color="#1f77b4", lw=2)
        ax_top.set_title(title, fontsize=11, fontweight="bold")
        if col == 0:
            ax_top.set_ylabel("Mean Euclidean Error")
            ax_top.legend(fontsize=8)
        ax_top.grid(alpha=0.3)

        ax_bot = axes[1, col]
        ax_bot.plot(t, al_m, color="#2ca02c", lw=2, label=r"$\alpha_t$ (M2 scale)")
        ax_bot.set_ylim(-0.05, 1.08)
        ax_bot.set_xlabel("Timestep t")
        if col == 0:
            ax_bot.set_ylabel(r"Scaling $\alpha_t$")
            ax_bot.legend(fontsize=8)
        ax_bot.grid(alpha=0.3)
        print(f"{reg:28s} | B0_RMSE={np.mean(b0_m):.3f} | M2_RMSE={np.mean(m2_m):.3f} | mean_alpha={np.mean(al_m):.3f}")

    fig.suptitle("Standard Bayes (B0) vs M2_asg_nis_dz: Clean Deadzone Preservation & Misspecification Defense (20-Seed Demo)", fontsize=12)
    fig.tight_layout()
    out_dir = RESULTS_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "standard_bayes_vs_m2_demo.png"
    fig.savefig(out_png, dpi=160)
    print("Saved demo plot to", out_png)


if __name__ == "__main__":
    main()
