"""Part 2b, figure 2: sign descent at s = 0.1, full-speed steps of size eta.
Each step moves +eta toward the minimizer with probability p = Phi(0.1) = 0.540, else -eta.
Total progress after k steps: mean 0.0797 k eta (the drift), standard deviation 0.997 sqrt(k) eta (the wobble).
Magenta: 30 simulated runs. Black: the drift. Band: drift +- one standard deviation.
Markers at k = 100 (8 +- 10) and k = 625 (50 +- 25).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import figstyle as fs

fs.apply()
p = norm.cdf(0.1); m = 2 * p - 1; sd1 = np.sqrt(1 - m * m)
K = 700
k = np.arange(K + 1)
rng = np.random.default_rng(3)
steps = np.where(rng.random((30, K)) < p, 1, -1)
paths = np.concatenate([np.zeros((30, 1)), steps.cumsum(1)], 1)
fig, ax = plt.subplots(figsize=(fs.WIDTH_1, 3.8))
for path in paths:
    ax.plot(k, path, color=fs.SIGN, lw=0.7, alpha=0.22)
drift, wob = m * k, sd1 * np.sqrt(k)
ax.fill_between(k, drift - wob, drift + wob, color=fs.INK, alpha=0.07, lw=0)
ax.plot(k, drift + wob, color=fs.INK2, lw=0.8, ls=(0, (4, 3)))
ax.plot(k, drift - wob, color=fs.INK2, lw=0.8, ls=(0, (4, 3)))
ax.plot(k, drift, color=fs.INK, lw=fs.LW)
ax.axhline(0, color=fs.AXIS, lw=0.8)
BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
for kk, txt, x, ha in ((100, "after 100 steps:\n8 ± 10", 100, "center"), (625, "after 625 steps:\n50 ± 25", 625, "center")):
    fs.dot(ax, kk, m * kk, fs.INK, zorder=6)
    ax.errorbar(kk, m * kk, yerr=sd1 * np.sqrt(kk), color=fs.INK, lw=1.4, capsize=4, zorder=6)
    ax.text(x, -48, txt, fontsize=fs.FS_SMALL, color=fs.INK, ha=ha, va="center", bbox=BOX, zorder=7)
ax.text(300, m * 300 - 6, "average progress: 0.08 per step", ha="left", va="top", fontsize=fs.FS_SMALL, color=fs.INK, bbox=BOX, zorder=7)
ax.text(690, m * 690 + sd1 * np.sqrt(690) + 14, "average ± one standard deviation", ha="right", va="bottom",
        fontsize=fs.FS_SMALL, color=fs.INK2, bbox=BOX, zorder=7)
ax.set_xlim(0, K); ax.set_ylim(-70, 140)
ax.set_xlabel("number of steps $k$")
ax.set_ylabel(r"progress toward the minimizer" "\n" r"(in units of $\eta$)")
ax.set_title(r"Sign descent at $s = 0.1$: 30 runs", loc="left", fontsize=fs.FS, color=fs.INK)
fs.save(fig, "p2bfig2_drift_wobble")
