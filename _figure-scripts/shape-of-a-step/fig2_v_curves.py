"""Figure 2 (exercise bowl): per-step factors of gradient descent on L = 1/2 (w1^2 + 4 w2^2).

flat weight  w1: |1 - eta|      V with bottom at eta = 1, back to 1 at eta = 2
steep weight w2: |1 - 4 eta|    V with bottom at eta = 0.25, back to 1 at eta = 0.5
Both < 1  <=>  0 < eta < 0.5.  Best worst factor at eta = 2/5: 3/5 = 0.6.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

STEEP = fs.GD_DARK      # steep weight w2
FLAT = "#00b894"        # flat weight w1 (categorical slot 3, aqua)
FLAT_TEXT = "#00856b"   # darker step of the same hue, for legible text

eta = np.linspace(0, 2.2, 2201)
flat = np.abs(1 - eta)
steep = np.abs(1 - 4 * eta)

eta_star, f_star = 2 / 5, 3 / 5
worst = np.maximum(flat, steep)
i = np.argmin(worst)
print(f"crossing eta* = {eta_star}, factor = {f_star}")
print(f"grid check: argmin of max factor at eta = {eta[i]:.4f}, value {worst[i]:.4f}")
print(f"steps to 1000x: {np.log(1000) / np.log(1 / f_star):.2f}")

fig, ax = plt.subplots(figsize=(fs.WIDTH_1, 4.2))
YMAX = 1.5
CEIL = 0.5

# allowed band, set by the steep weight
ax.axvspan(0, CEIL, color=fs.GD_WASH, lw=0, zorder=0)
ax.axvline(CEIL, color=STEEP, lw=1.2, ls=(0, (4, 3)), zorder=2)
ax.text(CEIL + 0.03, 1.44, "ceiling η = 0.5\nset by the steep weight:\nbeyond it, $w_2$ blows up",
        ha="left", va="top", color=fs.INK, linespacing=1.3)

# reference line at 1
ax.axhline(1, color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
ax.text(2.23, 1.03, "grows", ha="left", va="bottom", color=fs.INK2, clip_on=False)
ax.text(2.23, 0.97, "shrinks", ha="left", va="top", color=fs.INK2, clip_on=False)

# curves: full strength inside the band, faded outside
inside = eta <= CEIL
for y, c in ((steep, STEEP), (flat, FLAT)):
    ax.plot(eta[inside], y[inside], color=c, lw=2.6, zorder=3)
    ax.plot(eta[~inside], y[~inside], color=c, lw=1.6, alpha=0.3, zorder=3)

# direct curve labels
ax.text(0.30, 1.28, "steep\n$w_2$", ha="right", va="center", color=STEEP,
        fontweight="semibold", linespacing=1.2)
ax.text(0.17, 0.93, "flat $w_1$", ha="left", va="bottom", color=FLAT_TEXT,
        fontweight="semibold", rotation=-21, rotation_mode="anchor")

# the wait: under the ceiling, the flat weight's factor stays above 1 - 0.5 = 0.5
ax.annotate("flat weight: under the ceiling its factor\nstays above 0.5, so it shrinks slowly.\nIt sets the wait.",
            xy=(0.47, 0.53), xytext=(0.62, 0.36), ha="left", va="center", linespacing=1.35,
            bbox=dict(boxstyle="square,pad=0.2", fc=fs.SURFACE, ec="none"),
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=3))
fs.dot(ax, eta_star, f_star, fs.INK, zorder=7)
ax.annotate("best η = 0.4: both |factors| 0.6", xy=(eta_star, f_star), xytext=(0.62, 0.72),
            ha="left", va="center", bbox=dict(boxstyle="square,pad=0.2", fc=fs.SURFACE, ec="none"),
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))

ax.set_xlim(0, 2.2)
ax.set_ylim(0, YMAX)
ax.set_xticks([0, 0.4, 0.5, 1, 1.5, 2])
ax.set_xticklabels(["0", "0.4", "0.5", "1", "1.5", "2"])
ax.set_yticks([0, 0.6, 1, 1.5])
ax.set_yticklabels(["0", "0.6", "1", "1.5"])
ax.set_xlabel("learning rate η")
ax.set_ylabel("|factor| per step")

fs.save(fig, "fig2_v_curves")
