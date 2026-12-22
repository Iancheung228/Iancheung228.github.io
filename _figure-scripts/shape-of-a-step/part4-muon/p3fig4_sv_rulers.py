"""Post 3, figure 4: Part 2's norm picture, redrawn in singular-value space.

Axes: the step's stretch along the gradient's direction 1 and direction 2.
Gradient stretches (10, 1). Best point = the point of the ball furthest along (10, 1).
  Frobenius budget: unit circle -> (10, 1)/||(10, 1)|| = (0.995, 0.0995)   gradient descent
  spectral budget:  unit square -> corner (1, 1)                           Muon
Styling follows post 2's p2fig2_unit_balls (pale-filled ball, grey -g arrow, colored step).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

import figstyle as fs

fs.apply()

g = np.array([10.0, 1.0])
d = g / np.linalg.norm(g)
best_circle = d
best_square = np.sign(g)
print(f"gradient direction (unit) = {np.round(d, 4)}")
print(f"Frobenius (circle) best point = {np.round(best_circle, 4)}  -> gradient descent")
print(f"spectral (square) best point  = {np.round(best_square, 4)}  -> Muon")
t = np.linspace(0, 2 * np.pi, 200001)
c = np.c_[np.cos(t), np.sin(t)]
sq = c / np.abs(c).max(axis=1, keepdims=True)
print(f"  brute force: circle {np.round(c[np.argmax(c @ g)], 4)}, square {np.round(sq[np.argmax(sq @ g)], 4)}")

LO, HI = -0.2, 1.35
# only the first quadrant of each ball is drawn (stretches are >= 0); this also keeps
# the strip below the w1 axis free for the gradient's label
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.3))
panels = [
    (axes[0], Wedge((0, 0), 1, 0, 90), fs.GD, best_circle, "Frobenius budget: a circle"),
    (axes[1], Rectangle((0, 0), 1, 1), fs.MUON, best_square, "Spectral budget: a square"),
]
for ax, patch, color, best, title in panels:
    patch.set(facecolor=fs.wash(color, 0.08), edgecolor=color, lw=1.2, zorder=1)
    ax.add_patch(patch)
    ax.axhline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.axvline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    # gradient direction (grey), the same in both panels
    ax.annotate("", xy=1.3 * d, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=fs.NEUTRAL_ARROW, lw=1.3,
                                mutation_scale=12, shrinkA=0, shrinkB=0), zorder=2)
    ax.text(1.33, -0.04, "gradient: stretches 10 and 1, this way", ha="right",
            va="top", color=fs.INK2)
    # chosen step
    ax.annotate("", xy=best, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=15,
                                shrinkA=0, shrinkB=5), zorder=3)
    fs.dot(ax, *best, color, zorder=5)
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.tick_params(length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("step's stretch along direction 1")
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=8)
axes[0].set_ylabel("along direction 2")
axes[1].set_ylabel("along direction 2")

axes[0].text(0.86, 0.26, "gradient descent:\n(0.995, 0.10)", ha="right", va="bottom",
             linespacing=1.3)
axes[1].text(1.33, 1.08, "Muon: (1, 1), the corner", ha="right", va="bottom")

fig.subplots_adjust(wspace=0.3)
fs.save(fig, "p3fig4_sv_rulers")
