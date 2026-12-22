"""Post 3, figure 1: where the step's budget goes.

Gradient singular values (100, 10, 1).
Left, Frobenius budget (gradient descent): the squared stretches share one pot of eta^2.
  share_i = sigma_i^2 / sum sigma^2 ; stretch_i = eta * sigma_i / ||sigma||
Right, spectral budget (Muon): each direction is capped at eta, and Muon fills every cap.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

sig = np.array([100.0, 10.0, 1.0])
share = sig**2 / np.sum(sig**2)
stretch = sig / np.linalg.norm(sig)
print("Frobenius budget shares of eta^2:", ", ".join(f"{100 * s:.4f}%" for s in share))
print("  stretches (x eta):", ", ".join(f"{s:.5f}" for s in stretch))
print("  check: sum of squared stretches =", f"{np.sum(stretch**2):.6f}")
print("Spectral budget (Muon): stretches 1, 1, 1 (x eta)")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.5, 3.6),
                               gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.25))

# ---- left: one shared pot -------------------------------------------------
H, Y = 0.34, 0.0
GAP = 0.003                                    # thin surface gap between segments
starts = np.concatenate([[0], np.cumsum(share)[:-1]])
seg_colors = [fs.GD, fs.GD_DARK, fs.INK]
for x0, w, c in zip(starts, share, seg_colors):
    axL.barh(Y, max(w - GAP, 0.0006), left=x0, height=H, color=c, zorder=2)
axL.text(share[0] / 2, Y, "direction 1:  99%", ha="center", va="center",
         color=fs.SURFACE, fontsize=fs.FS)
end = 1.0
axL.annotate("direction 2: 1%", xy=(starts[1] + share[1] / 2, Y + H / 2),
             xytext=(0.80, Y + 0.42), ha="center", va="bottom",
             arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2,
                             shrinkB=1, connectionstyle="angle,angleA=0,angleB=70,rad=0"))
axL.annotate("direction 3: 0.01%", xy=(end, Y - H / 2), xytext=(0.80, Y - 0.42),
             ha="center", va="top",
             arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2,
                             shrinkB=1, connectionstyle="angle,angleA=0,angleB=-70,rad=0"))
axL.text(0, Y - 0.78, "stretches:  0.995η,  0.10η,  0.01η", ha="left", va="top",
         color=fs.INK2)
axL.set_xlim(0, 1.02)
axL.set_ylim(-0.95, 0.75)
axL.set_yticks([])
axL.set_xticks([0, 1])
axL.set_xticklabels(["0", "η²"])
for sp in ("left",):
    axL.spines[sp].set_visible(False)
axL.spines["bottom"].set_bounds(0, 1)
axL.set_xlabel("sum of squared stretches", labelpad=4)
axL.set_title("Frobenius budget: one shared pot", loc="left", fontsize=fs.FS,
              color=fs.INK, pad=24)
axL.text(0, 1.02, "the squared stretches must add up to η²", transform=axL.transAxes,
         ha="left", va="bottom", color=fs.INK2)

# ---- right: a cap per direction --------------------------------------------
x = np.arange(3)
axR.bar(x, 1.0, 0.42, color=fs.MUON, zorder=2)
axR.plot([-0.45, 2.45], [1.0, 1.0], color=fs.INK, lw=1.2, ls=(0, (4, 3)), zorder=3)
axR.text(2.55, 1.0, "cap η", ha="left", va="center")
for xi in x:
    axR.text(xi, 0.88, "η", ha="center", va="top", color=fs.INK)
axR.axhline(0, color=fs.AXIS, lw=fs.LW_THIN, zorder=3)
axR.set_xlim(-0.5, 3.1)
axR.set_ylim(0, 1.25)
axR.set_xticks(x)
axR.set_xticklabels([f"{i + 1}" for i in x], color=fs.INK, fontsize=fs.FS)
axR.set_xlabel("direction")
axR.tick_params(axis="x", length=0, pad=6)
axR.set_yticks([0, 1])
axR.set_yticklabels(["0", "η"])
axR.spines["bottom"].set_visible(False)
axR.set_ylabel("stretch")
axR.set_title("Spectral budget: a cap per direction", loc="left", fontsize=fs.FS,
              color=fs.INK, pad=24)
axR.text(0, 1.02, "each direction may move up to η", transform=axR.transAxes,
         ha="left", va="bottom", color=fs.INK2)

fs.save(fig, "p3fig1_budget")
