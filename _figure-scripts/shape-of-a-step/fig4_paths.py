"""Figure 4: paths of gradient descent and momentum on L = 1/2 (w1^2 + 100 w2^2).

Start (1, 1). GD: eta = 2/101. Momentum (heavy ball): beta = 81/121, eta = 4/121, v0 = 0.
Also counts steps until ||w|| < ||w0|| / 1000.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

lam = np.array([1.0, 100.0])
w0 = np.array([1.0, 1.0])
N_SHOW = 56  # same budget for both panels: momentum is done at step 56


def run_gd(eta, n):
    w = w0.copy()
    path = [w.copy()]
    for _ in range(n):
        w = w - eta * lam * w
        path.append(w.copy())
    return np.array(path)


def run_mom(beta, eta, n):
    w, v = w0.copy(), np.zeros(2)
    path = [w.copy()]
    for _ in range(n):
        v = beta * v + lam * w
        w = w - eta * v
        path.append(w.copy())
    return np.array(path)


def steps_to(path, frac=1e-3):
    norms = np.linalg.norm(path, axis=1)
    idx = np.nonzero(norms < norms[0] * frac)[0]
    return int(idx[0])


gd = run_gd(2 / 101, 2000)
mom = run_mom(81 / 121, 4 / 121, 2000)
k_gd, k_mom = steps_to(gd), steps_to(mom)
print(f"steps until ||w|| < ||w0||/1000:  GD = {k_gd},  momentum = {k_mom}")
print(f"after {N_SHOW} steps: ||w|| GD = {np.linalg.norm(gd[N_SHOW]):.4f}, "
      f"momentum = {np.linalg.norm(mom[N_SHOW]):.2e}")
print(f"momentum max |w2| over shown steps = {np.abs(mom[:N_SHOW + 1, 1]).max():.3f}; "
      f"min w1 = {mom[:N_SHOW + 1, 0].min():.4f}")

xlim = (-0.3, 1.2)

ylim = (-4.1, 4.1)

# Pale filled contours. The window must reach |w2| ~ 3.7 to hold the momentum
# path, and L's level sets are 10:1 ellipses, so here they show as horizontal
# bands: the bands are the valley walls. Levels named by their w2-axis crossing.
W1, W2 = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
Lgrid = 0.5 * (W1**2 + 100 * W2**2)
levels = [50 * c**2 for c in (0.5, 1.0, 2.0, 3.0, 4.0)]

fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 4.3), sharey=True)

panels = [
    (axes[0], gd[:N_SHOW + 1], fs.GD, "Gradient descent,  η = 2/101", k_gd),
    (axes[1], mom[:N_SHOW + 1], fs.MOM, "Momentum,  β = 81/121,  η = 4/121", k_mom),
]
for ax, path, color, title, k in panels:
    ax.contourf(W1, W2, Lgrid, levels=[0] + levels + [Lgrid.max() + 1],
                colors=fs.CONTOUR_FILLS, zorder=0)
    ax.contour(W1, W2, Lgrid, levels=levels, colors=fs.CONTOUR_LINE, linewidths=0.6,
               zorder=1)
    ax.plot(path[:, 0], path[:, 1], color=color, lw=fs.LW_THIN, zorder=2, alpha=0.9)
    ax.plot(path[1:, 0], path[1:, 1], "o", ms=3.6, mfc=color, mec=fs.SURFACE, mew=0.8,
            zorder=3)
    # start and minimizer
    fs.dot(ax, *w0, fs.INK, zorder=5)
    ax.text(w0[0] + 0.04, w0[1], "start", ha="left", va="center")
    ax.plot(0, 0, marker="+", ms=11, mew=1.8, color=fs.INK, zorder=5)
    ax.text(-0.03, -0.22, "$w^*$", ha="right", va="top")

    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=26)
    ax.text(0, 1.03, rf"$\|w^{{(t)}}\| < \|w^{{(0)}}\|\,/\,1000$ after {k} steps",
            transform=ax.transAxes, ha="left", va="bottom", color=fs.INK2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("flat weight $w_1$")

axes[0].set_yticks([-4, -2, 0, 2, 4])
axes[0].set_ylabel("steep weight $w_2$")
axes[1].tick_params(axis="y", left=False)
axes[1].spines["left"].set_visible(False)
axes[0].text(1.18, -3.9, f"first {N_SHOW} steps shown", ha="right", va="bottom",
             color=fs.INK2)

fig.subplots_adjust(wspace=0.08)
fs.save(fig, "fig4_paths")
