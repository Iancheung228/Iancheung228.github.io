"""Figure 0 (opening): gradient descent zigzags down a narrow valley.

L(w) = 1/2 (w1^2 + 100 w2^2), start (6, 0.8), eta = 2/101 (the best fixed step), 60 steps.
Level sets drawn as whole ellipses w1^2 + 100 w2^2 = r^2 (semi-axes r and r/10); the start sits on r = 10.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

lam = np.array([1.0, 100.0])
w0 = np.array([6.0, 0.8])
ETA = 2 / 101
N_SHOW = 60

w = w0.copy()
path = [w.copy()]
k_1000 = None
for k in range(1, 5000):
    w = w - ETA * lam * w
    path.append(w.copy())
    if k_1000 is None and np.linalg.norm(w) < np.linalg.norm(w0) / 1000:
        k_1000 = k
        break
path = np.array(path)
print(f"after {N_SHOW} steps: w = {path[N_SHOW].round(4)}, ||w|| = "
      f"{np.linalg.norm(path[N_SHOW]):.4f} (start {np.linalg.norm(w0):.4f})")
print(f"steps until ||w|| < ||w0||/1000: {k_1000}")

xlim, ylim = (-11, 11), (-1.3, 1.3)
fig, ax = plt.subplots(figsize=(fs.WIDTH_1, 3.6))
t = np.linspace(0, 2 * np.pi, 400)
radii = [2, 4, 6, 8, 10]
fills = fs.CONTOUR_FILLS
ax.set_facecolor(fills[5])
for r, fc in zip(radii[::-1], fills[4::-1]):
    ax.fill(r * np.cos(t), r / 10 * np.sin(t), color=fc, zorder=0, lw=0)
for r in radii:
    ax.plot(r * np.cos(t), r / 10 * np.sin(t), color=fs.AXIS, lw=0.9, zorder=1)
ax.text(0, 1.06, "each ellipse: one loss level", ha="center", va="bottom", color=fs.INK2,
        fontsize=fs.FS_SMALL)

p = path[:N_SHOW + 1]
ax.plot(p[:, 0], p[:, 1], color=fs.GD, lw=fs.LW_THIN, zorder=2)
ax.plot(p[1:, 0], p[1:, 1], "o", ms=3.6, mfc=fs.GD, mec=fs.SURFACE, mew=0.8, zorder=3)

fs.dot(ax, *w0, fs.INK, zorder=5)
ax.text(w0[0] + 0.35, w0[1] + 0.05, "start", ha="left", va="bottom")
ax.plot(0, 0, marker="+", ms=11, mew=1.8, color=fs.INK, zorder=5)
ax.text(-0.3, -0.12, "minimum", ha="right", va="top")

ax.text(-10.6, -1.22,
        f"after {N_SHOW} steps, still far from the minimum; "
        f"{k_1000} steps to get 1000× closer",
        ha="left", va="bottom", color=fs.INK)

ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_xticks([-10, -5, 0, 5, 10])
ax.set_yticks([-1, 0, 1])
ax.set_xlabel("$w_1$  (flat direction)")
ax.set_ylabel("$w_2$  (steep direction)")
ax.text(11, 1.3, "vertical axis stretched", ha="right", va="bottom", color=fs.INK2,
        fontsize=fs.FS_SMALL)

fs.save(fig, "fig0_zigzag")
