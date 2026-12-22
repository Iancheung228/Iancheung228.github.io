"""Post 2, figure 2: the norm's unit ball decides the step.

Same downhill direction -g in all three panels. The step is the point of the ball
that goes furthest along -g (maximizes -g . delta).
  Euclidean     ||delta||_2 <= 1           -> step along -g             (gradient descent)
  H-norm        delta^T H delta <= c        -> step along -H^{-1} g      (Newton)
  max norm      ||delta||_inf <= 1         -> step = sign(-g), a corner (sign descent)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle

import figstyle as fs

fs.apply()

neg_g = np.array([-0.9, -0.45])
neg_g = neg_g / np.linalg.norm(neg_g)
g = -neg_g

# H = diag(1, 9) rather than the running example's diag(1, 100): with 100 the
# ellipse is 10x thinner than wide and reads as a line at this size.
H = np.diag([1.0, 9.0])
Hinv = np.linalg.inv(H)
# Pick c so the ball's edge passes through the bottom of the bowl. If g = H w,
# the bottom sits at delta = -H^{-1} g, and the Newton step lands exactly on it.
newton_full = -Hinv @ g
c = float(newton_full @ H @ newton_full)        # = g^T H^{-1} g

step_gd = neg_g                                  # max -g.d on the unit circle
step_newton = newton_full                        # max -g.d on {d^T H d <= c}
step_sign = np.sign(neg_g)                       # max -g.d on the unit square

print(f"-g (unit length)          = {np.round(neg_g, 4)}")
print(f"Euclidean    -> GD step     = {np.round(step_gd, 4)}")
print(f"H-norm       -> Newton step = {np.round(step_newton, 4)}   (H = diag(1, 9), c = {c:.4f})")
print(f"max norm     -> sign step   = {np.round(step_sign, 4)}")
# brute-force check: the drawn step really is the best point on each ball
t = np.linspace(0, 2 * np.pi, 200001)
circ = np.c_[np.cos(t), np.sin(t)]
ell = np.c_[np.sqrt(c) * np.cos(t), np.sqrt(c / 9) * np.sin(t)]
sq = circ / np.abs(circ).max(axis=1, keepdims=True)
for name, pts, s in (("GD", circ, step_gd), ("Newton", ell, step_newton), ("sign", sq, step_sign)):
    best = pts[np.argmax(pts @ neg_g)]
    print(f"  check {name:6s}: best boundary point {np.round(best, 4)}")

LIM = 1.45
specs = [
    ("p2fig2a_euclidean", Circle((0, 0), 1), fs.GD, step_gd, "Euclidean norm $\\|\\Delta\\|_2$"),
    ("p2fig2b_hnorm", Ellipse((0, 0), 2 * np.sqrt(c), 2 * np.sqrt(c / 9)), fs.NEWTON, step_newton,
     "H-norm $\\|\\Delta\\|_H$, $H = \\mathrm{diag}(1, 9)$"),
    ("p2fig2c_max", Rectangle((-1, -1), 2, 2), fs.SIGN, step_sign, "max norm $\\|\\Delta\\|_\\infty$"),
]
for name, patch, color, step, title in specs:
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    patch.set(facecolor=fs.wash(color, 0.08), edgecolor=color, lw=1.2, zorder=1)
    ax.add_patch(patch)
    ax.axhline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.axvline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.annotate("", xy=1.3 * neg_g, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=fs.NEUTRAL_ARROW, lw=1.3,
                                mutation_scale=12, shrinkA=0, shrinkB=0), zorder=2)
    ax.annotate("", xy=step, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=15,
                                shrinkA=0, shrinkB=5), zorder=3)
    fs.dot(ax, *step, color, zorder=5)
    tip = 1.3 * neg_g
    if name == "p2fig2c_max":
        ax.text(tip[0] - 0.05, tip[1] + 0.12, "$-g$", ha="center", va="bottom", color=fs.INK2)
        ax.text(step[0] + 0.12, step[1] - 0.05, "$d^*$", ha="left", va="top", color=color)
    else:
        ax.text(tip[0], tip[1] - 0.1, "$-g$", ha="center", va="top", color=fs.INK2)
        ax.text(step[0] + 0.05, step[1] + 0.12, "$d^*$", ha="center", va="bottom", color=color)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("left", "bottom", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="center", fontsize=fs.FS, color=fs.INK, pad=6)
    fs.save(fig, name)
    plt.close(fig)
