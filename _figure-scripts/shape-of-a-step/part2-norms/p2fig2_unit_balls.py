"""Post 2, figure 2: the norm's unit ball decides the step.

Same gradient g in all three panels. Each panel is drawn in step space: the origin is the
current point, a point of the plane is a step Delta. The steepest descent direction d* is the
point of the unit ball that goes furthest along -g (maximizes -g . d).
  Euclidean     ||d||_2 <= 1            -> d* along -g                  (gradient descent)
  H-norm        d^T H d <= 1            -> d* along -H^{-1} g           (Newton)
  max norm      ||d||_inf <= 1          -> d* = sign(-g), a corner      (sign descent)
Encoding (all panels): -g = thin dashed grey arrow from the origin, drawn at its true length
|g| = 1.4 and on top of d* (as in p2fig1), so where they coincide both show; d* = thick ink arrow ending on the ball; the ball keeps its method's
colour. Panel b also marks the minimizer of the second-order Taylor model
m(Delta) = g^T Delta + 1/2 Delta^T H Delta, which is Delta = -H^{-1} g (the Newton step with
eta = 1), and checks that d* points at it.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle

import figstyle as fs

fs.apply()
DSTAR = fs.INK            # d* has one colour in all three panels

G_LEN = 1.4               # |g|, the drawn length of -g
neg_g_dir = np.array([-0.9, -0.45])
neg_g_dir = neg_g_dir / np.linalg.norm(neg_g_dir)
g = -G_LEN * neg_g_dir

# H = diag(1, 9) rather than the running example's diag(1, 100): with 100 the
# ellipse is 10x thinner than wide and reads as a line at this size.
H = np.diag([1.0, 9.0])
Hinv = np.linalg.inv(H)
taylor_min = -Hinv @ g                            # minimizer of g.D + 1/2 D^T H D


def unit(v):
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


step_gd = unit(-g)                                # max -g.d on the unit circle
step_newton = taylor_min / np.sqrt(taylor_min @ H @ taylor_min)   # max -g.d on {d^T H d <= 1}
step_sign = np.sign(-g)                           # max -g.d on the unit square

print(f"g = {np.round(g, 4)}, |g| = {np.linalg.norm(g):.4f}")
print(f"Euclidean -> d* = {np.round(step_gd, 4)}")
print(f"H-norm    -> d* = {np.round(step_newton, 4)}  (H = diag(1, 9), ||d*||_H = "
      f"{np.sqrt(step_newton @ H @ step_newton):.4f})")
print(f"max norm  -> d* = {np.round(step_sign, 4)}")
print(f"Taylor-model minimizer -H^-1 g = {np.round(taylor_min, 4)}, "
      f"its H-norm = {np.sqrt(taylor_min @ H @ taylor_min):.4f} (> 1: outside the ball)")
print(f"angle(d*_H, -H^-1 g) = {angle_deg(step_newton, taylor_min):.2e} deg; "
      f"angle(d*_H, -g) = {angle_deg(step_newton, -g):.2f} deg")
# the model's gradient vanishes there
print(f"grad of Taylor model at -H^-1 g: {np.round(g + H @ taylor_min, 12)}")
# brute-force check: the drawn d* really is the best point on each ball
t = np.linspace(0, 2 * np.pi, 400001)
circ = np.c_[np.cos(t), np.sin(t)]
ell = np.c_[np.cos(t), np.sin(t) / 3]
sq = circ / np.abs(circ).max(axis=1, keepdims=True)
for name, pts, s in (("GD", circ, step_gd), ("Newton", ell, step_newton), ("sign", sq, step_sign)):
    best = pts[np.argmax(pts @ -g)]
    print(f"  check {name:6s}: best boundary point {np.round(best, 4)} vs drawn {np.round(s, 4)}")
# brute-force check of the Taylor-model minimizer on a grid
xx, yy = np.meshgrid(np.linspace(-2, 2, 2001), np.linspace(-2, 2, 2001))
m = g[0] * xx + g[1] * yy + 0.5 * (H[0, 0] * xx**2 + H[1, 1] * yy**2)
k = np.unravel_index(np.argmin(m), m.shape)
print(f"  check Taylor minimizer on grid: ({xx[k]:.3f}, {yy[k]:.3f})")

LIM = 1.45
specs = [
    ("p2fig2a_euclidean", Circle((0, 0), 1), fs.GD, step_gd, "Euclidean norm $\\|\\Delta\\|_2$"),
    ("p2fig2b_hnorm", Ellipse((0, 0), 2, 2 / 3), fs.NEWTON, step_newton,
     "H-norm $\\|\\Delta\\|_H$, $H = \\mathrm{diag}(1, 9)$"),
    ("p2fig2c_max", Rectangle((-1, -1), 2, 2), fs.SIGN, step_sign, "max norm $\\|\\Delta\\|_\\infty$"),
]
tip = -g
for name, patch, color, step, title in specs:
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    patch.set(facecolor=fs.wash(color, 0.08), edgecolor=color, lw=1.2, zorder=1)
    ax.add_patch(patch)
    ax.axhline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.axvline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    # -g: dashed grey from the origin, drawn over d* so a coincidence (panel a) stays visible
    u = unit(tip)
    neck = tip - 0.09 * u
    ax.plot([0, neck[0]], [0, neck[1]], color=fs.NEUTRAL_ARROW, lw=1.4, ls=(0, (3.5, 2.5)),
            dash_capstyle="butt", zorder=4)
    ax.annotate("", xy=tip, xytext=neck - 0.002 * u,
                arrowprops=dict(arrowstyle="-|>", color=fs.NEUTRAL_ARROW, lw=1.4,
                                mutation_scale=12, shrinkA=0, shrinkB=0), zorder=4)
    # d*: thick ink arrow to the ball's edge
    ax.annotate("", xy=step, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=DSTAR, lw=2.6, mutation_scale=16,
                                shrinkA=0, shrinkB=5), zorder=3)
    fs.dot(ax, *step, DSTAR, zorder=5)
    ax.text(tip[0], tip[1] - 0.1, "$-g$", ha="center", va="top", color=fs.INK2)
    if name == "p2fig2c_max":
        ax.text(step[0] + 0.12, step[1] - 0.05, "$d^*$", ha="left", va="top", color=fs.INK)
    elif name == "p2fig2b_hnorm":
        ax.text(-0.5, 0.05, "$d^*$", ha="center", va="bottom", color=fs.INK)
        ax.plot(*taylor_min, marker="+", ms=10, mew=1.8, color=fs.INK, zorder=6)
        ax.annotate("minimizer of the\nsecond-order\nTaylor model", xy=taylor_min,
                    xytext=(-1.42, 0.55), ha="left", va="bottom", color=fs.INK2,
                    fontsize=fs.FS_SMALL, linespacing=1.3,
                    arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN,
                                    shrinkA=3, shrinkB=6))
    else:
        ax.text(step[0] + 0.05, step[1] + 0.12, "$d^*$", ha="center", va="bottom", color=fs.INK)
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
