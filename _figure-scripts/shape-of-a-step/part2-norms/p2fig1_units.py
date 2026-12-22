"""Post 2, figure 1: choosing units is choosing a norm.

Both panels are drawn in the original coordinates w = (w1, w2), with equal aspect.
L(w) = 1/2 (w1^2 + 100 w2^2), current weights w = (0.8, 0.06), minimizer w* = (0, 0).
The gradient g = (dL/dw1, dL/dw2) = (0.8, 6) is the same in both panels.

Left:  Euclidean norm ||D||_2.            Steepest descent direction ∝ -g = -(0.8, 6).
Right: ||D||_D = sqrt(D1^2 + (10 D2)^2).   Steepest descent direction ∝ -(g1, g2/100) = -(0.8, 0.06),
       which is gradient descent run in the coordinates u = (w1, 10 w2), translated back to w.
Each panel also draws the norm's unit ball (scaled, centred at w) and the desired direction -w
(straight toward w*).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import figstyle as fs

fs.apply()
DESIRED = fs.ADAM   # green: the direction we want, toward the minimizer

w = np.array([0.8, 0.06])
g = np.array([w[0], 100 * w[1]])               # gradient, independent of the norm
d_euc = -g                                     # steepest descent under ||.||_2
d_D = -np.array([g[0], g[1] / 100])            # steepest descent under ||.||_D
desired = -w


def unit(v):
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


# brute-force check of both steepest-descent directions
th = np.linspace(0, 2 * np.pi, 400001)
circ = np.c_[np.cos(th), np.sin(th)]
ballD = np.c_[np.cos(th), np.sin(th) / 10]     # ||d||_D = 1
print("g =", g)
print("Euclidean: argmin g.d on unit circle ->", unit(circ[np.argmin(circ @ g)]).round(4),
      " vs -g/|g| =", unit(d_euc).round(4))
print("D-norm:    argmin g.d on D-unit ball ->", unit(ballD[np.argmin(ballD @ g)]).round(4),
      " vs -(g1, g2/100) =", unit(d_D).round(4))
print(f"angle to desired: Euclidean {angle_deg(d_euc, desired):.1f} deg, "
      f"D-norm {angle_deg(d_D, desired):.1f} deg")

XL, YL = (-0.2, 1.17), (-0.45, 0.45)
R = 0.33               # drawn radius of each unit ball; chosen arrows end on the ball
ARROW = R

fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 3.9))
X, Y = np.meshgrid(np.linspace(*XL, 500), np.linspace(*YL, 500))
Lg = 0.5 * (X**2 + 100 * Y**2)
radii = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3])
levels = 0.5 * radii**2
FILLS = fs.pale_fills(len(levels) + 1, hi="#ebebeb")

panels = [
    (axes[0], d_euc, Ellipse(w, 2 * R, 2 * R),
     "Euclidean norm $\\|\\Delta\\|_2$",
     "picks $-g$: 78° off the desired direction"),
    (axes[1], d_D, Ellipse(w, 2 * R, 2 * R / 10),
     "$\\|\\Delta\\|_D = \\sqrt{\\Delta_1^2 + (10\\,\\Delta_2)^2}$",
     "picks $-(g_1,\\ g_2/100)$: exactly the desired direction"),
]
for ax, d, ball, title, sub in panels:
    ax.contourf(X, Y, Lg, levels=np.concatenate([[0], levels, [Lg.max() + 1]]),
                colors=FILLS, zorder=0)
    ax.contour(X, Y, Lg, levels=levels, colors=fs.CONTOUR_LINE, linewidths=0.6, zorder=1)
    ball.set(facecolor="none", edgecolor=fs.GD, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.add_patch(ball)
    # desired direction (green, wide)
    ax.annotate("", xy=w + unit(desired) * 0.72, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=DESIRED, lw=4.5, alpha=0.5,
                                mutation_scale=18, shrinkA=5, shrinkB=0), zorder=3)
    # gradient direction -g (grey), same in both panels
    ax.annotate("", xy=w + unit(-g) * ARROW, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=fs.NEUTRAL_ARROW, lw=1.4,
                                mutation_scale=12, shrinkA=5, shrinkB=0), zorder=4)
    # chosen direction (blue)
    tip = d / np.sqrt(d[0]**2 + (ball.height / ball.width * 0 + (1 if ball.height == ball.width else 10))**2 * d[1]**2) * R
    ax.annotate("", xy=w + tip, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=fs.GD, lw=2.2, mutation_scale=14,
                                shrinkA=5, shrinkB=0), zorder=5)
    fs.dot(ax, *w, fs.INK, zorder=6)
    ax.plot(0, 0, marker="+", ms=11, mew=1.8, color=fs.INK, zorder=5)
    ax.text(-0.03, -0.04, "$w^*$", ha="right", va="top")
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([-0.4, 0, 0.4])
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=22)
    ax.text(0, 1.03, sub, transform=ax.transAxes, ha="left", va="bottom", color=fs.INK2,
            fontsize=fs.FS_SMALL)

a = axes[0]
a.text(w[0] - 0.08, -0.36, "$-g$ = chosen direction", ha="right", va="center",
       color=fs.GD_DARK, fontsize=fs.FS_SMALL)
b = axes[1]
b.text(w[0] - 0.08, -0.36, "$-g$ (gradient)", ha="right", va="center", color=fs.INK2,
       fontsize=fs.FS_SMALL)

fig.text(0.5, 0.02,
         "grey: $-g$, the negative gradient (the same in both panels)     blue: the direction the algorithm picks\n"
         "green: the desired direction, toward $w^*$     dashed: the norm's unit ball (scaled)",
         ha="center", va="top", color=fs.INK2, fontsize=fs.FS_SMALL, linespacing=1.6)
fig.subplots_adjust(wspace=0.25)
fs.save(fig, "p2fig1_units")
