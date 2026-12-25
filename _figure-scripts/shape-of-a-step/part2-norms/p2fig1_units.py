"""Post 2, figure 1: choosing units is choosing a norm.

Both panels are drawn in the original coordinates w = (w1, w2), with equal aspect.
L(w) = 1/2 (w1^2 + 100 w2^2), current weights w = (0.8, 0.06), minimizer w* = (0, 0).
The gradient g = (dL/dw1, dL/dw2) = (0.8, 6) is the same in both panels.

Left:  Euclidean norm ||D||_2.            Steepest descent direction d* ∝ -g = -(0.8, 6).
Right: ||D||_D = sqrt(D1^2 + (10 D2)^2).   Steepest descent direction d* ∝ -(g1, g2/100) = -(0.8, 0.06),
       which is gradient descent run in the coordinates u = (w1, 10 w2), translated back to w.
Encoding (both panels): d* = thick solid black (ink) arrow, as in p2fig2, ending on the norm's unit ball (scaled,
shaded, centred at w). Reference directions are thin dashed arrows drawn ON TOP of d*, so a
coincidence stays visible: -g (grey) and the direction toward w* (green).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors
from matplotlib.patches import Ellipse

import figstyle as fs

fs.apply()
TOWARD = fs.ADAM    # green: the direction toward the minimizer w*

w = np.array([0.8, 0.06])
g = np.array([w[0], 100 * w[1]])               # gradient, independent of the norm
d_euc = -g                                     # steepest descent under ||.||_2
d_D = -np.array([g[0], g[1] / 100])            # steepest descent under ||.||_D
toward = -w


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
print(f"angle to direction toward w*: Euclidean {angle_deg(d_euc, toward):.2f} deg, "
      f"D-norm {angle_deg(d_D, toward):.2e} deg")
nD = lambda v: np.sqrt(v[0]**2 + 100 * v[1]**2)
print(f"forecast drop per unit D-size: along -g {g @ g / nD(g):.4f}, "
      f"along d* {-(g @ d_D) / nD(d_D):.4f} (dual norm sqrt(g1^2+g2^2/100) = "
      f"{np.sqrt(g[0]**2 + g[1]**2 / 100):.4f})")


XL, YL = (-0.2, 1.17), (-0.45, 0.45)
R = 0.33               # drawn radius of each unit ball; d* ends on the ball
L_NEG_G = 0.42         # drawn length of the -g reference arrow (past the ball, so its tip shows)
L_TOWARD = 0.72        # drawn length of the toward-w* reference arrow


def ref_arrow(ax, start, end, color, lw=1.5, z=6):
    """Thin dashed reference arrow with a solid head."""
    start, end = np.asarray(start), np.asarray(end)
    u = unit(end - start)
    neck = end - 0.035 * u
    ax.plot(*np.stack([start + 0.012 * u, neck]).T, color=color, lw=lw, ls=(0, (3, 2.2)),
            dash_capstyle="butt", zorder=z)
    ax.annotate("", xy=end, xytext=neck - 0.001 * u,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11,
                                shrinkA=0, shrinkB=0), zorder=z)


def d_norm(v, aspect):
    return np.sqrt(v[0]**2 + (aspect * v[1])**2)


fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 3.9))
X, Y = np.meshgrid(np.linspace(*XL, 500), np.linspace(*YL, 500))
Lg = 0.5 * (X**2 + 100 * Y**2)
radii = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3])
levels = 0.5 * radii**2
FILLS = fs.pale_fills(len(levels) + 1, hi="#ebebeb")
BALL_FILL = mpl_colors.to_rgba(fs.GD, 0.08)

panels = [
    (axes[0], d_euc, 1.0, "Euclidean norm $\\|\\Delta\\|_2$",
     "picks $-g$: 78° off the direction toward $w^*$"),
    (axes[1], d_D, 10.0, "$\\|\\Delta\\|_D = \\sqrt{\\Delta_1^2 + (10\\,\\Delta_2)^2}$",
     "picks $-(g_1,\\ g_2/100)$: exactly the direction toward $w^*$"),
]
for ax, d, aspect, title, sub in panels:
    ax.contourf(X, Y, Lg, levels=np.concatenate([[0], levels, [Lg.max() + 1]]),
                colors=FILLS, zorder=0)
    ax.contour(X, Y, Lg, levels=levels, colors=fs.CONTOUR_LINE, linewidths=0.6, zorder=1)
    ax.add_patch(Ellipse(w, 2 * R, 2 * R / aspect, facecolor=BALL_FILL, edgecolor=fs.GD,
                         lw=1.0, zorder=2))
    # d*: thick black (one colour for d* across Part 2), underneath the reference arrows
    tip = w + d / d_norm(d, aspect) * R
    ax.annotate("", xy=tip, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=3.4, mutation_scale=17,
                                shrinkA=5, shrinkB=0), zorder=4)
    # reference directions on top: toward w* (green), -g (grey)
    ref_arrow(ax, w, w + unit(toward) * L_TOWARD, TOWARD, z=6)
    ng_tip = w + unit(-g) * L_NEG_G
    ref_arrow(ax, w, ng_tip, fs.NEUTRAL_ARROW, z=6)
    ax.text(ng_tip[0] + 0.04, ng_tip[1] + 0.005, "$-g$", ha="left", va="center",
            color=fs.INK2, fontsize=fs.FS_SMALL)
    fs.dot(ax, *w, fs.INK, zorder=7)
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

fig.text(0.5, 0.02,
         "thick black: $d^*$, the steepest descent direction under the panel's norm     "
         "shaded: the norm's unit ball (scaled)\n"
         "dashed grey: $-g$ (the same in both panels)     dashed green: the direction toward $w^*$",
         ha="center", va="top", color=fs.INK2, fontsize=fs.FS_SMALL, linespacing=1.6)
fig.subplots_adjust(wspace=0.25)
fs.save(fig, "p2fig1_units")
