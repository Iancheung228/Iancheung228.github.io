"""Post 2, figure 0: in what units should w2 be measured?

Bowl L(w) = 1/2 (w1^2 + kappa w2^2), drawn with kappa = 9 (curvatures 1 and 9, as in p2fig2b and
p2fig5: with the running example's 100 the ellipses read as lines). Minimizer w* = (0, 0).
  Left:  coordinates w = (w1, w2). Level sets are ellipses. The Euclidean unit ball (scaled) is a
         circle centred at the current point; the steepest descent direction under the Euclidean
         norm is d* = -g/|g| with g = (w1, kappa w2), and it misses w*.
  Right: coordinates w~ = (w1, sqrt(kappa) w2). L = 1/2 (w1^2 + w~2^2): level sets are circles,
         the same unit-ball circle (the Euclidean norm in w~) has their shape, and
         d* = -g~/|g~| with g~ = w~ points exactly at w*.
Encoding (as in p2fig1): d* = thick solid black arrow ending on the ball; the direction toward w*
= thin dashed green arrow drawn on top of d*, so a coincidence stays visible; the ball is GD blue.
Checks: d* is the brute-force minimizer of g.d over the unit circle in each panel and equals
-g/|g|; the right-panel angle to w* is 0; the left-panel angle is printed for the caption.
No numbers are printed on the figure.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors
from matplotlib.patches import Circle, FancyArrowPatch

import figstyle as fs

fs.apply()
TOWARD = fs.ADAM            # green: the direction toward the minimizer w*

KAPPA = 9.0
S = np.sqrt(KAPPA)          # w~2 = S * w2


def unit(v):
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


w0 = np.array([1.0, 0.3])                    # current point in w
wt0 = np.array([w0[0], S * w0[1]])           # the same point in w~
g_w = np.array([w0[0], KAPPA * w0[1]])       # gradient in w
g_t = wt0.copy()                             # gradient in w~ (L = 1/2 |w~|^2)
# chain rule: dL/dw~2 = (dL/dw2) / S
assert np.allclose(g_t, [g_w[0], g_w[1] / S])

th = np.linspace(0, 2 * np.pi, 2_000_001)
circ = np.c_[np.cos(th), np.sin(th)]
results = {}
for name, g, p in (("left (w)", g_w, w0), ("right (w~)", g_t, wt0)):
    d_brute = circ[np.argmin(circ @ g)]      # argmin over ||d||_2 = 1 of g.d
    d_star = -g / np.linalg.norm(g)
    assert np.linalg.norm(d_brute - d_star) < 1e-5, (name, d_brute, d_star)
    ang = angle_deg(d_star, -p)              # -p: direction from the point toward w* = 0
    results[name] = (d_star, ang)
    print(f"{name:11s}: d* = {np.round(d_star, 5)} = -g/|g| (brute force {np.round(d_brute, 5)}); "
          f"angle(d*, toward w*) = {ang:.4g} deg")
assert results["right (w~)"][1] < 1e-6

LIM = 1.6
R = 0.42                                     # drawn radius of the unit ball; d* ends on it
X, Y = np.meshgrid(np.linspace(-LIM, LIM, 600), np.linspace(-LIM, LIM, 600))
L0 = 0.5 * (w0[0] ** 2 + KAPPA * w0[1] ** 2)
levels = L0 * np.array([0.08, 0.25, 0.5])
BALL_FILL = mpl_colors.to_rgba(fs.GD, 0.08)


def ref_arrow(ax, start, end, color, lw=1.5, z=6):
    """Thin dashed reference arrow with a solid head (as in p2fig1)."""
    start, end = np.asarray(start), np.asarray(end)
    u = unit(end - start)
    neck = end - 0.07 * u
    ax.plot(*np.stack([start + 0.03 * u, neck]).T, color=color, lw=lw, ls=(0, (3, 2.2)),
            dash_capstyle="butt", zorder=z)
    ax.annotate("", xy=end, xytext=neck - 0.002 * u,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11,
                                shrinkA=0, shrinkB=0), zorder=z)


fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 3.9))
panels = [
    (axes[0], 0.5 * (X ** 2 + KAPPA * Y ** 2), w0, results["left (w)"][0], "$w_2$",
     "In $w$: the unit ball doesn't\nmatch the level sets"),
    (axes[1], 0.5 * (X ** 2 + Y ** 2), wt0, results["right (w~)"][0], "$\\tilde w_2$",
     "Rescaled: the unit ball\nmatches the level sets"),
]
for ax, Lg, p, d, ylab, title in panels:
    # coordinate axes through w*, labelled at their positive ends
    ax.axhline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.axvline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.text(LIM, 0.06, "$w_1$", ha="right", va="bottom", color=fs.INK2, fontsize=fs.FS_SMALL)
    ax.text(0.07, LIM, ylab, ha="left", va="top", color=fs.INK2, fontsize=fs.FS_SMALL)
    # level sets; the one through the current point darker (as in p2fig5)
    ax.contour(X, Y, Lg, levels=levels, colors=fs.CONTOUR_LINE, linewidths=0.8, zorder=1)
    ax.contour(X, Y, Lg, levels=[L0], colors="#9c9c9c", linewidths=1.2, zorder=1)
    # Euclidean unit ball of this panel's coordinates (scaled), centred at the current point
    ax.add_patch(Circle(p, R, facecolor=BALL_FILL, edgecolor=fs.GD, lw=1.2, zorder=2))
    # d*: thick black, underneath the reference arrow
    tip = p + R * d
    ax.annotate("", xy=tip, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=3.0, mutation_scale=17,
                                shrinkA=5, shrinkB=0), zorder=4)
    # direction toward w*: dashed green on top, stopping just short of the minimizer marker
    ref_arrow(ax, p, p + (np.linalg.norm(p) - 0.12) * unit(-p), TOWARD, z=6)
    fs.dot(ax, *p, fs.INK, zorder=7)
    ax.plot(0, 0, marker="+", ms=11, mew=1.8, color=fs.INK, zorder=5)
    ax.text(-0.07, -0.09, "$w^*$", ha="right", va="top")
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="center", fontsize=fs.FS, color=fs.INK, pad=6, linespacing=1.3)

# d* labels, placed beside each arrow
d_l, d_r = results["left (w)"][0], results["right (w~)"][0]
tl = w0 + R * d_l
axes[0].text(tl[0] + 0.13, tl[1] + 0.02, "$d^*$", ha="left", va="center", color=fs.INK)
tr = wt0 + R * d_r
axes[1].text(tr[0] - 0.1, tr[1] + 0.12, "$d^*$", ha="right", va="center", color=fs.INK)

fig.subplots_adjust(wspace=0.42, bottom=0.14)
b0, b1 = axes[0].get_position(), axes[1].get_position()
y = b0.y0 + 0.5 * b0.height
x0, x1 = b0.x1 - 0.01, b1.x0 + 0.01
fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=14, color=fs.INK2, lw=1.4))
fig.text(0.5 * (x0 + x1), y + 0.03, "rescale $w_2$", ha="center", va="bottom", color=fs.INK,
         fontsize=fs.FS_SMALL)
fig.text(0.5 * (x0 + x1), y - 0.03, "$\\tilde w_2 = \\sqrt{\\kappa}\\, w_2$", ha="center",
         va="top", color=fs.INK2, fontsize=fs.FS_SMALL)

fig.text(0.5, 0.075,
         "thick black: $d^*$, the steepest descent direction under the Euclidean norm     "
         "dashed green: the direction toward $w^*$\n"
         "blue circle: the Euclidean unit ball (scaled), centred at the current point",
         ha="center", va="top", color=fs.INK2, fontsize=fs.FS_SMALL, linespacing=1.6)
fs.save(fig, "p2fig0_units_round")
