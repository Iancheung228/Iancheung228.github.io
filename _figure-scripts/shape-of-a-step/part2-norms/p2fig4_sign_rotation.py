"""Post 2, figure 4: why rotating the coordinates hurts sign descent.

L(w) = 1/2 w^T H w with H = R diag(1, 100) R^T, R a rotation by 0 deg (left) or 30 deg (right).
Same weights in both panels: w = R30 (0.9, 0.05) = (0.754, 0.493).
Left  (H diagonal): g = (0.75, 49.3), sign(g) = sign(w) = (+, +), step -sign(g) = (-1, -1):
                 both weights move toward 0.
Right (tilted 30 deg): g = (-1.72, 4.78), sign(g) = (-, +), step = (+1, -1): w1 moves AWAY from 0.
                 The steep eigenvector decides the sign of both entries.
Each panel: level sets (grey, the one through w darker), the Hessian's eigenvectors through w*
(black, labelled flat / steep), the max-norm unit ball around w (dashed square), sign descent's
step to a corner (magenta), and the direction toward w* (green).
Right panel only: gradient descent's step direction -g (blue), drawn at the same length as the
sign step, so the reader can compare the two angles to the direction toward w*.
Angles from the direction toward w* (asserted below): left sign 12 deg; right sign 102 deg,
gradient descent 77 deg.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import figstyle as fs

fs.apply()
DESIRED = fs.ADAM
D = np.diag([1.0, 100.0])


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


w = rot(30) @ np.array([0.9, 0.05])
XL, YL = (-0.62, 1.32), (-0.42, 0.92)
BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none")
S = 0.26  # half-width of the drawn square (scaled max-norm unit ball)

fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 4.1))
X, Y = np.meshgrid(np.linspace(*XL, 600), np.linspace(*YL, 600))
P = np.stack([X, Y], -1)

panels = (
    (axes[0], 0, "$H$ diagonal: its eigenvectors are the axes",
     "step $-$sign$(g)$ = $(-1,-1)$: both weights move toward 0"),
    (axes[1], 30, "Bowl tilted by 30°: $H$ not diagonal",
     "step $-$sign$(g)$ = $(+1,-1)$: $w_1$ moves away from 0"),
)
for ax, deg, title, sub in panels:
    R = rot(deg)
    H = R @ D @ R.T
    g = H @ w
    step = -np.sign(g)
    Lw = 0.5 * w @ H @ w
    print(f"{deg:2d} deg: g = {g.round(2)}, step = {step}, "
          f"angle(step, toward w*) = {angle(step, -w):.1f} deg, "
          f"angle(-g, toward w*) = {angle(-g, -w):.1f} deg")
    a_sign, a_gd = round(angle(step, -w)), round(angle(-g, -w))
    assert (deg, a_sign) in ((0, 12), (30, 102)), a_sign
    if deg == 30:
        assert a_gd == 77 and np.allclose(g.round(2), [-1.72, 4.78]), (a_gd, g)
    Lg = 0.5 * np.einsum("...i,ij,...j->...", P, H, P)
    # level sets: a few faint ones, the one through w darker
    ax.contour(X, Y, Lg, levels=Lw * np.array([0.04, 0.16, 0.36, 0.64]),
               colors=fs.CONTOUR_LINE, linewidths=0.8, zorder=1)
    ax.contour(X, Y, Lg, levels=[Lw], colors="#9c9c9c", linewidths=1.2, zorder=1)
    # eigenvectors of H through w*: flat (curvature 1) and steep (curvature 100)
    e_flat, e_steep = R[:, 0], R[:, 1]
    for e in (e_flat, e_steep):
        ax.plot(*np.stack([-2 * e, 2 * e]).T, color=fs.INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
    pf = -0.36 * e_flat + np.array([0.0, 0.03])
    ax.text(*pf, "curvature 1", color=fs.INK, bbox=BOX, fontsize=fs.FS_SMALL, ha="center", va="bottom",
            rotation=deg, rotation_mode="anchor", zorder=2)
    ps = (0.8 if deg == 0 else 0.82) * e_steep + np.array([0.03, 0.0])
    ax.text(*ps, "curvature 100", color=fs.INK, bbox=BOX, fontsize=fs.FS_SMALL, ha="left", va="center", zorder=2)
    # current value of w1 (dotted): is the step's w1 left or right of it?
    ax.axvline(w[0], color=fs.INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    # max-norm unit ball around w
    ax.add_patch(Rectangle(w - S, 2 * S, 2 * S, facecolor="none", edgecolor=fs.SIGN,
                           lw=1.0, ls=(0, (3, 2)), alpha=0.7, zorder=2))
    # toward w*
    ax.annotate("", xy=w + unit(-w) * 0.5, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=DESIRED, lw=4.0, alpha=0.45,
                                mutation_scale=18, shrinkA=6, shrinkB=0), zorder=3)
    # gradient descent's step direction (right panel only), same length as the sign step
    if deg == 30:
        end_gd = w + unit(-g) * S * np.sqrt(2)
        ax.annotate("", xy=end_gd, xytext=w,
                    arrowprops=dict(arrowstyle="-|>", color=fs.GD, lw=2.4, mutation_scale=15,
                                    shrinkA=6, shrinkB=0), zorder=5)
        ax.text(end_gd[0] - 0.05, end_gd[1] + 0.02, f"gradient\ndescent ({a_gd}°)", color=fs.INK,
                fontsize=fs.FS_SMALL, ha="right", va="top", multialignment="right", bbox=BOX, linespacing=1.2, zorder=6)
    # sign descent's step
    end = w + S * step
    ax.annotate("", xy=end, xytext=w,
                arrowprops=dict(arrowstyle="-|>", color=fs.SIGN, lw=2.4, mutation_scale=15,
                                shrinkA=6, shrinkB=0), zorder=5)
    fs.dot(ax, *w, fs.INK, zorder=7)
    ax.text(w[0] + 0.03, w[1] + 0.035, "$w$", color=fs.INK, ha="left", va="bottom", zorder=7)
    ax.plot(0, 0, marker="+", ms=11, mew=1.8, color=fs.INK, zorder=5)
    ax.text(0.05, -0.06, "$w^*$", ha="left", va="top", bbox=BOX, zorder=6)
    # direct labels
    if deg == 0:
        ax.text(end[0] + 0.04, end[1] - 0.04, f"sign descent ({a_sign}°)", color=fs.INK, fontsize=fs.FS_SMALL,
                ha="left", va="top", zorder=6)
    else:
        ax.text(end[0] - 0.07, end[1] - 0.04, f"sign descent\n({a_sign}°)", color=fs.INK, fontsize=fs.FS_SMALL,
                ha="left", va="top", linespacing=1.2, zorder=6)
    head = w + unit(-w) * 0.5
    ax.text(head[0] - 0.05, head[1], "toward $w^*$", color=fs.INK2, bbox=BOX, fontsize=fs.FS_SMALL,
            ha="right", va="center", zorder=6)
    ax.axhline(0, color=fs.AXIS, lw=0.6, zorder=0)
    ax.axvline(0, color=fs.AXIS, lw=0.6, zorder=0)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5])
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=22)
    ax.text(0, 1.03, sub, transform=ax.transAxes, ha="left", va="bottom", color=fs.INK2,
            fontsize=fs.FS_SMALL)

fig.subplots_adjust(wspace=0.22, bottom=0.12)
fs.save(fig, "p2fig4_sign_rotation")
