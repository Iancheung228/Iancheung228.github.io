"""Post 2, figure 5: Newton's method is gradient descent in the coordinates that make the bowl round.

Bowl L(w) = 1/2 w^T H w with H = R Lam R^T, R = rotation by 30 deg, Lam = diag(1, 9).
(Curvatures 1 and 9 instead of 1 and 100, as in p2fig2b: with 100 the ellipses read as lines.)
Three coordinate systems, one point:
  (a) w                      level sets tilted; eigenvector axes of H drawn
  (b) u = R^T w              rotate onto the eigenvectors: Hessian Lam, an axis-aligned ellipse
  (c) z = Lam^{1/2} u        rescale each axis by sqrt(lambda_i): Hessian I, a circle
In each panel the arrow is gradient descent's step direction -g, with g the gradient in THAT
panel's coordinates (g_w = H w, g_u = Lam u, g_z = z), drawn at one fixed display length.
Checks: in (c) -g_z points exactly at the centre; mapped back to w, the z-step is
-eta H^{-1} g_w (eta = 1: Newton's step, which lands on w*).
No numbers are printed on the figure.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import figstyle as fs

fs.apply()


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def unit(v):
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


R = rot(30)
LAM = np.diag([1.0, 9.0])
H = R @ LAM @ R.T
S = np.sqrt(LAM)                       # Lam^{1/2}
ETA = 0.25                             # step size for the mapped-step check
ARROW = 0.75                           # display length of every -g arrow

u0 = np.array([1.0, 0.3])
w0 = R @ u0
z0 = S @ u0
g_w, g_u, g_z = H @ w0, LAM @ u0, z0
# consistency of the three gradients (chain rule): g_u = R^T g_w, g_z = Lam^{-1/2} g_u
assert np.allclose(g_u, R.T @ g_w) and np.allclose(g_z, np.linalg.inv(S) @ g_u)
print(f"angle(-g, toward w*): (a) {angle_deg(-g_w, -w0):.2f}  (b) {angle_deg(-g_u, -u0):.2f}  "
      f"(c) {angle_deg(-g_z, -z0):.2e} deg")
# the z-step mapped back to w is -eta H^{-1} g_w; with eta = 1 it is Newton's step and lands on w*
dz = -ETA * g_z
dw = R @ np.linalg.inv(S) @ dz
assert np.allclose(dw, -ETA * np.linalg.solve(H, g_w))
assert np.allclose(w0 + R @ np.linalg.inv(S) @ (-g_z), 0)
print("z-step mapped back to w equals -eta H^-1 g_w; with eta = 1 it lands on w*")

L0 = 0.5 * u0 @ LAM @ u0
levels = L0 * np.array([0.1, 0.3, 0.6, 1.0])
LIM = 1.85
X, Y = np.meshgrid(np.linspace(-LIM, LIM, 500), np.linspace(-LIM, LIM, 500))
P = np.stack([X, Y], -1)
quad = lambda M: 0.5 * np.einsum("...i,ij,...j->...", P, M, P)

fig, axes = plt.subplots(1, 3, figsize=(fs.WIDTH_2 + 0.6, 3.5))
panels = [
    (axes[0], H, w0, g_w, (R[:, 0], R[:, 1]), "Tilted bowl"),
    (axes[1], LAM, u0, g_u, (np.array([1.0, 0]), np.array([0, 1.0])), "Rotated onto the eigenvectors"),
    (axes[2], np.eye(2), z0, g_z, (np.array([1.0, 0]), np.array([0, 1.0])), "Each axis rescaled by $\\sqrt{\\lambda}$"),
]
for i, (ax, M, p, g, (e_flat, e_steep), title) in enumerate(panels):
    Lg = quad(M)
    ax.contour(X, Y, Lg, levels=levels[levels != L0], colors=fs.CONTOUR_LINE, linewidths=0.8, zorder=1)
    ax.contour(X, Y, Lg, levels=[L0], colors="#9c9c9c", linewidths=1.2, zorder=1)
    for e in (e_flat, e_steep):
        ax.plot(*np.stack([-LIM * 1.5 * e, LIM * 1.5 * e]).T, color=fs.INK, lw=0.7,
                ls=(0, (4, 3)), zorder=1)
    tip = p + ARROW * unit(-g)
    ax.annotate("", xy=tip, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=fs.GD, lw=2.2, mutation_scale=15,
                                shrinkA=5, shrinkB=0), zorder=4)
    fs.dot(ax, *p, fs.INK, zorder=5)
    ax.plot(0, 0, marker="+", ms=10, mew=1.6, color=fs.INK, zorder=5)
    ax.text(tip[0] + 0.1, tip[1], "$-g$", ha="left", va="center", color=fs.INK2,
            fontsize=fs.FS_SMALL)
    ax.text(0.08, -0.1, "$w^*$", ha="left", va="top", fontsize=fs.FS_SMALL)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="center", fontsize=fs.FS, color=fs.INK, pad=6)

# eigenvector labels in (a) and (b)
BOX = dict(boxstyle="square,pad=0.1", fc="white", ec="none")
for ax, ef, es, rot_deg in ((axes[0], R[:, 0], R[:, 1], 30), (axes[1], np.array([1.0, 0]), np.array([0, 1.0]), 0)):
    ax.text(*(-1.5 * ef), "smaller\ncurvature", ha="center", va="center",
            color=fs.INK2, fontsize=fs.FS_SMALL - 1, bbox=BOX, linespacing=1.1, zorder=2)
    ax.text(*(1.5 * es), "larger\ncurvature", ha="center", va="center", color=fs.INK2,
            fontsize=fs.FS_SMALL - 1, bbox=BOX, linespacing=1.1, zorder=2)
axes[2].text(0, 1.6, "equal curvatures", ha="center", va="center", color=fs.INK2,
             fontsize=fs.FS_SMALL - 1, bbox=BOX, zorder=2)

fig.subplots_adjust(wspace=0.38)
# arrows between panels
for left, right, label in ((axes[0], axes[1], "rotate"), (axes[1], axes[2], "rescale")):
    b0, b1 = left.get_position(), right.get_position()
    y = b0.y0 + 0.5 * b0.height
    x0, x1 = b0.x1 - 0.005, b1.x0 + 0.005
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=14, color=fs.INK2, lw=1.4))
    fig.text(0.5 * (x0 + x1), y + 0.03, label, ha="center", va="bottom", color=fs.INK,
             fontsize=fs.FS_SMALL)
fs.save(fig, "p2fig5_round_coordinates")
