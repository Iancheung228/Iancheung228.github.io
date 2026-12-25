"""Post 3, figure 0: gradient descent as steepest descent under the ordinary length.

Left (vector): g = (3, 4), so ||g|| = 5. Budget ||dw||_2 <= eta (eta = 1 in the plot).
  The forecast g.dw is constant along lines perpendicular to g; its lowest value on the
  circle is -||g|| eta = -5 eta, reached at dw = -eta g/||g|| = -eta (0.6, 0.8).
Right (matrix): G = [[4, 2], [-2, 1]], ||G||_F = sqrt(16+4+4+1) = 5.
  Flattened, G is the vector (4, 2, -2, 1), and the Frobenius norm is its ordinary length,
  so the step is the same recipe: dW = -eta G/||G||_F = -eta [[0.8, 0.4], [-0.4, 0.2]].
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

import figstyle as fs

fs.apply()

# ---- numbers (printed so the post can quote them) ---------------------------
g = np.array([3.0, 4.0])
gn = np.linalg.norm(g)
step = -g / gn
print("vector: ||g|| =", gn, " step (x eta) =", step, " forecast at step =", g @ step)
# brute-force check: lowest forecast on the unit circle
th = np.linspace(0, 2 * np.pi, 200001)
pts = np.stack([np.cos(th), np.sin(th)], 1)
best = pts[np.argmin(pts @ g)]
print("  brute-force best point on circle:", best.round(5))

G = np.array([[4.0, 2.0], [-2.0, 1.0]])
GF = np.linalg.norm(G, "fro")
S = -G / GF
print("matrix: ||G||_F =", GF, " flattened:", G.ravel(), " step (x eta) =\n", S)
# brute force on the 4-sphere
rng = np.random.default_rng(0)
Z = rng.normal(size=(400000, 4)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
zb = Z[np.argmin(Z @ G.ravel())]
print("  brute-force best (4-sphere sample):", zb.round(3), " forecast:", (zb @ G.ravel()).round(4))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(fs.WIDTH_2 + 0.6, 3.8),
                               gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.12))

# ---- left: the vector picture ------------------------------------------------
u = g / gn
perp = np.array([-u[1], u[0]])
L = 1.55
for c in (-1.0, -0.5, 0.0, 0.5, 1.0):        # forecast = c * ||g|| * eta
    p0 = c * u
    a, b = p0 - L * perp, p0 + L * perp
    axL.plot([a[0], b[0]], [a[1], b[1]], color=fs.CONTOUR_LINE, lw=fs.LW_THIN,
             ls=(0, (4, 3)) if c != -1.0 else "-", zorder=1)
axL.add_patch(Circle((0, 0), 1, facecolor=fs.GD_WASH, edgecolor=fs.GD, lw=1.6, zorder=2))
# gradient direction (neutral) and the step (GD)
axL.add_patch(FancyArrowPatch((0, 0), tuple(0.95 * u), arrowstyle="-|>", mutation_scale=13,
                              color=fs.NEUTRAL_ARROW, lw=1.6, zorder=3))
axL.add_patch(FancyArrowPatch((0, 0), tuple(step), arrowstyle="-|>", mutation_scale=14,
                              color=fs.GD, lw=2.4, zorder=4))
axL.plot(*step, "o", color=fs.GD, ms=6, zorder=5)
axL.plot(0, 0, "o", color=fs.INK, ms=3.5, zorder=5)

axL.text(0.62, 0.98, "gradient  $g = (3, 4)$", color=fs.INK2, ha="left", va="center")
axL.text(-0.66, -1.08, "step  $-\\eta\\,(0.6,\\ 0.8)$", color=fs.INK, ha="right", va="top")
axL.text(-1.2, 1.22, "budget: length ≤ $\\eta$", color=fs.GD_DARK, ha="center",
         va="center", bbox=dict(boxstyle="square,pad=0.2", fc=fs.SURFACE, ec="none"), zorder=6)
# label the forecast lines at their lower-right ends, horizontally
for c, lab in ((-1.0, "forecast $-5\\eta$ (lowest)"), (0.0, "forecast 0"), (1.0, "forecast $+5\\eta$")):
    p = c * u - 1.55 * perp
    axL.text(p[0] + 0.04, p[1], lab, color=fs.INK2, fontsize=fs.FS_SMALL, ha="left", va="center",
             bbox=dict(boxstyle="square,pad=0.15", fc=fs.SURFACE, ec="none"))
axL.text(-1.9, 2.0, "along each line, the forecast $g^\\top \\Delta w$ is constant",
         color=fs.INK2, fontsize=fs.FS_SMALL, ha="left", va="top")
axL.set_xlim(-1.95, 2.9)
axL.set_ylim(-1.75, 2.05)
axL.set_aspect("equal")
axL.axis("off")


# ---- right: the matrix picture -----------------------------------------------
axR.set_xlim(0, 10)
axR.set_ylim(0.2, 7.5)
axR.set_aspect("equal")
axR.axis("off")



def grid(ax, x0, y0, M, cell, vmax, fmt, label, sublabel=None):
    for i in range(2):
        for j in range(2):
            v = M[i, j]
            t = abs(v) / vmax
            fc = fs.wash(fs.GD, 0.12 + 0.75 * t)
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (1 - i) * cell), cell, cell,
                                   facecolor=fc, edgecolor=fs.SURFACE, lw=2))
            ax.text(x0 + (j + 0.5) * cell, y0 + (1.5 - i) * cell, fmt(v),
                    ha="center", va="center", fontsize=fs.FS,
                    color=fs.SURFACE if t > 0.6 else fs.INK)
    ax.text(x0 + cell, y0 + 2 * cell + 0.25, label, ha="center", va="bottom", color=fs.INK)
    if sublabel:
        ax.text(x0 + cell, y0 - 0.25, sublabel, ha="center", va="top", color=fs.INK2,
                fontsize=fs.FS_SMALL)


cell = 1.3
fmtG = lambda v: f"{v:g}".replace("-", "−")
fmtS = lambda v: (f"−{abs(v):.1f}η" if v < 0 else f"+{v:.1f}η")
grid(axR, 0.4, 3.9, G, cell, 4.0, fmtG, "gradient $G$")
grid(axR, 6.6, 3.9, S, cell, 0.8, fmtS, "step $\\Delta W$",
     "same pattern, shrunk")
axR.add_patch(FancyArrowPatch((3.35, 5.2), (6.25, 5.2), arrowstyle="-|>", mutation_scale=14,
                              color=fs.GD, lw=2.0))
axR.text(4.8, 5.45, "× ($-\\eta\\,/\\,\\|G\\|_F$)", ha="center", va="bottom", color=fs.INK)
axR.text(4.8, 4.95, "$= -\\eta/5$", ha="center", va="top", color=fs.INK2,
         fontsize=fs.FS_SMALL)

# flattening strip
axR.text(0.4, 2.6, "flattened, $G$ is just a list of numbers:", color=fs.INK2,
         fontsize=fs.FS_SMALL, ha="left", va="center")
vals = G.ravel()
w = 1.05
for k, v in enumerate(vals):
    t = abs(v) / 4.0
    axR.add_patch(Rectangle((0.4 + k * w, 1.2), w, 0.9, facecolor=fs.wash(fs.GD, 0.12 + 0.75 * t),
                            edgecolor=fs.SURFACE, lw=2))
    axR.text(0.4 + (k + 0.5) * w, 1.65, f"{v:g}".replace("-", "−"), ha="center", va="center",
             color=fs.SURFACE if t > 0.6 else fs.INK)
axR.text(4.95, 1.65, "$\\|G\\|_F$ = √(4² + 2² + 2² + 1²) = 5", ha="left", va="center",
         color=fs.INK)
axR.text(0.4, 0.55, "the Frobenius norm is that list's ordinary length", color=fs.INK2,
         fontsize=fs.FS_SMALL, ha="left", va="center")

fig.canvas.draw()
for ax, t in ((axL, "A vector: the best point on a circle"),
              (axR, "A matrix: flatten it, and it's the same recipe")):
    fig.text(ax.get_position().x0 + (0.02 if ax is axL else 0.0), 0.93, t,
             fontsize=fs.FS, color=fs.INK, ha="left", va="bottom")
fs.save(fig, "p3fig0_gd_budget")
