"""Post 3, figure 2: what an update does to the unit circle of inputs (x -> M x).

G = U diag(10, 1) V^T with U = rotation(30 deg), V = rotation(-20 deg).
  panel 1: G, drawn at 1/10 scale (G/10: semi-axes 1, 0.1); labels give G's true stretches
  panel 2: GD step, Frobenius budget, eta = 1: -G/||G||_F -> semi-axes 0.995, 0.0995
  panel 3: Muon step, spectral budget: -U V^T -> circle of radius 1
All panels share limits +-1.35 and equal aspect.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


U, V = rot(30), rot(-20)
sig = np.array([10.0, 1.0])
G = U @ np.diag(sig) @ V.T
dW_gd = -G / np.linalg.norm(G, "fro")
dW_muon = -U @ V.T

for k, M in {"G": G, "G/10 (drawn)": G / 10, "GD step": dW_gd, "Muon step": dW_muon}.items():
    print(f"{k:13s} semi-axes = {np.round(np.linalg.svd(M, compute_uv=False), 4)}")

t = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(t), np.sin(t)])
LIM = 1.35
LEAD = dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=2)

fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.6))
panels = [
    (axes[0], G / 10, fs.INK, "the gradient G", "2-D version: stretches 10 and 1"),
    (axes[1], dW_gd, fs.GD, "gradient descent step", "Frobenius budget"),
    (axes[2], dW_muon, fs.MUON, "Muon step", "spectral budget"),
]
for ax, M, color, title, sub in panels:
    if ax is not axes[0]:          # the budget circle (not drawn in the 1/10-scale panel)
        ax.plot(*circle, color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
    img = M @ circle
    ax.fill(*img, color=fs.wash(color, 0.10), lw=0, zorder=2)
    ax.plot(*img, color=color, lw=fs.LW, zorder=3)
    for i in range(2):                       # semi-axes: images of v1, v2
        e = M @ V[:, i]
        ax.plot([0, e[0]], [0, e[1]], color=fs.INK, lw=fs.LW_THIN, zorder=4)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=24)
    ax.text(0, 1.02, sub, transform=ax.transAxes, ha="left", va="bottom", color=fs.INK2)

# ---- panel 1 ----------------------------------------------------------------
a = axes[0]
e1, e2 = (G / 10) @ V[:, 0], (G / 10) @ V[:, 1]
a.annotate("stretch 10", xy=e1, xytext=(0.95, 0.95), ha="center", va="bottom", arrowprops=LEAD)
a.annotate("stretch 1", xy=e2, xytext=(-0.85, 0.55), ha="center", va="bottom", arrowprops=LEAD)
a.text(-1.3, -1.3, "drawn at 1/10 scale", ha="left", va="bottom", color=fs.INK2,
       fontsize=fs.FS_SMALL,
       bbox=dict(boxstyle="round,pad=0.35", fc=fs.SURFACE, ec=fs.AXIS, lw=fs.LW_THIN))

# ---- panels 2-3: the faint circle is the budget --------------------------------
for ax in axes[1:]:
    p = np.array([np.cos(np.deg2rad(140)), np.sin(np.deg2rad(140))])
    ax.annotate("budget η (radius 1)", xy=p, xytext=(-1.3, 1.3), ha="left", va="top",
                color=fs.INK2, arrowprops=LEAD)

b = axes[1]
f1, f2 = dW_gd @ V[:, 0], dW_gd @ V[:, 1]
b.annotate("longest stretch\n= spectral norm = 0.995", xy=f1 * 0.97, xytext=(0.0, -0.03),
           textcoords="axes fraction", ha="left", va="top", linespacing=1.3,
           arrowprops=LEAD)
b.annotate("0.0995", xy=f2, xytext=(0.25, -0.42), ha="left", va="center", arrowprops=LEAD)

c = axes[2]
c.text(0.0, -0.03, "both stretches = 1, along the\nsame axes as the gradient",
       transform=c.transAxes, ha="left", va="top", linespacing=1.3)
for i in range(2):
    e = dW_muon @ V[:, i]
    c.text(e[0] * 0.55 + (0.08 if i == 1 else -0.02), e[1] * 0.55 + (0.0 if i == 1 else 0.1),
           "1", ha="center", va="center")

fig.subplots_adjust(wspace=0.12)
fs.save(fig, "p3fig2_maps")
