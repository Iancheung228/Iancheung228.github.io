"""Figure 3: per-step multipliers in the complex plane, GD vs momentum.

GD (eta = 2/101):             r = 1 - eta*lam, real, in [-0.980, 0.980]
Momentum (beta = 81/121, eta = 4/121):
    r^2 - (1 + beta - eta*lam) r + beta = 0, |r| = sqrt(beta) = 9/11 for all lam in [1, 100]
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

lams = np.geomspace(1, 100, 25)            # includes 1, 10, 100
eta_gd = 2 / 101
beta, eta_m = 81 / 121, 4 / 121


def mom_roots(lam):
    b = 1 + beta - eta_m * lam
    disc = complex(b * b - 4 * beta)
    s = np.sqrt(disc)
    return np.array([(b + s) / 2, (b - s) / 2])


# ---- numerical checks over a dense grid of lambda in [1, 100] -----------
dense = np.linspace(1, 100, 100001)
gd_max = np.max(np.abs(1 - eta_gd * dense))
mom_max = max(np.max(np.abs(mom_roots(l))) for l in dense[::10])
print(f"GD:       max |1 - eta*lam| over lam in [1,100] = {gd_max:.4f}")
print(f"Momentum: max |root|        over lam in [1,100] = {mom_max:.4f}  "
      f"(sqrt(beta) = {np.sqrt(beta):.4f})")

gd_r = 1 - eta_gd * lams
mom_r = np.concatenate([mom_roots(l) for l in lams[::-1]])

fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 4.6))
lim = 1.22
t = np.linspace(0, 2 * np.pi, 400)
rho = np.sqrt(beta)

for ax in axes:
    ax.axhline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.axvline(0, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    ax.plot(np.cos(t), np.sin(t), color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_xlabel("real part")
    # unit circle label
    a = np.deg2rad(135)
    ax.text(1.02 * np.cos(a), 1.02 * np.sin(a), "unit circle\n(inside = shrinks)",
            ha="right", va="bottom", color=fs.INK2, linespacing=1.3)

axes[0].set_ylabel("imaginary part")

# ---- left: gradient descent ----------------------------------------------
ax = axes[0]
ax.set_title("Gradient descent,  η = 2/101", loc="left", fontsize=fs.FS, color=fs.INK,
             pad=26)
ax.text(0, 1.03, "slowest directions sit at |r| = 0.980", transform=ax.transAxes,
        ha="left", va="bottom", color=fs.INK2)
ax.plot([gd_r.min(), gd_r.max()], [0, 0], color=fs.GD, lw=fs.LW_THIN, alpha=0.5, zorder=2)
# draw large lambda first so the crowded small-lambda end (and lambda = 1) sits on top
fs.dot(ax, gd_r[::-1], np.zeros_like(gd_r), fs.GD, size=3.6, zorder=4)
ax.annotate("λ = 1\n+0.980", xy=(gd_r[0], 0), xytext=(0.80, -0.36), ha="right",
            va="top", linespacing=1.3,
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))
ax.annotate("λ = 100\n−0.980", xy=(gd_r[-1], 0), xytext=(-0.80, -0.36), ha="left",
            va="top", linespacing=1.3,
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))
ax.annotate("λ = 10", xy=(1 - eta_gd * 10, 0), xytext=(1 - eta_gd * 10, 0.30),
            ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))

# ---- right: momentum ------------------------------------------------------
ax = axes[1]
ax.set_title("Momentum,  β = 81/121,  η = 4/121", loc="left", fontsize=fs.FS,
             color=fs.INK, pad=26)
ax.text(0, 1.03, "every direction sits at |r| = 0.818", transform=ax.transAxes,
        ha="left", va="bottom", color=fs.INK2)
ax.plot(rho * np.cos(t), rho * np.sin(t), color=fs.MOM, lw=1.3, ls=(0, (4, 3)), zorder=2)
fs.dot(ax, mom_r.real, mom_r.imag, fs.MOM, size=3.6, zorder=4)
ax.annotate("λ = 1\n+0.818", xy=(rho, 0), xytext=(0.47, -0.02), ha="center", va="center",
            linespacing=1.3,
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))
ax.annotate("λ = 100\n−0.818", xy=(-rho, 0), xytext=(-0.43, -0.02), ha="center",
            va="center", linespacing=1.3,
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))
r10 = mom_roots(10)
r10 = r10[np.argmax(r10.imag)]
ax.annotate("λ = 10", xy=(r10.real, r10.imag), xytext=(0.80, 0.80),
            ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=6))
ax.plot([0, 0], [0, -rho], color=fs.MOM, lw=1.3, zorder=3)
ax.text(0.06, -0.45, "radius √β\n≈ 0.818", ha="left", va="center", linespacing=1.3)

fig.subplots_adjust(wspace=0.12)
fs.save(fig, "fig3_roots")
