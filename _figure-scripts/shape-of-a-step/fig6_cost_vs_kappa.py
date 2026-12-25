"""Figure 6: steps to shrink ||w|| 1000-fold vs condition number kappa (log-log).

Bowl L = 1/2 (w1^2 + kappa w2^2), start (1, 1). Every point comes from running the method.
  gradient descent: best fixed eta = 2/(kappa + 1)
  momentum (heavy ball): sqrt(beta) = (sqrt(kappa) - 1)/(sqrt(kappa) + 1), eta = 4/(sqrt(kappa) + 1)^2
  Newton: w <- w - H^{-1} g, lands on the minimum in 1 step
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

import figstyle as fs

fs.apply()

W0 = np.array([1.0, 1.0])
TARGET = np.linalg.norm(W0) / 1000
MAX_STEPS = 10**6


def steps_gd(kappa):
    lam = np.array([1.0, kappa])
    eta = 2 / (kappa + 1)
    w = W0.copy()
    for k in range(1, MAX_STEPS):
        w = w - eta * lam * w
        if np.hypot(*w) < TARGET:
            return k
    raise RuntimeError


def steps_mom(kappa):
    lam = np.array([1.0, kappa])
    rk = np.sqrt(kappa)
    beta = ((rk - 1) / (rk + 1)) ** 2
    eta = 4 / (rk + 1) ** 2
    w, v = W0.copy(), np.zeros(2)
    for k in range(1, MAX_STEPS):
        v = beta * v + lam * w
        w = w - eta * v
        if np.hypot(*w) < TARGET:
            return k
    raise RuntimeError


def steps_newton(kappa):
    lam = np.array([1.0, kappa])
    w = W0.copy()
    for k in range(1, 10):
        w = w - (lam * w) / lam          # H^{-1} g
        if np.hypot(*w) < TARGET:
            return k
    raise RuntimeError


kappas = np.geomspace(2, 1e4, 49)
gd = np.array([steps_gd(k) for k in kappas])
mom = np.array([steps_mom(k) for k in kappas])
newton = np.array([steps_newton(k) for k in kappas])

print(f"{'kappa':>8} {'GD':>8} {'momentum':>9} {'Newton':>7} {'GD/mom':>7}")
quoted = {}
for k in (10, 100, 1000, 10000):
    quoted[k] = (steps_gd(k), steps_mom(k), steps_newton(k))
    a, b, c = quoted[k]
    print(f"{k:>8} {a:>8} {b:>9} {c:>7} {a / b:>7.1f}")

fig, ax = plt.subplots(figsize=(fs.WIDTH_1, 4.2))
ax.set_xscale("log")
ax.set_yscale("log")

# kappa = 100 guide
ax.axvline(100, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
ax.text(100, 2.4e5, "κ = 100", ha="center", va="bottom", color=fs.INK2)

ax.plot(kappas, gd, color=fs.GD, lw=fs.LW, zorder=3)
ax.plot(kappas, mom, color=fs.MOM, lw=fs.LW, zorder=3)
ax.plot(kappas, newton, color=fs.INK2, lw=fs.LW, zorder=3)

for y, c in zip(quoted[100], (fs.GD, fs.MOM, fs.INK2)):
    fs.dot(ax, 100, y, c, zorder=5)
    if y == 1:
        ax.text(100 * 1.18, 1.18, "1", ha="left", va="bottom")
    else:
        ax.text(100 * 1.22, y, f"{y:,}", ha="left", va="center")

# direct labels
ax.text(150, 8e3, "gradient descent:\ngrows like κ", ha="left", va="bottom",
        linespacing=1.35)
ax.text(1.5e3, 1.4e2, "momentum:\ngrows like √κ", ha="left", va="top", linespacing=1.35)
ax.text(1e4, 1.35, "Newton / perfect curvature: 1 step", ha="right", va="bottom")

ax.set_xlim(2, 1e4)
ax.set_ylim(0.7, 2e5)
ax.xaxis.set_major_locator(FixedLocator([2, 10, 100, 1000, 10000]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["2", "10", "100", "1,000", "10,000"])
ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000, 100000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels(["1", "10", "100", "1,000", "10,000", "100,000"])
ax.set_xlabel("condition number κ")
ax.set_ylabel("steps to get 1000× closer")

fs.save(fig, "fig6_cost_vs_kappa")
