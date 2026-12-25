"""Figure 1: the linear forecast has no minimizer; adding the penalty gives a quadratic in the step,
and gradient descent steps to its minimizer.

Labels follow the series glossary: the current point is w (not w0); the horizontal axis is the
point w + Delta after a step Delta; the penalty is 1/(2 eta) Delta^2; "bowl" is reserved for the
loss, so the forecast + penalty curve is called a quadratic, and its lowest point its minimizer.
(The code keeps the variable name w0 for the current point.)

True loss   L(w) = 0.5 w^2 + 0.1 w^4
Current     w0 = 1.5
Step size   eta = 0.25
Model       L(w0) + L'(w0)(w - w0) + (w - w0)^2 / (2 eta)
            same value and slope as L at w0; curvature 1/eta = 4 (L's own curvature there is L''(w0) = 1 + 1.2 w0^2 = 3.7)
Its bottom  w0 - eta L'(w0)  (the gradient descent step)
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()


def L(w):
    return 0.5 * w**2 + 0.1 * w**4


def dL(w):
    return w + 0.4 * w**3


w0, eta = 1.5, 0.25
L0, g0 = L(w0), dL(w0)
w_step = w0 - eta * g0
model_min = L0 - eta * g0**2 / 2
print(f"L(w0) = {L0:.4f}, L'(w0) = {g0:.4f}, L''(w0) = {1 + 1.2 * w0**2:.3f}, 1/eta = {1 / eta}")
print(f"GD step w0 - eta*L'(w0) = {w_step:.4f}; model bottom = {model_min:.4f}; "
      f"true L there = {L(w_step):.4f}")

w = np.linspace(-1.25, 2.15, 600)
tangent = L0 + g0 * (w - w0)
model = tangent + (w - w0) ** 2 / (2 * eta)
ylo, yhi = -2.9, 4.2

fig, (axL, axR) = plt.subplots(1, 2, figsize=(fs.WIDTH_2 + 0.6, 3.9), sharey=True,
                               gridspec_kw=dict(wspace=0.08))

for ax in (axL, axR):
    ax.plot(w, L(w), color=fs.AXIS, lw=fs.LW, zorder=1)
    ax.set_xlim(w[0], w[-1])
    ax.set_ylim(ylo, yhi)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("$w + \\Delta$", labelpad=4)
axL.text(-1.2, 1.05, "true loss", color=fs.INK2, ha="left", va="bottom")
axR.text(-1.2, 1.05, "true loss", color=fs.INK2, ha="left", va="bottom")

# ---- left: forecast alone ---------------------------------------------------
axL.plot(w, tangent, color=fs.INK, lw=1.8, ls=(0, (4, 3)), zorder=2)
fs.dot(axL, w0, L0, fs.INK, zorder=6)
axL.text(w0 + 0.08, L0 - 0.1, "$w$", ha="left", va="top")
axL.annotate("", xy=(0.0, L0 + g0 * (0.0 - w0)), xytext=(0.15, L0 + g0 * (0.15 - w0)),
             arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=1.4, mutation_scale=13,
                             shrinkA=0, shrinkB=0), zorder=4)
axL.text(0.55, -1.9, "linear forecast:\nkeeps going down,\nno minimizer", ha="left", va="center",
         color=fs.INK, linespacing=1.35)
axL.set_title("1. Forecast alone", loc="left", fontsize=fs.FS, color=fs.INK, pad=6)

# ---- right: forecast + penalty ----------------------------------------------
axR.plot(w, tangent, color=fs.INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
axR.plot(w, model, color=fs.GD, lw=fs.LW, zorder=4)
axR.annotate("", xy=(w_step, model_min), xytext=(w0, L0),
             arrowprops=dict(arrowstyle="-|>", color=fs.GD, lw=1.4, shrinkA=7, shrinkB=7,
                             mutation_scale=12, connectionstyle="arc3,rad=0.35"), zorder=5)
fs.dot(axR, w0, L0, fs.INK, zorder=6)
fs.dot(axR, w_step, model_min, fs.GD, zorder=6)
axR.text(w0 + 0.08, L0 - 0.1, "$w$", ha="left", va="top")
axR.annotate("gradient descent's step\n= minimizer of forecast + penalty", xy=(w_step, model_min),
             xytext=(-1.2, -1.0), ha="left", va="center", color=fs.INK, linespacing=1.35,
             arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=4, shrinkB=7))
axR.text(-0.05, 3.85, "forecast + penalty $\\frac{1}{2\\eta}\\Delta^2$",
         ha="left", va="center", color=fs.INK)
axR.set_title("2. Forecast + penalty: a quadratic in $\\Delta$", loc="left", fontsize=fs.FS, color=fs.INK, pad=6)

fs.save(fig, "fig1_forecast_penalty")
