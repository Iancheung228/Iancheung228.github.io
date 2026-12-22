"""Part 2b, figure 3: average step against the signal-to-noise ratio s, each as a fraction of its own full step.
Sign descent: 2 Phi(s) - 1 (fraction of eta).
RMSProp (and Adam, same average): s / sqrt(1 + s^2) (fraction of eta).
Best multiplier: s^2 / (1 + s^2) (fraction of Part 1's perfect step gbar/lambda).
For small s: sign ~ 0.80 s, RMSProp ~ s, best ~ s^2.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import figstyle as fs

fs.apply()
s = np.linspace(0, 3, 400)
curves = [
    ("sign descent, $2\\Phi(s)-1$", 2 * norm.cdf(s) - 1, fs.SIGN),
    ("RMSProp and Adam, $s\\,/\\,(1+s^2)^{1/2}$", s / np.sqrt(1 + s * s), fs.RMSPROP),
    ("best step, $s^2/(1+s^2)$", s * s / (1 + s * s), fs.INK),
]
fig, ax = plt.subplots(figsize=(fs.WIDTH_1, 3.8))
lab_xy = {0: (1.15, 0.86), 1: (1.55, 0.67), 2: (1.6, 0.46)}
for i, (lab, y, c) in enumerate(curves):
    ax.plot(s, y, color=c, lw=fs.LW, ls="-" if i < 2 else (0, (5, 3)))
    ax.lines[-1].set_label(lab)
ax.axvline(0.1, color=fs.AXIS, lw=0.8, ls=(0, (1, 2)))
for v, c, dy in ((0.0797, fs.SIGN, -0.035), (0.0995, fs.RMSPROP, 0.035), (0.0099, fs.INK, -0.03)):
    fs.dot(ax, 0.1, v, c, size=3.5)
ax.legend(loc="lower right", frameon=False, fontsize=fs.FS, handlelength=2.6)
ax.set_xlim(0, 3); ax.set_ylim(0, 1.02)
ax.set_xlabel(r"signal-to-noise ratio $s = \bar g/\sigma$")
ax.set_ylabel("average step,\ndivided by its scale")
ax.set_title("How far each rule moves on average", loc="left", fontsize=fs.FS, color=fs.INK)
fs.save(fig, "p2bfig3_avg_step")
