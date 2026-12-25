"""Part 2b, figure 1: how often one reading has the right sign.
Left: pdf of one reading divided by sigma, for gbar = 2, sigma = 2 (s = 1): N(1, 1).
      Area right of 0 (right sign) = Phi(1) = 84.1%; left = 15.9%.
      Ticks: the four example readings 3.1, 0.4, -0.8, 2.6, divided by sigma = 2.
Right: Phi(s) against the signal-to-noise ratio s, with points at s = 0.1, 0.5, 1, 2, 3.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import figstyle as fs

fs.apply()
RIGHT, WRONG = fs.ADAM, "#d64545"
fig, (a, b) = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
s = 1.0
x = np.linspace(-2.6, 4.6, 800)
y = norm.pdf(x, s, 1)
a.fill_between(x, y, where=x >= 0, color=RIGHT, alpha=0.22, lw=0)
a.fill_between(x, y, where=x <= 0, color=WRONG, alpha=0.25, lw=0)
a.plot(x, y, color=fs.INK, lw=fs.LW)
a.axvline(0, color=fs.INK2, lw=1, ls=(0, (4, 3)))
a.axvline(s, color=fs.INK2, lw=0.8, ls=(0, (1, 2)), ymax=0.93)
a.text(s + 0.06, 0.405, r"centre: $\bar g/\sigma = s = 1$", color=fs.INK2, fontsize=fs.FS_SMALL, va="bottom")
a.text(2.45, 0.2, "right sign\n84.1%", color=RIGHT, ha="center", fontsize=fs.FS, fontweight="semibold")
a.text(-1.55, 0.13, "wrong sign\n15.9%", color=WRONG, ha="center", fontsize=fs.FS, fontweight="semibold")
for r in [3.1, 0.4, -0.8, 2.6]:
    a.plot([r / 2] * 2, [0, 0.025], color=fs.INK, lw=1.4)
a.text(-0.4, 0.033, "example readings", color=fs.INK2, fontsize=fs.FS_SMALL - 1, ha="right", va="bottom")
a.set_xlim(-2.6, 4.6); a.set_ylim(0, 0.46)
a.set_yticks([])
a.set_xlabel(r"one reading divided by the noise, $g/\sigma$  (random)")
a.set_title("Where one reading lands (pdf)", loc="left", fontsize=fs.FS, color=fs.INK)
for sp in ("left", "right", "top"): a.spines[sp].set_visible(False)

ss = np.linspace(0, 3.2, 400)
b.plot(ss, 100 * norm.cdf(ss), color=fs.INK, lw=fs.LW)
pts = [(0.1, "54%"), (0.5, "69%"), (1, "84%"), (2, "98%"), (3, "99.9%")]
for sv, lab in pts:
    p = 100 * norm.cdf(sv)
    fs.dot(b, sv, p, fs.ADAM if sv == 1 else fs.INK)
    if sv == 0.1:
        b.text(sv + 0.1, p + 0.8, f"$s={sv:g}$: {lab}", fontsize=fs.FS_SMALL, color=fs.INK, va="bottom")
    elif sv == 2:
        b.text(sv - 0.12, p + 0.8, f"$s={sv:g}$: {lab}", fontsize=fs.FS_SMALL, color=fs.INK, va="bottom", ha="right")
    elif sv == 3:
        b.text(sv, p - 3.2, f"$s={sv:g}$: {lab}", fontsize=fs.FS_SMALL, color=fs.INK, va="top", ha="center")
    else:
        b.text(sv + 0.08, p - 3.2, f"$s={sv:g}$: {lab}", fontsize=fs.FS_SMALL, color=fs.INK, va="top")
b.axhline(50, color=fs.AXIS, lw=0.8, ls=(0, (4, 3)))
b.text(3.15, 51.5, "coin flip", color=fs.INK2, fontsize=fs.FS_SMALL, ha="right", va="bottom")
b.set_xlim(0, 3.2); b.set_ylim(45, 103)
b.set_yticks([50, 75, 100]); b.set_yticklabels(["50%", "75%", "100%"])
b.set_xlabel(r"signal-to-noise ratio $s = \bar g/\sigma$  (a fixed number)")
b.set_title(r"Chance the sign is right, $\Phi(s)$", loc="left", fontsize=fs.FS, color=fs.INK)
fig.subplots_adjust(wspace=0.18)
fs.save(fig, "p2bfig1_sign_prob")
