"""Figure 5: momentum's running sum v <- beta v + g as a filter / confidence meter.

beta = 81/121 (the post's tuned value for kappa = 100).
Left: steady gradient g = 1 every step  -> v builds up toward 1/(1-beta) = 121/40 ~ 3.0.
Right: alternating gradient +1, -1, ... -> |v| settles at 1/(1+beta) = 121/202 ~ 0.60.
Shared y axis, so the difference in size is the point.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

BETA = 81 / 121
T = 30
t = np.arange(1, T + 1)
g_steady = np.ones(T)
g_alt = np.where(t % 2 == 1, 1.0, -1.0)


def run(g):
    v, out = 0.0, []
    for gi in g:
        v = BETA * v + gi
        out.append(v)
    return np.array(out)


v_steady, v_alt = run(g_steady), run(g_alt)
lim_steady, lim_alt = 1 / (1 - BETA), 1 / (1 + BETA)
print(f"beta = 81/121 = {BETA:.4f}")
print(f"steady: limit 1/(1-beta) = 121/40 = {lim_steady:.4f}; v after {T} steps = {v_steady[-1]:.4f}")
print(f"alternating: limit 1/(1+beta) = 121/202 = {lim_alt:.4f}; "
      f"last two v = {v_alt[-2]:+.4f}, {v_alt[-1]:+.4f}")
print(f"ratio (1+beta)/(1-beta) = 202/40 = {(1 + BETA) / (1 - BETA):.4f}")
k_settle = int(np.argmax(np.abs(np.abs(v_alt) - lim_alt) < 0.01 * lim_alt)) + 1
print(f"alternating |v| within 1% of its limit from step {k_settle}")

fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH_2, 3.9), sharey=True)
panels = [
    (axes[0], g_steady, v_steady, "Steady push: gradients agree"),
    (axes[1], g_alt, v_alt, "Flipping push: gradients disagree"),
]
for ax, g, v, title in panels:
    ax.axhline(0, color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
    ax.plot(t, g, "o", color=fs.INK2, ms=3.5, zorder=2)  # gradients: discrete dots
    ax.plot(t, v, color=fs.MOM, lw=fs.LW, zorder=3)
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=10)
    ax.set_xlim(0.5, T + 0.5)
    ax.set_xlabel("step")
    ax.set_xticks([1, 10, 20, 30])

# left panel
a = axes[0]
a.axhline(lim_steady, color=fs.MOM, lw=fs.LW_THIN, ls=(0, (4, 3)), zorder=1)
a.text(T, lim_steady + 0.12, "momentum v ≈ 3.0: consistent, so bigger steps",
       ha="right", va="bottom")
a.text(T, 1.12, "gradient g = 1", ha="right", va="bottom", color=fs.INK2)

# right panel
b = axes[1]
for s in (1, -1):
    b.axhline(s * lim_alt, color=fs.MOM, lw=fs.LW_THIN, ls=(0, (4, 3)), zorder=1)
b.text(T, 1.12, "gradient flips ±1", ha="right", va="bottom", color=fs.INK2)
b.text(T, 1.75, "momentum v ≈ ±0.6: flipping, so smaller steps", ha="right", va="center")

axes[0].set_ylim(-1.35, 3.55)
axes[0].set_yticks([-1, 0, 1, 2, 3])
axes[0].set_ylabel("value")
axes[1].tick_params(axis="y", left=False)
axes[1].spines["left"].set_visible(False)

fig.subplots_adjust(wspace=0.08)
fs.save(fig, "fig5_momentum_filter")
