"""Post 2, figure 3: sign descent, RMSProp and Adam on one noisy weight.

Gradient readings g_t ~ Normal(s, 1) i.i.d., s = signal-to-noise ratio.
  sign descent: step_t = sign(g_t)
  RMSProp:      v_t = b2 v + (1-b2) g^2,             step_t = g_t / sqrt(v_t)
  Adam:         m_t = b1 m + (1-b1) g, same v_t,     step_t = m_t / sqrt(v_t)
                b1 = 0.9, b2 = 0.999, eps = 0, no bias correction (measured after warm-up)
All three see the same readings. 60,000 readings per s (smoother curves than 20k);
the first 5,000 are warm-up and discarded.
Line = mean step; band = 10th to 90th percentile of single steps.
Theory: sign mean = erf(s / sqrt 2); RMSProp and Adam mean ~ s / sqrt(1 + s^2).

Two panels: left sign vs RMSProp (equally jumpy; RMSProp's mean = signal/noise),
right RMSProp vs Adam (same mean; averaging the numerator makes steps smooth).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from scipy.signal import lfilter
from scipy.special import erf

import figstyle as fs

fs.apply()

B1, B2 = 0.9, 0.999
N, WARM = 60_000, 5_000
S = np.round(np.arange(0, 3.0001, 0.02), 2)
rng = np.random.default_rng(0)


def ema(x, b):
    """y_t = b y_{t-1} + (1-b) x_t with y_0 = 0 (same as the optimizer recursion)."""
    return lfilter([1 - b], [1, -b], x)


def band(x, **kw):
    return np.percentile(x, [10, 90], **kw)


stats = {"sign": [], "rms": [], "adam": []}
for s in S:
    g = rng.normal(s, 1.0, N)
    v = ema(g * g, B2)
    m = ema(g, B1)
    steps = {
        "sign": np.sign(g)[WARM:],
        "rms": (g / np.sqrt(v))[WARM:],
        "adam": (m / np.sqrt(v))[WARM:],
    }
    for k, x in steps.items():
        kw = {"method": "inverted_cdf"} if k == "sign" else {}
        stats[k].append((x.mean(), *band(x, **kw)))
stats = {k: np.array(v).T for k, v in stats.items()}       # rows: mean, lo, hi

print(f"{'s':>4} | {'sign mean':>9} {'band':>5} | {'RMSProp mean':>12} {'band':>5} | "
      f"{'Adam mean':>9} {'band':>5} | {'erf(s/√2)':>9} {'s/√(1+s²)':>9}")
for q in (0.1, 0.5, 1.0, 2.0, 3.0):
    i = int(np.argmin(np.abs(S - q)))
    row = [f"{q:>4}"]
    for k, w in (("sign", 9), ("rms", 12), ("adam", 9)):
        mu, lo, hi = stats[k][:, i]
        row.append(f"{mu:>{w}.3f} {hi - lo:>5.2f}")
    row.append(f"{erf(q / np.sqrt(2)):>9.3f} {q / np.sqrt(1 + q * q):>9.3f}")
    print(" | ".join(row))

STYLE = {
    "sign": dict(color=fs.SIGN, label="sign descent", step="mid"),
    # dashed: RMSProp's mean coincides with Adam's, so it must stay visible on top
    "rms": dict(color=fs.RMSPROP, label="RMSProp: g / √v", step=None, ls=(0, (4, 2.5))),
    "adam": dict(color=fs.ADAM, label="Adam: m / √v", step=None),
}
BAND_ALPHA = 0.16


def draw(ax, key, z):
    st = STYLE[key]
    mu, lo, hi = stats[key]
    if key == "adam":   # narrowest band, drawn last and opaque so it reads clean
        ax.fill_between(S, lo, hi, color=fs.wash(st["color"], 0.2), lw=0, zorder=z)
    else:
        ax.fill_between(S, lo, hi, step=st["step"], color=st["color"], alpha=BAND_ALPHA,
                        lw=0, zorder=z)
    ax.plot(S, mu, color=st["color"], lw=fs.LW, ls=st.get("ls", "-"),
            zorder=z + 10 + (5 if key == "rms" else 0))


def legend(ax, keys):
    def patch(k):
        if k == "adam":
            return Patch(color=fs.wash(STYLE[k]["color"], 0.2), lw=0)
        return Patch(color=STYLE[k]["color"], alpha=BAND_ALPHA, lw=0)
    handles = [(patch(k), Line2D([], [], color=STYLE[k]["color"], lw=fs.LW,
                                 ls=STYLE[k].get("ls", "-"))) for k in keys]
    ax.legend(handles, [STYLE[k]["label"] for k in keys],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
              loc="lower right", handlelength=2.2, labelcolor=fs.INK, fontsize=fs.FS,
              borderaxespad=0.3)


fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
panels = [
    (axes[0], ("sign", "rms"), "Sign descent vs RMSProp",
     "both jumpy; RMSProp's mean is s/√(1+s²)"),
    (axes[1], ("rms", "adam"), "RMSProp vs Adam",
     "same mean; Adam's steps are smooth"),
]
for ax, keys, title, sub in panels:
    ax.axhline(0, color=fs.AXIS, lw=fs.LW_THIN, zorder=0)
    for y in (-1, 1):
        ax.axhline(y, color=fs.GRID, lw=fs.LW_THIN, zorder=0)
    for z, k in enumerate(keys):
        draw(ax, k, z + 1)
    legend(ax, keys)
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=24)
    ax.text(0, 1.02, sub, transform=ax.transAxes, ha="left", va="bottom", color=fs.INK2)
    ax.set_xlim(0, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("signal-to-noise ratio  s")

axes[0].set_ylim(-1.45, 1.75)
axes[0].set_yticks([-1, -0.5, 0, 0.5, 1, 1.5])
axes[0].set_yticklabels(["−1", "−0.5", "0", "0.5", "1", "1.5"])
axes[0].set_ylabel("step per reading")
axes[1].tick_params(axis="y", left=False)
axes[1].spines["left"].set_visible(False)
axes[1].text(2.97, -0.12, "line = mean step\nband = 10th–90th percentile\nof single steps",
             ha="right", va="top", color=fs.INK2, linespacing=1.35)

fig.subplots_adjust(wspace=0.06)
fs.save(fig, "p2fig3_sign_vs_adam")
