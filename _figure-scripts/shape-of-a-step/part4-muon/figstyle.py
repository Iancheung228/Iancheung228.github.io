r"""Shared figure style for the gradient-descent / momentum post.

Colors come from the dataviz skill's default palette (light mode).
Series convention across every figure:
    gradient descent -> GD (blue, categorical slot 1)
    momentum         -> MOM (orange, categorical slot 2)
    Newton           -> NEWTON (near-black ink; neutral, can't collide with a hue)
    sign descent     -> SIGN (magenta, slot 5 at its darker step #e24d8b)
    Adam             -> ADAM (green, slot 6)
    RMSProp          -> RMSPROP (violet, slot 7)
    Muon             -> MUON (yellow, slot 4). Passes vs GD, SIGN, ADAM, RMSPROP;
                        fails vs MOM (normal-vision dE 12.4): label + second encoding
                        if both appear. Low contrast on white (2.05:1): use for
                        fills, bars, dots and >= 2px lines; never for text.
GD / SIGN / ADAM pass the dataviz validator on all pairs (light mode), and so do
SIGN / RMSPROP / ADAM. RMSPROP vs GD fails (blue and violet too close): never put
them in one plot without direct labels and a second encoding.
ADAM vs MOM fails the CVD check (protan): if both share a plot, direct-label
them and give one a second encoding (dash or markers).
Text never wears a series color; it uses INK / INK2.
Math uses matplotlib mathtext set in Inter ($w_0$, $\eta$), so symbols match the text face.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---- colors -------------------------------------------------------------
GD = "#257de0"        # gradient descent (slot 1, blue)
MOM = "#f47230"       # momentum (slot 2, orange)
GD_LIGHT = "#6aabf1"  # lighter step of the GD ramp (step 300)
GD_DARK = "#1757ac"   # darker step of the GD ramp (step 600)
GD_WASH = "#e8f1fc"   # GD hue at ~10% on white, for shaded bands
NEWTON = "#191919"    # Newton (same value as INK)
SIGN = "#e24d8b"      # sign descent (slot 5 magenta, darker step for legibility)
ADAM = "#008a17"      # Adam (slot 6 green)
RMSPROP = "#6a4ce2"   # RMSProp (slot 7 violet)
MUON = "#f2a600"      # Muon (slot 4 yellow)
NEUTRAL_ARROW = "#9c9c9c"  # a plain direction such as -g, not a method's step

INK = "#191919"       # primary text / "true" quantities
INK2 = "#666666"      # secondary text, axis ticks and titles
GRID = "#e7e7e7"      # hairline gridlines, faint guides
AXIS = "#c2c2c2"      # baselines / axis spines
SURFACE = "#ffffff"

# pale gray steps for filled loss contours: valley floor = white, walls darker
CONTOUR_FILLS = ["#ffffff", "#f8f8f8", "#f2f2f2", "#ececec", "#e6e6e6", "#e0e0e0"]
CONTOUR_LINE = "#d4d4d4"


def pale_fills(n, lo="#ffffff", hi="#e0e0e0"):
    """n pale gray steps from lo (valley floor) to hi (walls), for contourf."""
    import numpy as _np
    a = _np.array(mpl.colors.to_rgb(lo))
    b = _np.array(mpl.colors.to_rgb(hi))
    return [mpl.colors.to_hex(a + (b - a) * t) for t in _np.linspace(0, 1, n)]


def wash(color, alpha=0.10):
    """The series hue at ~10% on white, as an opaque color (no alpha stacking)."""
    import numpy as _np
    c = _np.array(mpl.colors.to_rgb(color))
    return mpl.colors.to_hex(1 - alpha * (1 - c))

# ---- sizes ----------------------------------------------------------------
WIDTH_1 = 7.0         # single-panel width, inches
WIDTH_2 = 9.0         # two-panel width, inches
FS = 11               # base font size (labels, annotations)
FS_SMALL = 10         # tick labels
LW = 2.0              # data lines
LW_THIN = 1.0         # hairlines, connectors, thin paths
MS = 4.5              # marker radius in points (markersize = 2*MS)

DPI_PNG = 200

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans"],
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
        "mathtext.sf": "Inter",
        "mathtext.cal": "Inter",
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.labelsize": FS,
        "axes.edgecolor": AXIS,
        "axes.linewidth": LW_THIN,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": LW_THIN,
        "ytick.major.width": LW_THIN,
        "lines.linewidth": LW,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "round",
        "legend.frameon": False,
        "svg.fonttype": "path",       # text as outlines: SVG looks the same without Inter installed
        "axes.unicode_minus": True,
    })


def dot(ax, x, y, color, size=MS, zorder=5, **kw):
    """Filled marker with a 2px surface ring (dataviz mark spec)."""
    ax.plot(x, y, "o", ms=2 * size, mfc=color, mec=SURFACE, mew=1.5,
            zorder=zorder, **kw)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=DPI_PNG, bbox_inches="tight",
                pad_inches=0.05)
    print(f"saved {FIG_DIR / name}.svg/.png")
