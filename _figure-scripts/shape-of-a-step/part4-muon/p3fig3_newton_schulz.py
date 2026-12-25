"""Post 3, figure 3: Newton-Schulz pushes singular values toward 1.

Quintic step on singular values: p(s) = a s + b s^3 + c s^5,
(a, b, c) = (3.4445, -4.7750, 2.0315) (Muon's coefficients), applied 5 times.
Left: p^(5)(sigma) on [0, 1] (linear axes), with p once and the identity for reference.
Right: singular values of a normalized 64x64 matrix over iterations 0..5 (log y).
  X0 = A D / ||A D||_F, A Gaussian (seed 0), D = diag(10^(-3 i/63)).
  X <- a X + b (X X^T) X + c (X X^T)^2 X
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()

A_, B_, C_ = 3.4445, -4.7750, 2.0315
STEPS, N = 5, 64
BAND = (0.68, 1.13)


def p(s):
    return A_ * s + B_ * s**3 + C_ * s**5


def p5(s):
    for _ in range(STEPS):
        s = p(s)
    return s


# ---- scalar map -------------------------------------------------------------
s = np.linspace(0, 1, 200001)
y5 = p5(s)
m = s >= 0.05
print(f"p^(5) on [0.05, 1]: min = {y5[m].min():.4f} (at sigma = {s[m][np.argmin(y5[m])]:.3f}), "
      f"max = {y5[m].max():.4f} (at sigma = {s[m][np.argmax(y5[m])]:.3f})")
print(f"p^(5)(0.001) = {p5(0.001):.4f},  p^(5)(0.01) = {p5(0.01):.4f}")
print(f"growth of tiny values: a = {A_} per round, a^5 = {A_**5:.1f}")

# ---- matrix -------------------------------------------------------------------
rng = np.random.default_rng(0)
D = np.diag(10 ** (-3 * np.arange(N) / (N - 1)))
X = rng.normal(size=(N, N)) @ D
X /= np.linalg.norm(X, "fro")
sigmas = []
for k in range(STEPS + 1):
    sigmas.append(np.linalg.svd(X, compute_uv=False))
    if k < STEPS:
        XXt = X @ X.T
        X = A_ * X + B_ * XXt @ X + C_ * XXt @ XXt @ X
print(f"{'iter':>4} {'min':>10} {'median':>8} {'max':>7}")
for k, sv in enumerate(sigmas):
    print(f"{k:>4} {sv.min():>10.2e} {np.median(sv):>8.4f} {sv.max():>7.4f}")
final = sigmas[-1]
print(f"matrix: final sigma in [0.6, 1.2]: {np.sum((final >= 0.6) & (final <= 1.2))} of {N}; "
      f"in [{BAND[0]}, {BAND[1]}]: {np.sum((final >= BAND[0]) & (final <= BAND[1]))} of {N}")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.5, 3.8),
                               gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.28))

# ---- left: the scalar map ------------------------------------------------------
axL.axhspan(*BAND, color=fs.wash(fs.MUON, 0.18), lw=0, zorder=0)
axL.axhline(1, color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
axL.plot(s, s, color=fs.AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
axL.plot(s, p(s), color=fs.INK2, lw=1.2, zorder=2)
axL.plot(s, y5, color=fs.MUON, lw=fs.LW, zorder=3)

LEAD = dict(arrowstyle="-", color=fs.INK2, lw=fs.LW_THIN, shrinkA=2, shrinkB=2)
pk = s[m][np.argmax(y5[m])]
axL.annotate("five rounds", xy=(0.83, p5(0.83)), xytext=(0.98, 1.24), ha="right",
             va="center", arrowprops=LEAD)
axL.annotate("one round", xy=(0.42, p(0.42)), xytext=(0.3, 1.24), ha="right",
             va="center", color=fs.INK2, arrowprops=LEAD)
axL.text(0.72, 0.63, "no change", ha="left", va="top", color=fs.INK2)
axL.text(0.98, 0.04,
         "a rough sign:\neverything above ~0.05\nlands near 1 (0.68–1.13)",
         ha="right", va="bottom", linespacing=1.35)
axL.set_xlim(0, 1)
axL.set_ylim(0, 1.3)
axL.set_xticks([0, 0.5, 1])
axL.set_xticklabels(["0", "0.5", "1"])
axL.set_yticks([0, 0.5, 1])
axL.set_yticklabels(["0", "0.5", "1"])
axL.set_xlabel("singular value before")
axL.set_ylabel("after")

# ---- right: a real matrix --------------------------------------------------------
axR.set_yscale("log")
axR.axhspan(*BAND, color=fs.wash(fs.MUON, 0.18), lw=0, zorder=0)
axR.axhline(1, color=fs.AXIS, lw=fs.LW_THIN, zorder=1)
jit = np.random.default_rng(1)
for k, sv in enumerate(sigmas):
    xs = k + jit.uniform(-0.17, 0.17, size=sv.size)
    axR.plot(xs, sv, "o", ms=4.5, mfc=fs.MUON, mec=fs.SURFACE, mew=0.6, zorder=3)
axR.text(5.4, 6.5e-6, f"tiny values grow\n×3.4 per round\n(≈ ×{A_**5:.0f} after five)",
         ha="right", va="bottom", linespacing=1.35)
axR.set_xlim(-0.5, 5.5)
axR.set_ylim(5e-6, 2.2)
axR.set_xticks(range(STEPS + 1))
axR.set_xlabel("iteration (64×64 matrix)")
axR.set_ylabel("singular values (log)")
axR.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
axR.set_yticklabels(["0.00001", "0.0001", "0.001", "0.01", "0.1", "1"])
axR.minorticks_off()

fs.save(fig, "p3fig3_newton_schulz")
