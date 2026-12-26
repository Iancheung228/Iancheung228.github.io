"""Figures 7a and 7b (Part 2): fig7_sign_tilt split into two figures, one per bowl.
fig7a_sign_diag: H diagonal, paths + distance (sign descent, gradient descent).
fig7b_sign_tilt: tilted 30 deg, paths + distance (gradient descent, sign descent tilted;
sign descent on the diagonal bowl as a faint reference). fig7_sign_tilt.svg is left untouched.
Original description (fig7, Part 1, section 6): sign descent ignores the curvatures when H is diagonal,
and becomes slower than gradient descent when the bowl is tilted by 30 degrees.

Bowl L = 1/2 w^T H w, H = R diag(1, 100) R^T, R = rotation by 0 deg (panel a) or 30 deg (panel b).
Same start w^(0) = (cos 78°, sin 78°) = (0.208, 0.978) (unit length) in both panels. It avoids the
degenerate starts (on an eigenvector of the tilted H, or a w1 that halving hits exactly), and it is
representative: on
the tilted bowl its sign-descent step count to "1000 times closer" is close to the median over the
200-start protocol of checks/sign_descent_sweep.py.
  sign descent, H diagonal: halving learning rate eta_t = 1/2, 1/4, ... (eta0 = 0.5, gamma = 0.5)
  sign descent, tilted:     best geometric schedule from checks/refine30.py: eta0 = 0.62, gamma = 0.9815
  gradient descent:         eta = 2/101 on both bowls. Both factors have |factor| = 99/101, so
                            ||w^(t)|| = (99/101)^t ||w^(0)|| on either bowl: one curve in panel c.
Convention (as in the sweep): step t = 0, 1, ... uses eta0 * gamma^t.
"1000 times closer": first t with ||w^(s)|| < ||w^(0)|| / 1000 for every later s in a 3000-step run.
Panel c plots, for each run, max over s >= t of ||w^(s)||: the distance the run stays below from
step t on (the quantity the "1000 times closer" count uses; for gradient descent it equals ||w^(t)||).
No step counts are printed on the figure.
"""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()
D = np.diag([1.0, 100.0])
T = 3000
N_SHOW = 30
W0 = np.array([np.cos(np.radians(78)), np.sin(np.radians(78))])
ETA_GD = 2 / 101


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def run_sd(H, eta0, gamma):
    w, lr, P = W0.copy(), eta0, [W0.copy()]
    for _ in range(T):
        w = w - lr * np.sign(H @ w)
        lr *= gamma
        P.append(w.copy())
    return np.array(P)


def run_gd(H):
    w, P = W0.copy(), [W0.copy()]
    for _ in range(T):
        w = w - ETA_GD * H @ w
        P.append(w.copy())
    return np.array(P)


def steps_to_stay(P, k=1000):
    n = np.linalg.norm(P, axis=1)
    above = np.nonzero(n >= n[0] / k)[0]
    return None if above[-1] == len(n) - 1 else above[-1] + 1


H0, H30 = D, rot(30) @ D @ rot(30).T
sd0, sd30 = run_sd(H0, 0.5, 0.5), run_sd(H30, 0.62, 0.9815)
gd0, gd30 = run_gd(H0), run_gd(H30)
n_sd0, n_sd30 = np.linalg.norm(sd0, axis=1), np.linalg.norm(sd30, axis=1)
n_gd0, n_gd30 = np.linalg.norm(gd0, axis=1), np.linalg.norm(gd30, axis=1)

k = {name: steps_to_stay(P) for name, P in
     (("sd diag", sd0), ("sd tilt", sd30), ("gd diag", gd0), ("gd tilt", gd30))}
print("steps to 1000 times closer:", k)
assert np.allclose(n_gd0[:1000], (99 / 101) ** np.arange(1000)), "GD distance is (99/101)^t"
assert np.allclose(n_gd0[:1000], n_gd30[:1000]), "GD distance identical on both bowls"
assert k["sd diag"] < k["gd diag"] / 10, "diagonal: sign descent much faster than GD"
assert k["sd tilt"] > k["gd tilt"], "tilted: sign descent slower than GD"
# the diagonal path does not depend on the curvatures: same path for any a, b > 0
assert np.allclose(sd0[:40], run_sd(np.diag([3.0, 0.07]), 0.5, 0.5)[:40])
# representativeness: the sweep's 200-start median for the tilted bowl at this schedule
rng = np.random.default_rng(1)
S = rng.normal(size=(200, 2)); S /= np.linalg.norm(S, axis=1, keepdims=True)
w, lr, last = S.copy(), 0.62, np.zeros(200, int)
for t in range(1, T + 1):
    w = w - lr * np.sign(w @ H30.T); lr *= 0.9815
    last[np.linalg.norm(w, axis=1) >= 1e-3] = t
print(f"tilted sign descent, 200 starts: median {np.median(last + 1):.0f} "
      f"(this start: {k['sd tilt']}); GD: {k['gd diag']} for every start")

# ---- figures ------------------------------------------------------------------
LIM_X, LIM_Y = (-1.15, 1.15), (-1.0, 1.15)
X, Y = np.meshgrid(np.linspace(*LIM_X, 500), np.linspace(*LIM_Y, 500))
Pg = np.stack([X, Y], -1)
t = np.arange(T + 1)
TMAX = 520
SIGN_FAINT = fs.wash(fs.SIGN, 0.45)


def env(n):
    return np.maximum.accumulate(n[::-1])[::-1]


assert np.allclose(env(n_gd0), n_gd0)


def path(ax, P, color, ms, lw):
    p = P[:N_SHOW + 1]
    ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, zorder=3)
    ax.plot(p[1:, 0], p[1:, 1], "o", ms=ms, mfc=color, mec=fs.SURFACE, mew=0.5, zorder=4)


def path_panel(ax, H, sd, gd, title):
    Lg = 0.5 * np.einsum("...i,ij,...j->...", Pg, H, Pg)
    L0 = 0.5 * W0 @ H @ W0
    ax.contour(X, Y, Lg, levels=L0 * np.array([0.01, 0.04, 0.16, 0.36, 0.64, 1.0]),
               colors=fs.CONTOUR_LINE, linewidths=0.7, zorder=1)
    path(ax, gd, fs.GD_LIGHT, 1.6, 0.4)   # light, thin: the dense zigzag stays in the background
    path(ax, sd, fs.SIGN, 4.2, 1.3)
    fs.dot(ax, *W0, fs.INK, zorder=6)
    ax.plot(0, 0, marker="+", ms=10, mew=1.6, color=fs.INK, zorder=6)
    ax.set_xlim(*LIM_X); ax.set_ylim(*LIM_Y); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(fs.AXIS)
    ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=18)
    ax.text(0, 1.02, f"first {N_SHOW} steps", transform=ax.transAxes, ha="left", va="bottom",
            color=fs.INK2, fontsize=fs.FS_SMALL)
    ax.text(W0[0] + 0.07, W0[1] + 0.02, "$w^{(0)}$", ha="left", va="bottom", fontsize=fs.FS_SMALL)
    ax.text(0.06, -0.08, "$w^*$", ha="left", va="top", fontsize=fs.FS_SMALL)


def dist_panel(ax, title):
    ax.axhline(1e-3, color=fs.INK2, lw=fs.LW_THIN, ls=(0, (1, 2)), zorder=1)
    ax.text(40, 1.2e-3, "1000 times closer", ha="left", va="bottom", color=fs.INK2,
            fontsize=fs.FS_SMALL)
    ax.set_xlim(0, TMAX); ax.set_ylim(1e-4, 2)
    ax.set_xlabel("step $t$")
    ax.set_ylabel("distance to $w^*$ (largest from $t$ on)")
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_title(title, loc="left", fontsize=fs.FS, color=fs.INK, pad=18)
    ax.text(0, 1.02, "log scale", transform=ax.transAxes, ha="left", va="bottom",
            color=fs.INK2, fontsize=fs.FS_SMALL)


def new_fig():
    fig = plt.figure(figsize=(fs.WIDTH_2 - 1.4, 3.7))
    gsp = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.32)
    return fig, fig.add_subplot(gsp[0, 0]), fig.add_subplot(gsp[0, 1])


# ---- fig7a: H diagonal ----
fig, axP, axD = new_fig()
path_panel(axP, H0, sd0, gd0, "Paths, $H$ diagonal")
axP.text(-1.08, 0.72, "sign descent", ha="left", va="center", color=fs.INK, fontsize=fs.FS_SMALL)
axP.text(0.30, -0.62, "gradient\ndescent", ha="left", va="center", color=fs.INK,
         fontsize=fs.FS_SMALL, linespacing=1.2)
dist_panel(axD, "Distance to $w^*$, $H$ diagonal")
axD.semilogy(t, env(n_gd0), color=fs.GD, lw=fs.LW, zorder=3)
axD.semilogy(t, env(n_sd0), color=fs.SIGN, lw=fs.LW, zorder=3)
axD.text(28, 1.6e-2, "sign descent", ha="left", va="top", color=fs.INK, fontsize=fs.FS_SMALL)
axD.text(250, 0.05, "gradient descent", ha="left", va="bottom", color=fs.INK,
         fontsize=fs.FS_SMALL)
fig.text(0.5, -0.04, "magenta: sign descent, learning rate halved each step     "
         "blue: gradient descent", ha="center", va="top", color=fs.INK2, fontsize=fs.FS_SMALL)
fs.save(fig, "fig7a_sign_diag")
plt.close(fig)

# ---- fig7b: tilted by 30 degrees ----
fig, axP, axD = new_fig()
path_panel(axP, H30, sd30, gd30, "Paths, bowl tilted by 30°")
axP.text(-1.08, 0.72, "sign descent", ha="left", va="center", color=fs.INK, fontsize=fs.FS_SMALL)
axP.text(0.42, -0.45, "gradient\ndescent", ha="left", va="center", color=fs.INK,
         fontsize=fs.FS_SMALL, linespacing=1.2)
dist_panel(axD, "Distance to $w^*$, tilted by 30°")
axD.semilogy(t, env(n_sd0), color=SIGN_FAINT, lw=1.4, zorder=2)
axD.semilogy(t, env(n_gd30), color=fs.GD, lw=fs.LW, zorder=3)
axD.semilogy(t, env(n_sd30), color=fs.SIGN, lw=1.6, ls=(0, (4, 2.5)), zorder=4)
axD.text(28, 1.6e-2, "sign descent,\n$H$ diagonal", ha="left", va="top",
         color=fs.INK2, fontsize=fs.FS_SMALL, linespacing=1.2)
axD.text(215, 0.12, "sign descent,\ntilted", ha="left", va="bottom", color=fs.INK,
         fontsize=fs.FS_SMALL, linespacing=1.2)
axD.text(95, 4.5e-4, "gradient descent,\ntilted", ha="left", va="top", color=fs.INK,
         fontsize=fs.FS_SMALL, linespacing=1.2)
fig.text(0.5, -0.04, "magenta: sign descent (dashed: tilted, best schedule found; faint: $H$ diagonal)     "
         "blue: gradient descent", ha="center", va="top", color=fs.INK2, fontsize=fs.FS_SMALL)
fs.save(fig, "fig7b_sign_tilt")
