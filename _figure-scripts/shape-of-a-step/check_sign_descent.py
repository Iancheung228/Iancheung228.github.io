"""Check behind Post 1's sign-descent hint: on the aligned bowl the curvatures drop out;
tilted 30 degrees, sign descent becomes slower than plain gradient descent.

Protocol (same for both methods):
- bowl L = 1/2 w^T H w, H = R diag(1, 100) R^T, tilt angle 0 or 30 degrees;
- 200 random unit-length starts;
- count steps until ||w|| drops below ||w0|| / 1000 AND stays below for the rest of a
  3000-step run;
- gradient descent at its best fixed rate eta = 2/101;
- sign descent with ONE shrinking schedule eta_t = eta0 * decay**t per bowl, chosen from
  a grid to minimise the median (schedules that fail on any start are excluded).
Also checks that on the aligned bowl sign(H w) == sign(w), so the path does not depend on
the curvatures at all.
"""
import numpy as np

D = np.diag([1.0, 100.0])
MAX = 3000


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def steps_to_stay(norms, thresh):
    above = np.nonzero(norms >= thresh)[0]
    if len(above) == 0:
        return 0
    last = above[-1]
    return None if last == len(norms) - 1 else last + 1


def run_sd(H, w0, eta0, decay):
    w, out = np.array(w0, float), []
    for t in range(1, MAX + 1):
        w = w - eta0 * decay**t * np.sign(H @ w)
        out.append(np.linalg.norm(w))
    return np.array(out)


def run_gd(H, w0, eta):
    w, out = np.array(w0, float), []
    for t in range(1, MAX + 1):
        w = w - eta * H @ w
        out.append(np.linalg.norm(w))
    return np.array(out)


rng = np.random.default_rng(1)
starts = [v / np.linalg.norm(v) for v in rng.normal(size=(200, 2))]
w = rng.normal(size=2)
assert np.all(np.sign(D @ w) == np.sign(w))

grid = [(e, d) for e in (0.02, 0.05, 0.1, 0.16, 0.25) for d in (0.95, 0.97, 0.98, 0.985, 0.99, 0.995)]
for deg in (0, 30):
    H = rot(np.deg2rad(deg)) @ D @ rot(np.deg2rad(deg)).T
    gd = np.median([steps_to_stay(run_gd(H, s, 2 / 101), 1e-3) for s in starts])
    best = None
    for e, d in grid:
        res = [steps_to_stay(run_sd(H, s, e, d), 1e-3) for s in starts]
        if any(r is None for r in res):
            continue
        med = np.median(res)
        if best is None or med < best[0]:
            best = (med, e, d)
    print(f"tilt {deg:2d} deg: gradient descent median {gd:.0f} steps; "
          f"sign descent best single schedule median {best[0]:.0f} (eta0={best[1]}, decay={best[2]})")
