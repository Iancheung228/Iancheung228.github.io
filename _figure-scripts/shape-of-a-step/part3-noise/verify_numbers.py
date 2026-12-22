"""Part 2b: every number in the post, computed."""
import numpy as np
from math import erf, sqrt, comb
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
print("1. P(sign right) = Phi(s)")
for s in [0.1, 0.5, 1, 2, 3]: print(f"  s={s}: {100*Phi(s):.1f}%")
print("  example gbar=2, sigma=2 -> s=1:", round(Phi(1), 4), " wrong:", round(1 - Phi(1), 4))
print("2. sign step mean = eta(2Phi(s)-1)")
for s in [0.1, 1, 3]: print(f"  s={s}: {2*Phi(s)-1:.4f} eta")
p = Phi(0.1); m = 2 * p - 1; var = 1 - m**2
print(f"  s=0.1: p={p:.4f}, mean={m:.4f}, var={var:.4f}, sd={sqrt(var):.4f}")
print("3. 100 steps at s=0.1")
n = 100
P = lambda k: comb(n, k) * p**k * (1 - p)**(n - k)
closer = sum(P(k) for k in range(51, 101)); tie = P(50); farther = sum(P(k) for k in range(0, 50))
print(f"  mean {n*m:.2f} eta, sd {sqrt(n*var):.2f} eta; closer {closer:.3f}, tie {tie:.3f}, farther {farther:.3f}")
for n2 in [100, 625, 2500]: print(f"  k={n2}: drift {n2*m:.1f}, wobble {sqrt(n2*var):.1f}")
print("  drift = wobble when k =", round(var / m**2, 1))
print("4. sign descent E[dL], eta=0.1, lam=1, sigma=1")
eta, lam, sig = 0.1, 1.0, 1.0
for s in [2, 1, 0.5, 0.25, 0.1]:
    gb = s * sig; gain = eta * gb * (2 * Phi(s) - 1); cost = 0.5 * lam * eta**2
    print(f"  s={s}: gain {gain:.4f}, cost {cost:.4f}, change {-gain+cost:+.4f}")
print("  break-even s (gain=cost):", end=" ")
from scipy.optimize import brentq
print(round(brentq(lambda s: eta*s*(2*Phi(s)-1) - 0.5*lam*eta**2, 0.05, 1), 3))
print("5. best multiplier: brute force vs formula")
for s in [0.1, 0.5, 1, 2]:
    gb = s; cs = np.linspace(0, 2, 200001)
    EL = -cs * gb**2 + 0.5 * lam * cs**2 * (gb**2 + sig**2)
    print(f"  s={s}: brute {cs[EL.argmin()]:.4f}, formula {(1/lam)*s**2/(1+s**2):.4f}, best E[dL] {EL.min():+.5f}")
print("6. average step fractions")
for s in [0.1, 0.5, 1, 2, 3]:
    print(f"  s={s}: sign {2*Phi(s)-1:.3f}, rmsprop {s/sqrt(1+s*s):.3f}, best {s*s/(1+s*s):.3f}")
print("7. momentum average m (EMA beta1=0.9) of iid readings: var factor (1-b)/(1+b)")
b = 0.9; print(f"  {(1-b)/(1+b):.4f}, sd factor {sqrt((1-b)/(1+b)):.3f}, equivalent readings {(1+b)/(1-b):.0f}")
rng = np.random.default_rng(0); g = 1 + rng.standard_normal(400000); mm = 0; ms = []
for x in g: mm = b * mm + (1 - b) * x; ms.append(mm)
ms = np.array(ms[1000:]); print(f"  simulated var of m: {ms.var():.4f}")
print("8. RMSProp vs Adam E[dL] (settled, eta=0.1, lam=1, sigma=1; m ~ N(gbar, .0526 sigma^2), no lag)")
k = (1 - b) / (1 + b)
for s in [0.1, 0.5, 1, 2]:
    gb = s; den = sqrt(gb**2 + 1)
    rms = -eta * gb**2 / den + 0.5 * lam * eta**2 * (gb**2 + 1) / den**2
    adam = -eta * gb**2 / den + 0.5 * lam * eta**2 * (gb**2 + k) / den**2
    sign = -eta * gb * (2 * Phi(s) - 1) + 0.5 * lam * eta**2
    print(f"  s={s}: sign {sign:+.4f}, rmsprop {rms:+.4f}, adam {adam:+.4f}")
print("9. batch size: s grows by sqrt(B ratio):", sqrt(1024 / 64))
