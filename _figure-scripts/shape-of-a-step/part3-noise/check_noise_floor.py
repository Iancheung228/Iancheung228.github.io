"""Numbers behind Part 2's best-step derivation and noise-floor remarks.

1) The best multiplier for steps proportional to a noisy reading, c* = gbar^2 / (lam (gbar^2 + sigma^2)),
   checked by brute-force minimisation of the average loss change.
2) Noise floors on one weight, L = 1/2 lam w^2, readings = lam w + N(0, sigma^2), sigma = lam = 1:
   long-run average loss for RMSProp (beta2 = 0.999) and sign descent at eta = 0.1 and 0.01.
   Result when written: eta 0.1 -> RMSProp 0.0256, sign 0.0326; eta 0.01 -> 0.00259, 0.00345.
"""
import numpy as np

rng = np.random.default_rng(0)
lam, sigma, gbar = 1.0, 1.0, 0.5
cs = np.linspace(0, 2, 20001)
change = -cs * gbar**2 + 0.5 * lam * cs**2 * (gbar**2 + sigma**2)
print("c* numeric", cs[np.argmin(change)], "formula", gbar**2 / (lam * (gbar**2 + sigma**2)))


def floor(method, eta, T=200_000):
    w, v, Ls = 1.0, 1.0, []
    for t in range(T):
        g = lam * w + sigma * rng.normal()
        if method == "rmsprop":
            v = 0.999 * v + 0.001 * g * g
            w -= eta * g / np.sqrt(v)
        else:
            w -= eta * np.sign(g)
        if t > T // 2:
            Ls.append(0.5 * lam * w * w)
    return np.mean(Ls)


for eta in (0.1, 0.01):
    print(f"eta {eta}: RMSProp floor {floor('rmsprop', eta):.5f}, sign floor {floor('sign', eta):.5f}")
