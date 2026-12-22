"""Stationary loss on one noisy weight: L = 0.5*lam*w^2, readings g = lam*w + sigma*N(0,1).
Sign descent, RMSProp (v settled), Adam (m EMA beta1=0.9, v settled), same eta. Many parallel runs."""
import numpy as np
rng = np.random.default_rng(0)
lam, sigma, R, K = 1.0, 1.0, 20000, 6000
for eta in [0.1, 0.03, 0.01]:
    out = {}
    for name in ["sign", "rmsprop", "adam"]:
        w = np.full(R, 1.0); m = np.zeros(R); v = np.full(R, sigma**2 + 1.0)
        acc = []; 
        for k in range(K):
            g = lam * w + sigma * rng.standard_normal(R)
            v = 0.999 * v + 0.001 * g * g
            if name == "sign": w = w - eta * np.sign(g)
            elif name == "rmsprop": w = w - eta * g / np.sqrt(v)
            else:
                m = 0.9 * m + 0.1 * g; w = w - eta * m / np.sqrt(v)
            if k > K // 2: acc.append(np.mean(0.5 * lam * w * w))
        out[name] = np.mean(acc)
    print(f"eta={eta}: " + ", ".join(f"{n} {x:.5f}" for n, x in out.items()),
          f"| rms vs sign {1-out['rmsprop']/out['sign']:.0%} lower, adam vs rms {1-out['adam']/out['rmsprop']:.0%} lower")
