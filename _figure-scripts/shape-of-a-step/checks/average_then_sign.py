"""Does averaging before taking the sign help? Noisy 1-D bowl L = 1/2 lam w^2, reading g = lam w + sigma*xi.
Compare sign descent on the current reading, sign(g), with sign of a running average, sign(m), m <- b m + (1-b) g.
Fixed learning rate eta. Measures: fraction of right-sign steps while far from w* (|w| > 0.3), steps to first reach |w| < 0.3,
and settled loss (mean of L over the last half of a long run)."""
import numpy as np
rng=np.random.default_rng(0)
lam, sigma, eta, T, R = 1.0, 2.0, 0.01, 4000, 400
for b in (0.0, 0.9, 0.99):
    w=np.ones(R); m=np.zeros(R); right=[]; reach=np.full(R,-1); Ls=[]
    for t in range(T):
        g=lam*w+sigma*rng.normal(size=R)
        m=b*m+(1-b)*g if b>0 else g
        s=np.sign(m)
        far=np.abs(w)>0.3
        right.append(((s==np.sign(w))[far]).mean() if far.any() else np.nan)
        w=w-eta*s
        newly=(reach<0)&(np.abs(w)<0.3); reach[newly]=t+1
        if t>=T//2: Ls.append((0.5*lam*w**2).mean())
    print(f"beta={b}: right-sign fraction while far {np.nanmean(right[:60]):.2f} (first 60 steps), "
          f"median steps to |w|<0.3: {np.median(reach):.0f}, settled loss {np.mean(Ls):.2e}")
print("signal-to-noise of the reading at w=1: s =", lam*1/sigma)
