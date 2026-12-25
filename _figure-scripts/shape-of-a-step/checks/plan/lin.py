import numpy as np
# linear step: GD vs GD with EMA momentum, same eta, noisy 1-D bowl
def run(b,eta=0.05,sigma=2.0,T=40000,R=400,seed=0):
    rng=np.random.default_rng(seed); w=np.ones(R); m=np.zeros(R); Ls=[]; reach=np.full(R,-1)
    for t in range(T):
        g=w+sigma*rng.normal(size=R); m=b*m+(1-b)*g if b>0 else g; w=w-eta*m
        newly=(reach<0)&(np.abs(w)<0.3); reach[newly]=t+1
        if t>=T//2: Ls.append((0.5*w**2).mean())
    return np.median(reach),np.mean(Ls)
for b in (0,0.9,0.99): print("linear GD, b=",b,run(b))
