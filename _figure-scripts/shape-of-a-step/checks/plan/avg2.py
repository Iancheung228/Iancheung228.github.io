import numpy as np
def settled(b,sigma,eta,T,R=400,lam=1.0,seed=0):
    rng=np.random.default_rng(seed); w=np.zeros(R); m=np.zeros(R); Ls=[]
    for t in range(T):
        g=lam*w+sigma*rng.normal(size=R); m=b*m+(1-b)*g if b>0 else g
        w=w-eta*np.sign(m)
        if t>=T//2: Ls.append((0.5*lam*w**2).mean())
    return np.mean(Ls)
for sigma,eta in ((10,0.001),(10,0.0003),(100,0.001),(2,0.01)):
    print(sigma,eta,[f"{settled(b,sigma,eta,T=60000):.2e}" for b in (0.0,0.9,0.99)])
