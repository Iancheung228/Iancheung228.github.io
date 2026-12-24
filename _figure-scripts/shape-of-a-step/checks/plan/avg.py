import numpy as np
def run(b,sigma,eta,T=4000,R=400,lam=1.0,seed=0,decay=None):
    rng=np.random.default_rng(seed); w=np.ones(R); m=np.zeros(R); reach=np.full(R,-1); Ls=[]
    for t in range(T):
        e=eta if decay is None else eta*decay**t
        g=lam*w+sigma*rng.normal(size=R); m=b*m+(1-b)*g if b>0 else g
        w=w-e*np.sign(m); newly=(reach<0)&(np.abs(w)<0.3); reach[newly]=t+1
        if t>=T//2: Ls.append((0.5*lam*w**2).mean())
    return np.median(np.where(reach<0,T,reach)), np.mean(Ls)
for sigma in (0.0,0.2,2.0,10.0):
  for eta in (0.01,0.001):
    row=[]
    for b in (0.0,0.9,0.99):
        r,L=run(b,sigma,eta,T=20000 if eta==0.001 else 4000); row.append(f"b={b}: reach {r:.0f}, settled {L:.1e}")
    print(f"sigma={sigma} eta={eta} | "+" | ".join(row))
# with decaying eta (eta0=0.05, gamma=0.999)
for b in (0.0,0.9,0.99):
    print("decay",b,run(b,2.0,0.05,T=6000,decay=0.9993))
