import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(2)
# frozen-preconditioner Adam: m<-b m+(1-b)g; w<-w-eta P^{-1} m ; g=Hw
def stable(eta,b,H,P,T=4000):
    w=rng.normal(size=H.shape[0]); m=np.zeros_like(w)
    for _ in range(T):
        g=H@w; m=b*m+(1-b)*g; w=w-eta*np.linalg.solve(P,m)
        if np.linalg.norm(w)>1e8: return False
    return np.linalg.norm(w)<1
A=rng.normal(size=(3,3)); H=A@A.T+0.1*np.eye(3); P=np.diag(rng.uniform(0.5,2,3))
lm=max(np.linalg.eigvals(np.linalg.solve(P,H)).real)
for b in (0.0,0.9,0.5):
    edge=2*(1+b)/(1-b)/lm
    print(b,"edge",edge, stable(0.98*edge,b,H,P), stable(1.02*edge,b,H,P))
# P3 beat 2: expected loss change of sign step, 1-D bowl lam, gbar=lam*w
lam,eta,sig=1.0,0.05,1.0
for s in (2,0.5,0.1,0.02):
    gb=s*sig; w=gb/lam
    exact=-eta*gb*(2*norm.cdf(s)-1)+0.5*lam*eta**2
    g=gb+sig*rng.normal(size=400000); mc=np.mean(0.5*lam*(w-eta*np.sign(g))**2-0.5*lam*w**2)
    print("s",s,"formula",exact,"MC",mc)
# beat 3: best c in w - c g
gb,sig=0.5,1.0;w=gb/lam; g=gb+sig*rng.normal(size=400000)
cs=np.linspace(0,1.5,301); L=[np.mean(0.5*lam*(w-c*g)**2) for c in cs]
print("best c",cs[np.argmin(L)],"pred",(1/lam)*s**2/(1+s**2) if False else (1/lam)*0.25/1.25)
