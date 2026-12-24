import numpy as np
from scipy.stats import norm as N
rng=np.random.default_rng(0)
print("== C1 GD/Newton penalty")
g=rng.normal(size=3); eta=0.3; A=rng.normal(size=(3,3)); H=A@A.T+np.eye(3)
from scipy.optimize import minimize
f=lambda d: g@d+d@d/(2*eta); print(np.allclose(minimize(f,np.zeros(3),tol=1e-12).x,-eta*g,atol=1e-5))
f=lambda d: g@d+0.5*d@H@d; print(np.allclose(minimize(f,np.zeros(3),tol=1e-12).x,-np.linalg.solve(H,g),atol=1e-5))
print("== C2 factors at 2/101")
eta=2/101; print(1-eta, 1-100*eta)
w=np.array([1.,1.]); s=[]
for t in range(6): gg=np.array([1,100])*w; s.append(np.sign(gg)); w=w-eta*gg
print(np.array(s).T)
print("== C3 coordinates")
lam,Q=np.linalg.eigh(H); T=np.diag(lam**.5)@Q.T   # z=Tw
Hz=np.linalg.inv(T).T@H@np.linalg.inv(T); print("Hz=I",np.allclose(Hz,np.eye(3)))
gz=np.linalg.inv(T).T@g; dw=np.linalg.inv(T)@(-1*gz); print("Newton",np.allclose(dw,-np.linalg.solve(H,g)))
D=np.diag(rng.uniform(.5,3,3)); Dh=np.sqrt(D)
dw=np.linalg.inv(Dh)@(-eta*np.linalg.inv(Dh)@g); print("D-norm", np.allclose(dw,-eta*np.linalg.solve(D,g)))
print("== C4 diagonal D cannot round a tilt; per-weight steps are sign-consistent")
def rot(th): c,s=np.cos(th),np.sin(th); return np.array([[c,-s],[s,c]])
R=rot(np.pi/6); Ht=R@np.diag([1,100])@R.T; print("Ht",Ht.round(3))
best=1e9
for d2 in np.logspace(-3,3,20001):
    M=np.diag([1,d2**-.5])@Ht@np.diag([1,d2**-.5]); e=np.linalg.eigvalsh(M); best=min(best,e[1]/e[0])
Dj=np.diag(1/np.sqrt(np.diag(Ht))); e=np.linalg.eigvalsh(Dj@Ht@Dj)
print("min kappa_D over diagonal D:",best,"Jacobi:",e[1]/e[0])
w=np.array([0.754,0.493]); gt=Ht@w; newton=-w; print("tilted g",gt.round(3),"newton*g",newton*gt)
# random sign-invariant norms: ||x|| = max_k ||W_k |x| ||_p style (absolute, monotone): steepest dir via sampling
viol=0
for trial in range(200):
    P=np.abs(rng.normal(size=(4,2)))+.05
    nrm=lambda d: np.linalg.norm(P@np.abs(d),ord=rng.choice([1,2,np.inf]) if False else 3)
    gg=rng.normal(size=2); th=np.linspace(0,2*np.pi,20000,endpoint=False)
    U=np.stack([np.cos(th),np.sin(th)],1); U=U/np.array([nrm(u) for u in U])[:,None]
    d=U[np.argmin(U@gg)]
    if np.any(d*gg>1e-6): viol+=1
print("sign-consistency violations:",viol)
print("== C5 single rotations preserving max norm")
x=rng.normal(size=2); print(np.abs(x).max(), np.abs(rot(np.pi/2)@x).max(), "| 30deg:",np.abs(rot(np.pi/6)@x).max())
print("== C6 halving sign descent")
worst=0
for trial in range(2000):
    lamv=10**rng.uniform(-3,3,5); w=rng.uniform(-1,1,5)
    for t in range(40):
        assert np.all(np.abs(w)<=2.0**-t+1e-15),(t)
        w=w-2.0**-(t+1)*np.sign(lamv*w)
print("bound |w_t|<=2^-t holds with eta_t=2^-(t+1)")
w=np.array([1.0]);  # eta_0=1 indexing
w2=w-1*np.sign(w); print("eta0=1 from w=1 ->",w2, "(then bound shifts)")
print("== C7 Part 3")
eta,lam,sig=0.1,1,1
for s in [2,1,.5,.25,.1]:
    gain=eta*s*sig*(2*N.cdf(s)-1); print(s,round(gain,4),0.5*lam*eta**2,round(-gain+0.5*lam*eta**2,4))
from scipy.optimize import brentq
s0=brentq(lambda s: s*(2*N.cdf(s)-1)-lam*eta/(2*sig),1e-6,5); print("threshold",s0,"approx sqrt(.627*.1)",np.sqrt(np.pi/4*0.1))
# c* by simulation
gb,sg=0.7,1.3; gs=gb+sg*rng.normal(size=2_000_000); cs=np.linspace(0,1,2001)
EL=[np.mean(-c*gs*gb+0.5*lam*c**2*gs**2) for c in cs[::20]]
print("c* sim",cs[::20][np.argmin(EL)],"formula",(gb**2/(gb**2+sg**2))/lam)
# P(right sign | |g|=a) increasing in a
for a in [0.1,1,3]: p=N.pdf(a-gb,scale=sg)/(N.pdf(a-gb,scale=sg)+N.pdf(-a-gb,scale=sg)); print("P(right|a)",a,round(p,3))
s=np.linspace(0.01,1,1000); cR=eta/np.sqrt(s**2+1); cst=s**2/(1+s**2); print("cRMS>c* below",s[np.where(cR<cst)[0][0]])
# EMA momentum stability on quadratic, frozen preconditioner
def stable(eta,lam,b):
    A=np.array([[b,(1-b)*lam],[-eta*b,1-eta*(1-b)*lam]]) # state (m,x): m'=b m+(1-b)lam x ; x'=x-eta m'
    return np.max(np.abs(np.linalg.eigvals(A)))<1
for b in [0,0.9]:
    lim=max(e for e in np.linspace(0.01,60,60000) if stable(e,1,b)); print("beta1",b,"max eta*lam",round(lim,3),"theory",2*(1+b)/(1-b))
