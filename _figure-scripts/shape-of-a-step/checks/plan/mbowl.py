import numpy as np
# matrix bowl L=1/2||X(W-W*)||^2 -> G = S (W-W*), S = input covariance; rotate inputs: S->Q^T S Q, W->Q^T W
rng=np.random.default_rng(0); n=8
S0=np.diag(np.logspace(0,2,n)); E0=rng.normal(size=(n,n))/np.sqrt(n)
def polar(G): U,s,Vt=np.linalg.svd(G); return U@Vt
def run(method,S,E,eta0,gam,T=400):
    E=E.copy(); m=np.zeros_like(E)
    for t in range(T):
        G=S@E; eta=eta0*gam**t
        if method=='gd': d=G
        elif method=='sign': d=np.sign(G)
        elif method=='muon': d=polar(G)
        E=E-eta*d
    return 0.5*np.trace(E.T@S@E)
Q,_=np.linalg.qr(rng.normal(size=(n,n)))
for meth,eta0,gam in (('gd',2/101,1.0),('sign',0.2,0.98),('muon',0.5,0.98)):
    a=run(meth,S0,E0,eta0,gam); b=run(meth,Q.T@S0@Q,Q.T@E0,eta0,gam)
    print(meth,"aligned inputs loss",f"{a:.2e}","rotated inputs loss",f"{b:.2e}")
