"""Best geometric schedule for sign descent on L = 1/2 w^T H w, H = R diag(1,100) R^T.
Protocol: 200 random unit-length starts (seed 1, as in sd.py); step t (t = 0,1,...) uses eta0*gamma**t;
count = first t with ||w^(s)|| < 1e-3 for all s >= t up to MAX; schedules failing on any start excluded;
report the schedule minimising the median count. Gradient descent at eta = 2/101 for reference."""
import numpy as np, sys
MAX=3000
D=np.diag([1.0,100.0])
def rot(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s],[s,c]])
rng=np.random.default_rng(1); S=rng.normal(size=(200,2)); S/=np.linalg.norm(S,axis=1,keepdims=True)
E=np.logspace(-2.3,0.3,36); G=1-np.logspace(-3.3,np.log10(0.7),48)
EE,GG=np.meshgrid(E,G,indexing='ij'); EE=EE.ravel(); GG=GG.ravel()
def counts(H, eta0, gam):
    K=len(eta0); w=np.broadcast_to(S,(K,200,2)).copy()
    last_above=np.zeros((K,200),int)  # last t with norm >= 1e-3 (t=0 is the start, norm 1)
    lr=eta0.copy()
    for t in range(1,MAX+1):
        g=w@H.T; w-=lr[:,None,None]*np.sign(g); lr*=gam
        n=np.sqrt((w**2).sum(-1)); last_above[n>=1e-3]=t
    c=last_above+1; c[last_above==MAX]=-1
    return c
for deg in map(float,sys.argv[1:] or [0,30,45]):
    H=rot(np.radians(deg))@D@rot(np.radians(deg)).T
    c=counts(H,EE,GG); ok=(c>0).all(1); med=np.where(ok,np.median(np.where(c>0,c,0),1),np.inf)
    i=np.argmin(med); top=np.argsort(med)[:5]
    # gd
    w=S.copy(); la=np.zeros(200,int)
    for t in range(1,MAX+1):
        w=w-(2/101)*w@H.T; la[np.sqrt((w**2).sum(1))>=1e-3]=t
    print(f"{deg:4.0f}deg: GD median {np.median(la+1):.0f} | best SD median {med[i]:.0f} (worst start {c[i].max()}) at eta0={EE[i]:.3g}, gamma={GG[i]:.4g}; next:",
          [(round(med[j]),round(EE[j],3),round(GG[j],4)) for j in top[1:]], flush=True)
