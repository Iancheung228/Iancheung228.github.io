import numpy as np
from scipy.optimize import linprog, minimize
rng=np.random.default_rng(1)
def R(d):
    t=np.deg2rad(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
H0=np.diag([1.,100.])
# fig4 point
for d in (0,30):
    H=R(d)@H0@R(d).T; w=np.array([0.754,0.493]); g=H@w; to=-w
    ang=lambda v: np.degrees(np.arccos(v@to/np.linalg.norm(v)/np.linalg.norm(to)))
    print(d,"g",g.round(3),"GD angle",ang(-g).round(1),"sign angle",ang(-np.sign(g)).round(1),
          "newton",(-np.linalg.solve(H,g)).round(3))
# diagonal method kappa at 30,45
for d in (30,45):
    H=R(d)@H0@R(d).T; D=np.diag(1/np.sqrt(np.diag(H))); e=np.linalg.eigvalsh(D@H@D); print("kappa_D",d,e[-1]/e[0])
# GD within 90 deg, random PD
worst=0
for _ in range(20000):
    A=rng.normal(size=(5,5)); H=A@A.T+1e-3*np.eye(5); w=rng.normal(size=5)
    c=(H@w)@w/np.linalg.norm(H@w)/np.linalg.norm(w); worst=max(worst,np.degrees(np.arccos(c)))
print("GD max angle to minimizer (PD):",worst)
# limit form steps
g=rng.normal(size=4)
cons={'type':'ineq','fun':lambda d:1-d@d}
r=minimize(lambda d:g@d,np.zeros(4),constraints=[cons]); print("L2 limit", r.x.round(3),(-g/np.linalg.norm(g)).round(3))
r=linprog(g,bounds=[(-1,1)]*4); print("Linf limit",r.x, -np.sign(g))
# spectral limit: check <G,-UV^T> = -nuclear and random feasible never better
G=rng.normal(size=(3,5)); U,s,Vt=np.linalg.svd(G,full_matrices=False); O=U@Vt
best=np.sum(G*-O); worse=0
for _ in range(20000):
    X=rng.normal(size=(3,5)); X/=np.linalg.norm(X,2); worse=min(worse,np.sum(G*X))
print("spectral: -UV^T value",best,"-nuclear",-s.sum(),"best random",worse)
# UV^T = (GG^T)^{-1/2}G
def isqrt(M):
    e,Q=np.linalg.eigh(M); return Q@np.diag(e**-0.5)@Q.T
print("polar wide",np.abs(isqrt(G@G.T)@G-O).max())
Gt=G.T; U2,s2,V2=np.linalg.svd(Gt,full_matrices=False)
print("tall: eig GG^T",np.linalg.eigvalsh(Gt@Gt.T).round(6)[:3],"-> singular; G(G^TG)^-1/2 err",np.abs(Gt@isqrt(Gt.T@Gt)-U2@V2).max())
# rank deficient: nonunique
Gr=np.outer(rng.normal(size=3),rng.normal(size=3)); U,s,Vt=np.linalg.svd(Gr); O1=U[:,:1]@Vt[:1]; O2=U@Vt
print("rank1: two maximizers values",np.sum(Gr*O1),np.sum(Gr*O2),"norms",np.linalg.norm(O1,2),np.linalg.norm(O2,2))
# storage invariance: x'=xR, W'=R^T W, G'=R^T G
Q,_=np.linalg.qr(rng.normal(size=(3,3))); Gp=Q.T@G
Up,sp,Vtp=np.linalg.svd(Gp,full_matrices=False); print("muon equivariant",np.abs(Q@(Up@Vtp)-O).max())
print("adam/sign equivariant", np.abs(Q@np.sign(Gp)-np.sign(G)).max())
# Y=XW: input along u_i -> output along v_i
W=G; x=U[:,0] if False else np.linalg.svd(W)[0][:,0]; y=x@W; v1=np.linalg.svd(W)[2][0]
print("x=u1: xW parallel v1?",abs(y@v1)/np.linalg.norm(y), "norm",np.linalg.norm(y),"sigma1",np.linalg.svd(W)[1][0])
# vector case
gv=rng.normal(size=(5,1)); U,s,Vt=np.linalg.svd(gv,full_matrices=False); print("vector UV^T==g/|g|",np.abs(U@Vt-gv/np.linalg.norm(gv)).max())
