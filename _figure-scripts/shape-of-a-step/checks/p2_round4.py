"""Checks for numbers and claims in Part 2 (round 4)."""
import numpy as np
def rot(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[c,-s],[s,c]])
H=np.diag([1.,100.])
def ang(a,b): return np.degrees(np.arccos(a@b/np.linalg.norm(a)/np.linalg.norm(b)))
print("GD stability eta<0.02:", 2/100, " flat factor 1-eta > 0.98 for eta<0.02:", 1-0.02)
for th in (30,45):
    Ht=rot(th)@H@rot(th).T; D=np.diag(Ht); M=Ht/np.sqrt(np.outer(D,D)); e=np.linalg.eigvalsh(M)
    best=min((lambda E:E[1]/E[0])(np.linalg.eigvalsh(np.diag([1,d**-.5])@Ht@np.diag([1,d**-.5]))) for d in np.logspace(-4,4,40001))
    print(th,"deg Ht=",Ht.round(3).tolist()," kappa_D(diag(H))=",round(e[1]/e[0],3)," best diagonal D:",round(best,3))
print("1/50.5 =",1/50.5," 2/101 =",2/101)
# fig4 point
R=rot(30); w=R@np.array([0.9,0.05]); print("w",w.round(3))
g0=H@w; Ht=R@H@R.T; gt=Ht@w
print("g diag",g0.round(2)," g tilt",gt.round(2))
tw=-w
print("angles: sign diag",round(ang(-np.sign(g0),tw)),"sign tilt",round(ang(-np.sign(gt),tw)),"gd tilt",round(ang(-gt,tw)))
newton=-np.linalg.solve(Ht,gt); print("Newton step",newton.round(3)," Delta_i*g_i:",(newton*gt).round(3))
# GD within 90 deg on random bowls
rng=np.random.default_rng(0); ok=True
for _ in range(10000):
    A=rng.normal(size=(3,3)); Hr=A@A.T+1e-3*np.eye(3); x=rng.normal(size=3); ok&= (-x)@(-Hr@x)>0
print("GD step always within 90 deg of direction to w*:",ok)
# GD equivariance under tilt; sign descent not
g=rng.normal(size=2); print("GD: step(Rg)=R step(g):",np.allclose(-(R@g),R@(-g)),"  sign:",np.allclose(np.sign(R@g),R@np.sign(g)))
P=rot(90); print("sign under 90deg rotation:",np.allclose(np.sign(P@g),P@np.sign(g)))
# GD run on tilted bowl from Rw0 = R * run from w0
w0=np.array([1.,1.]); a=w0.copy(); b=R@w0
for t in range(50): a=a-2/101*H@a; b=b-2/101*Ht@b
print("GD tilted run = rotated run:",np.allclose(b,R@a))
# halving bound
worst=True
for _ in range(2000):
    lam=10**rng.uniform(-3,3,4); x=rng.uniform(-1,1,4)
    for t in range(40):
        worst&=bool(np.all(np.abs(x)<=2.0**-t+1e-15)); x=x-2.0**-(t+1)*np.sign(lam*x)
print("halving bisects |w_i|<=2^-t at any curvatures:",worst)
