import numpy as np
rng=np.random.default_rng(1)
def polar(G,tol=1e-10):
    U,s,Vt=np.linalg.svd(G,full_matrices=False); r=(s>tol*s.max()).sum(); return U[:,:r]@Vt[:r]
def spec(A): return np.linalg.norm(A,2)
print("== Frobenius step singular values prop to sigma")
G=rng.normal(size=(5,3)); s=np.linalg.svd(G,compute_uv=False); d=-G/np.linalg.norm(G); print(np.allclose(np.linalg.svd(d,compute_uv=False),s/np.linalg.norm(G)))
print("== spectral steepest step: -UV^T attains -||G||_*, random feasible never beat it")
for shape,rank in [((5,3),3),((4,4),2),((6,4),1)]:
    G=rng.normal(size=(shape[0],rank))@rng.normal(size=(rank,shape[1]))
    O=-polar(G); val=np.sum(G*O); nuc=np.linalg.svd(G,compute_uv=False).sum()
    best=min(np.sum(G*(X/spec(X))) for X in rng.normal(size=(20000,)+shape))
    U,sv,Vt=np.linalg.svd(G); Up,Vp=U[:,rank:],Vt[rank:].T
    C=rng.normal(size=(Up.shape[1],Vp.shape[1])); C/=spec(C)
    alt=O-Up@C@Vp.T   # another minimizer
    print(shape,"rank",rank,"val",round(val,4),"-nuc",round(-nuc,4),"rand best",round(best,4),
          "| alt minimizer norm",round(spec(alt),4),"val",round(np.sum(G*alt),4),"alt==O?",np.allclose(alt,O))
print("== UV^T = (GG^T)^{-1/2} G")
def msqrt_inv(A,pinv=False):
    lam,Q=np.linalg.eigh(A); inv=np.where(lam>1e-10*lam.max(),lam**-.5,0.0) if pinv else lam**-.5; return Q@np.diag(inv)@Q.T
G=rng.normal(size=(3,5)); print("full row rank:",np.allclose(msqrt_inv(G@G.T)@G,polar(G)))
G=rng.normal(size=(5,3)); print("tall (GG^T singular), G(G^TG)^{-1/2}:",np.allclose(G@msqrt_inv(G.T@G),polar(G)),
  " pinv (GG^T)^{+1/2}G:",np.allclose(msqrt_inv(G@G.T,True)@G,polar(G)))
G=rng.normal(size=(5,2))@rng.normal(size=(2,4)); print("rank-def pinv:",np.allclose(msqrt_inv(G@G.T,True)@G,polar(G)))
print("== diagonal G: polar = entrywise sign"); Gd=np.diag([3.,-0.2,5.]); print(np.allclose(polar(Gd),np.sign(Gd)))
print("== equivariance under W'=R^T W S (Y=XW, x'=xR, outputs y'=yS)")
def orth(n): q,_=np.linalg.qr(rng.normal(size=(n,n))); return q
G=rng.normal(size=(4,3)); R=orth(4); S=orth(3); Gp=R.T@G@S
print("GD:",np.allclose(-Gp,R.T@(-G)@S)," Muon:",np.allclose(polar(Gp),R.T@polar(G)@S),
      " sign:",np.allclose(np.sign(Gp),R.T@np.sign(G)@S))
P=np.eye(4)[[2,0,3,1]]*np.array([1,-1,1,-1])[:,None]; print("sign under signed permutation:",np.allclose(np.sign(P.T@G),P.T@np.sign(G)))
def ns(M,steps=5):
    a,b,c=3.4445,-4.7750,2.0315; X=M/np.linalg.norm(M)
    for _ in range(steps): A=X@X.T; X=a*X+b*A@X+c*A@A@X
    return X
print("Newton-Schulz equivariant:",np.allclose(ns(Gp),R.T@ns(G)@S))
# general rotation of vec(W) in R^{12}: Muon not equivariant
Qbig=orth(12); g2=(Qbig@G.reshape(-1)).reshape(4,3)
print("Muon under generic rotation of entries:",np.allclose(polar(g2).reshape(-1),Qbig@polar(G).reshape(-1)))
print("spectral norm under generic entry rotation:",round(spec(G),4),round(spec((Qbig@G.reshape(-1)).reshape(4,3)),4))
print("== Paper example")
R2=np.array([[.6,-.8],[.8,.6]]); G=np.diag([2.,1]); Gp=R2.T@G; print(Gp, np.sign(Gp), R2@np.sign(Gp), polar(Gp))
print("== convention Y=XW: input along u_i -> output along v_i")
W=rng.normal(size=(4,3)); U,s,Vt=np.linalg.svd(W,full_matrices=False)
x=U[:,0]; print("x W =", np.allclose(x@W, s[0]*Vt[0]), "| W v_1 (column conv) =",np.allclose(W@Vt[0],s[0]*U[:,0]))
print("== matrix analog of P2 Q1: G=A E B, A,B share E's singular bases; Muon halving bisects sigma(E)")
n=4; U=orth(n); V=orth(n); worst=0
for trial in range(200):
    a=10**rng.uniform(-3,3,n); b=10**rng.uniform(-3,3,n); A=U@np.diag(a)@U.T; B=V@np.diag(b)@V.T
    E=U@np.diag(rng.uniform(0,1,n))@V.T
    for t in range(30):
        assert np.linalg.norm(E,2)<=2.0**-t+1e-12
        Gm=A@E@B; E=E-2.0**-(t+1)*polar(Gm,1e-12) if np.linalg.norm(Gm)>0 else E
print("holds for all trials; generic A breaks it?")
A=orth(n)@np.diag([1,100,1,100])@orth(n).T*0+ (lambda Q: Q@np.diag([1,100,3,30])@Q.T)(orth(n))
E=U@np.diag(rng.uniform(0,1,n))@V.T
for t in range(30): E=E-2.0**-(t+1)*polar(A@E)
print("generic A, ||E||_2 after 30:",np.linalg.norm(E,2))
