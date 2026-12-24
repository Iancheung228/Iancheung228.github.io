import numpy as np
rng=np.random.default_rng(1)
def orth(n): q,_=np.linalg.qr(rng.normal(size=(n,n))); return q
def polar(G,tol=1e-13):
    U,s,Vt=np.linalg.svd(G); r=(s>tol).sum(); return U[:,:r]@Vt[:r]
n=4; U=orth(n); V=orth(n); fails=0
for trial in range(300):
    a=10**rng.uniform(-0.3,0.3,n); b=10**rng.uniform(-0.3,0.3,n); A=U@np.diag(a)@U.T; B=V@np.diag(b)@V.T
    E=U@np.diag(rng.uniform(0.01,1,n))@V.T
    for t in range(12):
        if np.linalg.norm(E,2)>2.0**-t+1e-9: fails+=1;print(t,np.linalg.norm(E,2));break
        E=E-2.0**-(t+1)*polar(A@E@B)
print("aligned A,B: fails",fails)
Q=orth(n); A=Q@np.diag([1,100,3,30])@Q.T
E=U@np.diag(rng.uniform(0,1,n))@V.T
for t in range(12): E=E-2.0**-(t+1)*polar(A@E)
print("generic A: ||E||_2 after 12 halvings",np.linalg.norm(E,2), "bound",2**-12)
