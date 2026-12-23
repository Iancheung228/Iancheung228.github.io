import numpy as np
exec(open('sign_descent_sweep.py').read().split("for deg in")[0])
E=np.linspace(0.3,1.2,19); G=np.linspace(0.40,0.70,31)
EE,GG=np.meshgrid(E,G,indexing='ij'); EE=EE.ravel(); GG=GG.ravel()
for kap in (100.0, 10000.0):
    H=np.diag([1.0,kap])
    c=counts(H,EE,GG); ok=(c>0).all(1); med=np.where(ok,np.median(np.where(c>0,c,0),1),np.inf)
    o=np.argsort(med)[:4]; print(kap,[(med[j],round(EE[j],3),round(GG[j],3),c[j].max()) for j in o])
    j=np.argmin(np.abs(EE-0.5)+np.abs(GG-0.5)); print('  halving 0.5/0.5:',med[j],c[j].max())
