import numpy as np
exec(open('sign_descent_sweep.py').read().split("for deg in")[0])
E=np.logspace(-1.5,0.7,30); G=np.linspace(0.970,0.990,41)
EE,GG=np.meshgrid(E,G,indexing='ij'); EE=EE.ravel(); GG=GG.ravel()
H=rot(np.radians(30))@D@rot(np.radians(30)).T
c=counts(H,EE,GG); ok=(c>0).all(1); med=np.where(ok,np.median(np.where(c>0,c,0),1),np.inf)
o=np.argsort(med)[:6]; print([(med[j],round(EE[j],3),round(GG[j],4),c[j].max()) for j in o])
