import sys, numpy as np
src=open('analyze.py').read().split("rows = {r['id']")[0]
exec(src)
for d in sys.argv[1:]:
    run=here/d; t,phi,apar=load(run)
    Egs=np.array([np.sum(d4(x)[:,comp]**2) for x in phi]); Eg2=np.array([np.sum(d4(x)[:,comp]**2) for x in apar])
    print(d, 'log10 E_gs(phi):', np.round(np.log10(Egs),2).tolist())
    print(d, 'log10 E_gs(Apar):', np.round(np.log10(Eg2),2).tolist())
