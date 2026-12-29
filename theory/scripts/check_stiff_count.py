"""27 §27.11: how many stiff directions the capacities have at 40 and 256 nodes: eigenvalues of the curvature with diagonal 1, and of r H in units of kappa0 + w. A few seconds."""
import os, sys
import numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_capacity_groups.py')).read(); exec(src.split("if sys.argv[1] == 'assemble':")[0])
T='/p/tmp/hellmann/esm/theory/'
for f,r,beta in (('curvature_0.bin',2.5e-4,None),('curvature_10.bin',1e-3,4e-5),('curvature_256.bin',2.93e-4,8.36e-4)):
    H,W,c,car,_,cost=load(T+f); q=1/np.sqrt(np.diag(H)); ev=np.linalg.eigvalsh(H*q[:,None]*q[None])[::-1]; k=len(c); print(f, k, 'H, diagonal 1: first', ev[:6].round(1), 'number above 2, 4, 10:', [int((ev>a).sum()) for a in (2,4,10)], 'share of the trace in the first 10, 50: %.2f %.2f'%(ev[:10].sum()/k, ev[:50].sum()/k))
    if beta:
        w=1/(r*beta*cost); s=c+w; A=r*H*s[:,None]*s[None]; e=np.linalg.eigvalsh(A)[::-1]; print('    r H in units of kappa0 + w (1 = as stiff as the own law): first', e[:6].round(0), 'number above 1, 10, 100:', [int((e>a).sum()) for a in (1,10,100)])
