# Lemma 114 (theory/33 par. 33.6): what round-off costs when the residual of a chain of levels is carried as one number per level, or as own part and flows. Small chains, reference with 60 digits.
import numpy as np
from decimal import Decimal as D, getcontext
getcontext().prec=60; rng=np.random.default_rng(3); T=48; eps=2.0**-53; dec=lambda v:D(float(v))
def energy(K,g,r):      # r' S^-1 r, S = diag(g) + ties, 60 digits
    A=[[D(0)]*T for _ in range(T)]
    for t in range(T):
        u=(t+1)%T; k=dec(K[t]); A[t][t]+=k+dec(g[t]); A[u][u]+=k; A[t][u]-=k; A[u][t]-=k
    x=list(r)
    for i in range(T):
        for j in range(i+1,T):
            if A[j][i]!=0:
                f=A[j][i]/A[i][i]; x[j]-=f*x[i]
                for l in range(i,T): A[j][l]-=f*A[i][l]
    for i in reversed(range(T)): x[i]=(x[i]-sum(A[i][l]*x[l] for l in range(i+1,T)))/A[i][i]
    return float(sum(a*b for a,b in zip(x,r)))
for Kmax in (1e4,1e8,1e13):
    out=[]
    for rep in range(3):
        K=np.where(rng.random(T)<.6,Kmax,1.0)*rng.uniform(.5,2,T); K[-1]=1.0; g=1e-6*rng.uniform(.5,2,T); nx=(np.arange(T)+1)%T; pv=np.arange(T)-1
        h=np.sqrt(K)*rng.normal(size=T); own=np.sqrt(g)*rng.normal(size=T); b=own+h-h[pv]; H=[dec(v) for v in h]; G=[dec(v) for v in own]; E=sum(h*h/K)+sum(own**2/g); gg,hh=own.copy(),h.copy(); s=1.0
        for k in range(60):
            s*=.8; d=rng.normal(size=T)/np.sqrt(K); y=-np.concatenate([[0],np.cumsum(d[:-1])])*s+rng.normal()*300*s
            d=y-y[nx]; hp=K*d; Sp=g*y+hp-hp[pv]; b=b-Sp; gg=gg-g*y; hh=hh-hp
            for t in range(T): H[t]-=dec(K[t])*(dec(y[t])-dec(y[nx[t]])); G[t]-=dec(g[t])*dec(y[t])
        B=[G[t]+H[t]-H[t-1] for t in range(T)]
        out.append((energy(K,g,[dec(b[t])-B[t] for t in range(T)])/E/eps**2, energy(K,g,[dec(gg[t])+dec(hh[t])-dec(hh[t-1])-B[t] for t in range(T)])/E/eps**2))
    a=np.array(out); print("K %.0e, K/sum g %.0e: error energy / (eps^2 E): b carried %.1e, own part and flows %.1e"%(Kmax,Kmax/g.sum(),np.median(a[:,0]),np.median(a[:,1])),flush=True)
