# Which directions of the capacities are stiff, from forces and positions of two runs (theory/27 par. 27.10): best case (in sample) of own spreads as widths plus m directions with their own width.
#   python -I check_stiff_directions.py DIR      DIR written by extract_capacity_record.jl
import numpy as np, sys
D=sys.argv[1]; tab=[l.split() for l in open(D+"/caps.txt")]; car=np.array([t[0] for t in tab]); node=np.array([int(t[1]) for t in tab]); cost,K=(np.array([float(t[j]) for t in tab]) for j in (4,5)); rb=float(tab[0][6]); n=len(tab); r=1e-3
rd=lambda s,f: np.fromfile(f"{D}/{s}_{f}.f64").reshape(-1,n); w=1/(rb*cost); cs=[str(c) for c in np.unique(car)]
def coord(nm,k):
    if nm=="log": return np.log(k),k,np.ones_like(k)
    x=k/w; z=w*(x+np.log1p(-np.exp(-x))); g=1-np.exp(-x); return z,g,(1-g)/w
sh=lambda v: {c:round(float((v[car==c]**2).sum()/(v**2).sum()),2) for c in cs if (v[car==c]**2).sum()/(v**2).sum()>.1}
for nm in ("log","mixed"):
    P=[];T=[];N=[]
    for s in ("E68","big"):
        k=rd(s,"kap"); z,g,j=coord(nm,k); f=g*(r*rd(s,"s")-rb*K)+j; P.append(z[167:]); T.append(f[167:]); N.append(((rd(s,"noise")*g*r)**2/3)[167:])
    C=np.cov(np.concatenate(P).T); F=np.concatenate(T); I=F.T@F/len(F)-np.diag(np.concatenate(N).mean(0)); sp=np.sqrt(np.diag(C)); fs=np.sqrt(np.diag(I)); pr=sp*fs
    print(f"== {nm}: single capacities, spread x spread of force by carrier (median, largest):",{c:(round(float(np.median(pr[car==c])),1),round(float(pr[car==c].max()),1)) for c in cs})
    Q=I*np.outer(sp,sp); W,V=np.linalg.eigh((Q+Q.T)/2); W=W[::-1];V=V[:,::-1]; R=C/np.outer(sp,sp); a,U=np.linalg.eigh(R); a=a[::-1];U=U[:,::-1]
    print("  own spreads as widths: principal frequencies",np.round(np.sqrt(W[:14]),1)); 
    for i in range(6): print("     stiff",i,round(float(W[i]**.5),1),sh(V[:,i]),"sign sum %.2f"%(V[:,i].sum()/np.abs(V[:,i]).sum()),"| spread of position along it %.2f"%(V[:,i]@R@V[:,i])**.5,"  soft",i,round(float(a[i]**.5),1),sh(U[:,i]))
    for m in (0,1,2,3,6,12,25,50):
        l=np.array([max(np.sqrt(W[i])/np.sqrt(V[:,i]@R@V[:,i]),1)-1 for i in range(m)]) if m else np.zeros(0); A=np.eye(n)+(V[:,:m]*l)@V[:,:m].T; L=np.linalg.cholesky(A); p=np.sqrt(np.linalg.eigvalsh(L.T@R@L)[-1]); X=np.linalg.solve(L,np.linalg.solve(L,Q).T); q=np.sqrt(np.linalg.eigvalsh((X+X.T)/2)[-1]); print(f"  spreads + {m:2d} stiff directions (in sample): softest {p:.1f} x steepest {q:.1f} = {p*q:.0f}")
