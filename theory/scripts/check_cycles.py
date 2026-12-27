# 31 par. 31.42: is the covariance of all flows of a network a sum over its simple cycles, kappa_C chi_C chi_C', with kappa_C >= 0 (Conjecture C)?
# Whole-number flows, random log-concave weights, exact moments, non-negative least squares.
#   python theory/scripts/check_cycles.py SEED NODES BOX SECONDS STEEP DENSITY     used: 1 3 1 50 1 1; 2 3 2 50 1 1; 3 4 1 55 1 1; 4 4 1 55 2 .8
import sys, numpy as np, time
from scipy.optimize import nnls
rng=np.random.default_rng(int(sys.argv[1])); n=int(sys.argv[2]); B=int(sys.argv[3]); secs=float(sys.argv[4]); steep=float(sys.argv[5]); dens=float(sys.argv[6])
G=n; Eall=[(a,b) for a in range(n+1) for b in range(a+1,n+1)]; f=np.arange(-B,B+1)
def cycles(E):
    adj={}; 
    for q,(a,b) in enumerate(E): adj.setdefault(a,[]).append((b,q,1)); adj.setdefault(b,[]).append((a,q,-1))
    out=[]
    def go(s,a,seen,chi):
        for b,q,sg in adj.get(a,[]):
            if chi[q]: continue
            c=list(chi); c[q]=sg
            if b==s and sum(map(abs,c))>=3: out.append(c)
            elif b not in seen and b>s: go(s,b,seen|{b},c)
    for s in range(n+1): go(s,s,{s},[0]*len(E))
    u={}
    for c in out:
        k=tuple(c); 
        if tuple(-x for x in k) not in u: u[k]=1
    return np.array(list(u))
def weight():
    lo,hi=np.sort(rng.integers(-B,B+1,2)); hi=max(hi,lo+1) if lo<B else hi
    s=np.sort(rng.normal(0,steep,2*B))[::-1]; w=np.concatenate([[0],np.cumsum(s)]); w-=w.max(); w=np.exp(w); w[(f<lo)|(f>hi)]=0; return w
K=2*(n+1)*B+3
if K**n>1.5e6: K=int(1.5e6**(1/n))//2*2+1
fr=np.meshgrid(*[np.arange(K)]*n,indexing='ij'); x=np.exp(-2j*np.pi*np.arange(K)/K)
cnt=0; worst=0; bad=0; t=time.time(); ex=None
while time.time()-t<secs:
    E=[e for e in Eall if rng.random()<dens]; C=cycles(E)
    if len(C)<1: continue
    m=len(E); tabs=[]
    for a,b in E:
        w=weight(); d=((fr[b] if b<n else 0)-fr[a])%K
        tabs.append([sum(w[q]*f[q]**p*x**int(f[q]) for q in range(2*B+1))[d] for p in range(3)])
    pre=[1.]; 
    for q in range(m): pre.append(pre[-1]*tabs[q][0])
    # moments at a few injections: need products with one or two factors replaced
    P=pre[-1]; M=np.fft.ifftn(P*np.ones((K,)*n)).real; ok=np.argwhere(M>1e-5*M.max()); pts=ok[rng.integers(0,len(ok),4)]
    # evaluate only at chosen points by direct inverse sums
    ph=[np.exp(2j*np.pi*sum(fr[k]*int(p[k]) for k in range(n))/K)/K**n for p in pts]
    den=[(P*h).sum().real for h in ph]
    logsafe=np.array([np.abs(tb[0]).min() for tb in tabs]).min()
    m1=np.zeros((len(pts),m)); m2=np.zeros((len(pts),m,m))
    for a in range(m):
        Pa=1.
        for q in range(m):
            if q!=a: Pa=Pa*tabs[q][0]
        for h,(hh) in enumerate(ph): m1[h,a]=(Pa*tabs[a][1]*hh).sum().real/den[h]; m2[h,a,a]=(Pa*tabs[a][2]*hh).sum().real/den[h]
        for b in range(a+1,m):
            Q=tabs[a][1]*tabs[b][1]
            for q in range(m):
                if q!=a and q!=b: Q=Q*tabs[q][0]
            for h,hh in enumerate(ph): m2[h,a,b]=m2[h,b,a]=(Q*hh).sum().real/den[h]
    iu=np.triu_indices(m); A=np.array([np.outer(c,c)[iu] for c in C]).T.astype(float)
    for h in range(len(pts)):
        S=m2[h]-np.outer(m1[h],m1[h]); tr=np.trace(S)
        if tr<1e-6: continue
        kap,res=nnls(A,S[iu]/tr); cnt+=1
        if res>1e-6: bad+=1
        if res>worst: worst=res; ex=(E,np.round(S,4).tolist())
print(f"{n} nodes + ground, B={B}, steep {steep}, density {dens}: {cnt} laws, not a sum of cycles in {bad}, largest residual {worst:.2e} (trace 1)")
