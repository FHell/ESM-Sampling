# 31 par. 31.42, Theorems 101 and 102 on small networks, whole-number flows, random log-concave weights, exact.
#   python theory/scripts/check_paths.py SEED NODES BOX SECONDS STEEP     used: 1 3 2 45 1; 2 3 3 45 .5; 3 4 1 45 1; 4 4 1 45 2.5
# (1) more injection at node k: can all outflows at k be coupled so that none falls? (max flow between the two laws) (2) is the mean response of all flows a mixture of simple paths k -> ground?
import sys, numpy as np, time, itertools
from scipy.optimize import linprog, nnls
rng=np.random.default_rng(int(sys.argv[1])); n=int(sys.argv[2]); B=int(sys.argv[3]); secs=float(sys.argv[4]); steep=float(sys.argv[5]); G=n
Eall=[(a,b) for a in range(n) for b in range(a+1,n)]+[(a,G) for a in range(n)]; f=np.arange(-B,B+1)
def weight():
    lo,hi=np.sort(rng.integers(-B,B+1,2)); hi=max(hi,lo+1) if lo<B else hi
    s=np.sort(rng.normal(0,steep,2*B))[::-1]; w=np.concatenate([[0],np.cumsum(s)]); w-=w.max(); w=np.exp(w); w[(f<lo)|(f>hi)]=0; return w
def paths(E,k):
    adj={}; out=[]
    for q,(a,b) in enumerate(E): adj.setdefault(a,[]).append((b,q,1)); adj.setdefault(b,[]).append((a,q,-1))
    def go(a,seen,c):
        if a==G: out.append(c); return
        for b,q,sg in adj.get(a,[]):
            if b not in seen: d=list(c); d[q]=sg; go(b,seen|{b},d)
    go(k,{k},[0]*len(E)); return np.array(out,float)
t=time.time(); c1=c2=0; w1=0; w2=0; circ=0
while time.time()-t<secs:
    E=[e for e in Eall if rng.random()<.9]; m=len(E); W=[weight() for _ in E]
    sup=[f[w>0] for w in W]
    if np.prod([len(s) for s in sup])>3e5: continue
    g=np.array(np.meshgrid(*sup,indexing='ij')).reshape(m,-1); p=np.ones(g.shape[1])
    for q in range(m): p*=W[q][g[q]+B]
    out=np.zeros((n,g.shape[1]),int)          # injection at each node = net outflow
    for q,(a,b) in enumerate(E):
        out[a]+=g[q]
        if b<n: out[b]-=g[q]
    key=np.zeros(g.shape[1],int); base=2*(n+1)*B+1
    for a in range(n): key=key*base+out[a]+(n+1)*B
    order=np.argsort(key); ks,st=np.unique(key[order],return_index=True); st=np.append(st,len(key)); pos={v:i for i,v in enumerate(ks)}
    big=[i for i in range(len(ks)) if st[i+1]-st[i]>=3]
    if not big: continue
    for i in rng.choice(big,min(6,len(big)),replace=False):
        k=rng.integers(n); j=pos.get(ks[i]+base**(n-1-k))
        if j is None: continue
        I=order[st[i]:st[i+1]]; J=order[st[j]:st[j+1]]; pi=p[I]/p[I].sum(); pj=p[J]/p[J].sum()
        d=g[:,J]@pj-g[:,I]@pi; P=paths(E,k)
        if len(P)==0: continue
        A=np.vstack([P.T,100*np.ones(len(P))]); r=nnls(A,np.append(d,100))[1]; c2+=1; w2=max(w2,r)
        ek=[(q,1 if E[q][0]==k else -1) for q in range(m) if k in E[q]]
        def law(I,pi):
            L={}
            for x,y in zip(I,pi): v=tuple(sg*g[q,x] for q,sg in ek); L[v]=L.get(v,0)+y
            return L
        La,Lb=law(I,pi),law(J,pj); a=list(La); b=list(Lb); pr=[(x,y) for x in range(len(a)) for y in range(len(b)) if all(u<=v for u,v in zip(a[x],b[y]))]
        if len(pr)>4000: continue
        R=np.zeros((len(a)+len(b),len(pr)))
        for z,(x,y) in enumerate(pr): R[x,z]=1; R[len(a)+y,z]=1
        if not pr: w1=1; c1+=1; continue
        s=linprog(-np.ones(len(pr)),A_ub=R,b_ub=np.array(list(La.values())+list(Lb.values())),method='highs'); c1+=1; w1=max(w1,1+s.fun)
print(f"{n} nodes B={B} steep {steep}: (1) {c1} pairs of laws, largest mass that cannot be coupled upwards {w1:.1e}; (2) {c2} responses, largest distance from the mixtures of simple paths {w2:.1e}")
