# 31 par. 31.42: how all flows of a network move on average when one more unit enters at a node: does an edge move by more than 1, are there circles?
#   python theory/scripts/check_journey.py SEED NODES BOX SECONDS STEEP            used: 1 3 2 40 1; 2 3 3 40 .5; 4 4 1 40 1
import sys, numpy as np, time
rng=np.random.default_rng(int(sys.argv[1])); n=int(sys.argv[2]); B=int(sys.argv[3]); secs=float(sys.argv[4]); steep=float(sys.argv[5])
G=n # ground index
E=[(a,b) for a in range(n) for b in range(a+1,n)]+[(G,a) for a in range(n)]
t=time.time(); cnt=0; mx=0; cyc=0; worst=0; neg=9; ex=None; tot=0; sh=0
f=np.arange(-B,B+1)
def weight():
    lo,hi=np.sort(rng.integers(-B,B+1,2)); hi=max(hi,lo+1) if lo<B else hi
    s=np.sort(rng.normal(0,steep,2*B))[::-1]; w=np.concatenate([[0],np.cumsum(s)]); w-=w.max(); w=np.exp(w)
    w[(f<lo)|(f>hi)]=0; return w/w.sum()
K=2*n*B+2*B+5
if K**n>3e6: K=int(3e6**(1/n))//2*2+1
fr=np.meshgrid(*[np.arange(K)]*n,indexing='ij')
def hat(w,e):  # transform over injections at nodes 0..n-1
    d=(-fr[e[0]] if e[0]<n else 0)+fr[e[1]]   # flow e[0]->e[1]: divergence +1 at arrival counted as injection? use sum over f w exp(-2 pi i f d/K)
    x=np.exp(-2j*np.pi*np.arange(K)/K); tab=sum(w[q]*x**(int(f[q])) for q in range(2*B+1)); tab1=sum(w[q]*f[q]*x**(int(f[q])) for q in range(2*B+1))
    return tab[d%K],tab1[d%K]
while time.time()-t<secs:
    use=[e for e in E if rng.random()<.85]; W={e:weight() for e in use}
    H={e:hat(W[e],e) for e in use}; P=1.
    for e in use: P=P*H[e][0]
    if np.ndim(P)<n: continue
    M=np.fft.ifftn(P).real; ok=M>1e-6*M.max()
    pts=np.argwhere(ok); pts=pts[rng.integers(0,len(pts),6)]; 
    F={}
    for e in use:
        Q=H[e][1]
        for g in use:
            if g!=e: Q=Q*H[g][0]
        F[e]=np.fft.ifftn(Q).real
    # M[v]: net arrival v_a at node a (arrivals minus departures). One unit more LEAVING the network at k and coming from ground = v_k+1
    for v in pts:
        for k in range(n):
            u=v.copy(); u[k]=(u[k]+1)%K
            if not ok[tuple(u)]: continue
            d={e:F[e][tuple(u)]/M[tuple(u)]-F[e][tuple(v)]/M[tuple(v)] for e in use}
            cnt+=1; m=max(abs(x) for x in d.values()); mx=max(mx,m); neg=min(neg,min([d[e] for e in use if e[0]==G]+[9]))
            # largest circulation contained in d: cycles in the graph of edges with |d|>tol
            tol=1e-6; adj={}
            for e,x in d.items():
                if abs(x)>tol: a,b=e if x>0 else e[::-1]; adj.setdefault(a,[]).append((b,abs(x)))
            best=0
            def dfs(s0,a,seen,w):
                global best
                for b,x in adj.get(a,[]):
                    if b==s0: best=max(best,min(w,x))
                    elif b not in seen and b>s0: dfs(s0,b,seen|{b},min(w,x))
            for s0 in list(adj): dfs(s0,s0,{s0},9)
            if best>0: cyc+=1
            if best>worst: worst=best; ex=({('%d-%d'%e):round(x,3) for e,x in d.items()},k)
            sh=max(sh,sum(abs(x) for x in d.values()))
print(f"n={n} B={B} steep {steep}: {cnt} responses; largest |change| of one edge {mx:.6f}; smallest change of a resource {neg:.1e}; with a circle {cyc}, largest circle {worst:.2e}; largest total {sh:.2f}")
if worst>1e-6: print("  ",ex)
