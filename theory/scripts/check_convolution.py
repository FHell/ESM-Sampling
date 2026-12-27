# 31 par. 31.41, Theorem 99: functions of two variables that satisfy the three rhombus inequalities (log f concave across every rhombus of the
# triangular lattice) keep them under convolution.
#   python theory/scripts/check_convolution.py search SEED SECONDS SIZE    looks for a violation: random starts, then uphill by linear programmes; used: 1 50 1; 2 50 2; 3 50 3
#   python theory/scripts/check_convolution.py steps SEED                  every step of the proof on random even potentials, three grids, 5 s
import sys, numpy as np, time
A_ = sys.argv[1:]
if A_[0] == 'search':
    from scipy.optimize import linprog
    from scipy.signal import convolve2d
    rng=np.random.default_rng(int(A_[1])); secs=float(A_[2]); Lmax=int(A_[3])
    R=[((1,1),(0,0),(1,0),(0,1)),((2,-1),(0,0),(1,0),(1,-1)),((-1,2),(0,0),(0,1),(-1,1))]
    def dom():
        while 1:
            a,b=rng.integers(1,Lmax+1,2); lo,hi=sorted(rng.integers(0,a+b+1,2)); P=[(x,y) for x in range(a+1) for y in range(b+1) if lo<=x+y<=hi]
            if len(P)>=3: return P,(a+1,b+1)
    def cons(P):
        ix={p:i for i,p in enumerate(P)}; A=[]
        for p in P:
            for r in R:
                q=[(p[0]+d[0],p[1]+d[1]) for d in r]
                if q[0] in ix and q[1] in ix:
                    # hexagon-type domains contain the short diagonal then
                    row=np.zeros(len(P)); row[ix[q[0]]]+=1; row[ix[q[1]]]+=1; row[ix[q[2]]]-=1; row[ix[q[3]]]-=1; A.append(row)
        for p in P:
            for d in ((1,0),(0,1),(1,-1)):
                q=(p[0]+d[0],p[1]+d[1]); r=(p[0]-d[0],p[1]-d[1])
                if q in ix and r in ix:
                    row=np.zeros(len(P)); row[ix[q]]+=1; row[ix[r]]+=1; row[ix[p]]-=2; A.append(row)
        return np.array(A).reshape(-1,len(P))
    def arr(P,s,v):
        M=np.zeros(s); 
        for p,x in zip(P,v): M[p]=np.exp(x)
        return M
    def worst(H):
        b=(-9,None)
        n,m=H.shape
        for k,r in enumerate(R):
            for x in range(n):
                for y in range(m):
                    q=[(x+d[0],y+d[1]) for d in r]
                    if all(0<=u<n and 0<=w<m for u,w in q):
                        v=[H[t] for t in q]
                        if min(v)>0:
                            g=np.log(v[0]*v[1]/(v[2]*v[3]))
                            if g>b[0]: b=(g,(k,q))
                        elif min(v[0],v[1])>0: return (np.inf,(k,q))
        return b
    t0=time.time(); best=-9; runs=0; steps=0
    B=12.
    while time.time()-t0<secs:
        P,s=dom(); Q,u=dom(); A=cons(P); C=cons(Q); 
        f=np.zeros(len(P)); g=np.zeros(len(Q))
        # random start in the cone: random linear objective
        def rnd(A,n):
            c=rng.normal(size=n); r=linprog(c,A_ub=A if len(A) else None,b_ub=np.zeros(len(A)) if len(A) else None,bounds=[(-B,B)]*n); return r.x*rng.uniform(0,1)
        f=rnd(A,len(P)); g=rnd(C,len(Q)); runs+=1
        target=None; tr=1.0; F=arr(P,s,f);G=arr(Q,u,g);H=convolve2d(F,G); val,w=worst(H)
        if w is None: continue
        for it in range(25):
            k,q=w
            def value(f,g):
                H=convolve2d(arr(P,s,f),arr(Q,u,g)); return np.log(H[q[0]]*H[q[1]]/(H[q[2]]*H[q[3]]))
            F=arr(P,s,f);G=arr(Q,u,g);H=convolve2d(F,G)
            gf=np.zeros(len(P)); gg=np.zeros(len(Q))
            for sg,t in zip((1,1,-1,-1),q):
                for i,p in enumerate(P):
                    z=(t[0]-p[0],t[1]-p[1])
                    if 0<=z[0]<u[0] and 0<=z[1]<u[1]: gf[i]+=sg*F[p]*G[z]/H[t]
                for i,p in enumerate(Q):
                    z=(t[0]-p[0],t[1]-p[1])
                    if 0<=z[0]<s[0] and 0<=z[1]<s[1]: gg[i]+=sg*G[p]*F[z]/H[t]
            v0=value(f,g)
            d1=linprog(-gf,A_ub=A if len(A) else None,b_ub=-A@f if len(A) else None,bounds=[(max(-tr,-B-x),min(tr,B-x)) for x in f]).x
            d2=linprog(-gg,A_ub=C if len(C) else None,b_ub=-C@g if len(C) else None,bounds=[(max(-tr,-B-x),min(tr,B-x)) for x in g]).x
            if d1 is None or d2 is None: break
            v1=value(f+d1,g+d2); steps+=1
            if v1>v0+1e-9: f=f+d1; g=g+d2; tr=min(tr*2,6)
            else:
                tr/=3
                if tr<1e-3: break
        v=value(f,g)
        if v>best+1e-9: best=v; print(f"{time.time()-t0:.0f}s run {runs} largest log ratio {v:.6f} rhombus {w}  sizes {len(P)} {len(Q)}",flush=True); keep=(P,f,Q,g,w)
    print(runs,"starts",steps,"steps, largest log ratio",best)
    if best>-9:
        P,f,Q,g,w=keep; print({p:round(x,2) for p,x in zip(P,f)}); print({p:round(x,2) for p,x in zip(Q,g)})
else:
    L=1.0
    def run(n,seed,count):
        rng=np.random.default_rng(seed); s=np.linspace(-L,L,n); h=s[1]-s[0]; X,Y=np.meshgrid(s,s,indexing='ij'); out=[]
        def conv():
            a=rng.uniform(.3,6,3)*rng.integers(0,2,3); p=rng.choice([1.2,2,4]); c=rng.uniform(.3,1.2)
            return lambda t: a[0]*t*t+a[1]*np.sqrt(t*t+.01)+a[2]*np.abs(t/c)**p
        rim=400*(np.maximum(np.abs(X)-.7,0)**2+np.maximum(np.abs(Y)-.7,0)**2)
        for _ in range(count):
            f=[conv() for _ in range(6)]
            V=f[0](X)+f[1](Y)+f[2](X+Y)+rim; W=f[3](X)+f[4](Y)+f[5](X+Y)+rim
            V-=V.min(); W-=W.min(); F=np.exp(-V); G=np.exp(-W)
            d=lambda A,ax: np.gradient(A,h,axis=ax)
            Fx,Fy,Gx,Gy=d(F,0),d(F,1),d(G,0),d(G,1); m=(F*G).sum(0); Z=m.sum(); N=(np.abs(Fx*Gy)+np.abs(Fy*Gx)).sum()
            A=(Fx*Gy).sum(0); B=(Fy*Gx).sum(0); kap=-(Fx*G).sum(0)/m; wy=-(F*Gy).sum(0)/m; vy=-(Fy*G).sum(0)/m
            # the same strips with one fixed form would be wrong: compare also a cut at a place where kappa is not 0
            bad=kap*s<-1e-12; mixed=np.where(bad,B,A).sum(); cut=np.where(np.abs(s)<.3,B,A).sum()
            up=(s>1e-9)&(m>1e-12*m.max())
            out.append((A.sum()/N, abs(A.sum()-B.sum())/N, abs(mixed-A.sum())/N, abs(cut-A.sum())/N, (A-kap*wy*m).min()/N*n, (B+kap*vy*m).min()/N*n, wy[up].min()/np.abs(wy[up]).max(), vy[up].min()/np.abs(vy[up]).max(), bad[up].any() and (~bad)[up].any()))
        return np.array(out)
    t=time.time(); 
    for n in (161,321,641):
        o=run(n,int(A_[1]),{161:600,321:200,641:60}[n]); c=o[:,8]>0
        print(f"n={n}: {len(o)} pairs, kappa changes sign for y>0 in {int(c.sum())}; total >= {o[:,0].min():.1e}; both forms differ by <= {o[:,1].max():.0e}; strips cut at zeros: error {o[c,2].max():.1e} (cut elsewhere: up to {o[:,3].max():.1e}); covariance on lines >= {min(o[:,4].min(),o[:,5].min()):.0e}; means for y>0 >= {min(o[:,6].min(),o[:,7].min()):.0e}   {time.time()-t:.0f}s",flush=True)
