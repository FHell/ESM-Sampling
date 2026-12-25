# Checks of theory/31 on systems small enough to be exact. python -I check_crowding_toys.py wall|balance|store   (5 s, 10 s, 50 s)
#   wall: norm of the crowding operator K_s for one flat limit against B((1+s)/2,(1+s)/2), pi at s = 0, and for two limits
#   balance: units with random sizes and costs under one balance: additive constant (Theorem 36: at most 2)
#   store: one store, all limits of levels and power: norm of K_0, the same with level limits weighted by 1/(1+l), and the travel l of one stored MWh
import sys; what=sys.argv[1]
if what=='wall':
    import numpy as np, scipy.linalg as sl
    from scipy.special import beta
    np.set_printoptions(precision=2,suppress=True,linewidth=150)
    # z grid (log) for the jumps
    def zgrid(lo,hi,dl=.35):
        z=np.exp(np.arange(np.log(lo),np.log(hi),dl)); return z,dl
    # 1D: norm of K for a law p on cells with rooms u (list of room vectors)
    def K1(p,rooms,z,dl):
        p=p/p.sum(); F=[]
        for u in rooms:
            e=np.exp(-np.outer(z,u)); m=e@p; F.append((e-m[:,None])*np.sqrt(p)/np.sqrt(m)[:,None]*np.sqrt(dl))
        F=np.vstack(F); return np.linalg.eigvalsh(F@F.T)[-1]
    n=4000; g=(np.logspace(-9,0,n+1)); u=np.sqrt(g[1:]*g[:-1]); w=np.diff(g); z,dl=zgrid(1e-2,1e9)
    print('one wall at 0, law on (0,1): norm of K_s against B((1+s)/2,(1+s)/2)')
    for s in (0,.1,.2,.5,1,2,4): print(s, round(K1(w*u**s,[u],z,dl),2), round(K1(w*u**s*np.exp(-20*u),[u],z,dl),2), round(beta((1+s)/2,(1+s)/2),2), 'BL', round(1/s,2) if s else None)
    # two walls: symmetric grid
    h=np.concatenate([u/2,1-u[::-1]/2]); d=np.minimum(h,1-h); ww=np.concatenate([w/2,w[::-1]/2])
    uu=np.concatenate([u/2,1-u[::-1]/2]); vv=uu[::-1]
    for lam in (0,1,3,10,30): print('two walls, slope',lam, round(K1(ww*np.exp(-lam*uu),[uu,vv],z,dl),2))
if what=='balance':
    import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
    rng=np.random.default_rng(1)
    # (A) one balance, n units on an integer grid: additive constant Gamma = 1+||T|| from pair laws, exactly by convolution
    def conv(ps):
        r=np.array([1.])
        for p in ps: r=np.convolve(r,p)
        return r
    def gam(ps,D):
        n=len(ps); marg=[]; blocks={}
        for i in range(n):
            r=conv([ps[k] for k in range(n) if k!=i]); q=np.array([ps[i][x]*(r[D-x] if 0<=D-x<len(r) else 0) for x in range(len(ps[i]))]); marg.append(q/q.sum())
        off=np.cumsum([0]+[len(p) for p in ps]); M=np.zeros((off[-1],off[-1]))
        for i in range(n):
            for j in range(i+1,n):
                r=conv([ps[k] for k in range(n) if k not in(i,j)]); 
                X,Y=np.meshgrid(np.arange(len(ps[i])),np.arange(len(ps[j])),indexing='ij'); R=D-X-Y; ok=(R>=0)&(R<len(r))
                J=ps[i][:,None]*ps[j][None]*np.where(ok,r[np.clip(R,0,len(r)-1)],0); J/=J.sum()
                a=np.sqrt(np.outer(marg[i],marg[j])); B=np.where(a>1e-150,(J-np.outer(marg[i],marg[j]))/np.maximum(a,1e-150),0)
                M[off[i]:off[i+1],off[j]:off[j+1]]=B; M[off[j]:off[j+1],off[i]:off[i+1]]=B.T
        e=np.linalg.eigvalsh(M); return 1+e[-1],1+e[0]
    print('one balance: largest and smallest eigenvalue of I+T (claim: at most 2, at least 0)')
    for n in (2,3,5,10,20):
        out=[]
        for rep in range(12):
            cap=rng.integers(3,40,n); ps=[np.exp(-rng.choice([0,.1,1,3])*rng.normal()*np.arange(c+1)) for c in cap]; D=int(rng.uniform(.05,.95)*cap.sum()); out.append(gam([p/p.max() for p in ps],D))
        print(n, 'max over 12 random systems', np.max([o[0] for o in out]).round(3), 'min', np.min([o[1] for o in out]).round(3))
if what=='store':
    import numpy as np
    # (B) one store: levels e_0..e_T in [0,E], |change|<=1, prices p. K_0 of ALL limits (levels and power); travel l of one MWh; both exact on a grid.
    def run(T,E,h,p,dl=.5,theta=1.):
        N=int(round(E*h)); e=(np.arange(N+1))/h; I=np.arange(N+1); d=(e[None,:]-e[:,None]); ok=np.abs(d)<=1+1e-9
        c=.5/h   # rooms are taken half a cell away from the wall
        P=[np.where(ok,np.exp(-p[s]*d),0) for s in range(T)]
        f=[np.ones(N+1)]; 
        for s in range(T): v=f[-1]@P[s]; f.append(v/v.sum())
        b=[np.ones(N+1)]
        for s in range(T-1,-1,-1): v=P[s]@b[-1]; b.append(v/v.sum())
        b=b[::-1]; m=[f[t]*b[t]/(f[t]*b[t]).sum() for t in range(T+1)]
        Q=[]   # forward transition
        for s in range(T): q=P[s]*b[s+1][None]; Q.append(q/np.maximum(q.sum(1,keepdims=True),1e-300))
        z=np.exp(np.arange(np.log(.1/E),np.log(20*h),dl)); nz=len(z)
        lev=[np.exp(-np.outer(z,e+c)),np.exp(-np.outer(z,E-e+c))]; dk=np.round(d*h).astype(int)
        pw=[np.exp(-np.einsum('i,jk->ijk',z,1+d+c)),np.exp(-np.einsum('i,jk->ijk',z,1-d+c))]
        # each function g with E: store "value given the state after its time" (W: backward to earlier) and source measure
        cols=[]
        items=[]
        for t in range(T+1):
            for g in lev: 
                mm=g@m[t]; items.append(('l',t,(g-mm[:,None])/np.sqrt(mm)[:,None]*np.sqrt(dl*theta)))
            if t<T:
                J=m[t][:,None]*Q[t]
                for g in pw:
                    mm=np.einsum('ijk,jk->i',g,J); G=(g-mm[:,None,None])/np.sqrt(mm)[:,None,None]*np.sqrt(dl); items.append(('p',t,G))
        K=len(items); M=np.zeros((K*nz,K*nz))
        # cond exp of later function given e_t : backward
        # for each item a: A(e_after) measure  = sum over earlier of g * law, propagated forward
        for a,(k,t,G) in enumerate(items):
            J=m[t][:,None]*Q[t] if t<T else None
            if k=='l':
                mu=G*m[t][None]; tm=t
                for bb in range(a,K):
                    k2,t2,G2=items[bb]
                    while tm<t2: mu=mu@Q[tm]; tm+=1
                    M[a*nz:(a+1)*nz,bb*nz:(bb+1)*nz]= mu@G2.T if k2=='l' else np.einsum('ij,jk,ljk->il',mu,Q[t2],G2,optimize=True)
            else:
                mu=None
                for bb in range(a,K):
                    k2,t2,G2=items[bb]
                    if t2==t and k2=='p': M[a*nz:(a+1)*nz,bb*nz:(bb+1)*nz]=np.einsum('ijk,jk,ljk->il',G,J,G2,optimize=True); continue
                    if mu is None: mu=np.einsum('ijk,jk->ik',G,J); tm=t+1
                    while tm<t2: mu=mu@Q[tm]; tm+=1
                    M[a*nz:(a+1)*nz,bb*nz:(bb+1)*nz]= mu@G2.T if k2=='l' else np.einsum('ij,jk,ljk->il',mu,Q[t2],G2,optimize=True)
        M=np.triu(M)+np.triu(M,1).T
        lam=np.linalg.eigvalsh(M)[-1]
        # travel: d/dy of E[e_t | e_j=y] summed over t (levels moved by one MWh pushed in at j), worst and mean over y
        def travel(j):
            s=np.zeros(N+1); 
            A=np.eye(N+1)
            for t in range(j,T): A=A@Q[t]; s+=A@e
            # backward transition
            A=np.eye(N+1)
            for t in range(j,0,-1): R=(m[t-1][:,None]*Q[t-1]).T; R=R/np.maximum(R.sum(1,keepdims=True),1e-300); A=A@R; s+=A@e
            ds=np.diff(s)*h; w=np.minimum(m[j][1:],m[j][:-1]); return ds[w>1e-12].max(), (ds*w).sum()/w.sum()
        tr=np.array([travel(j) for j in range(0,T+1,max(1,T//8))]); return lam,tr[:,0].max(),tr[:,1].mean()
    rng=np.random.default_rng(0)
    print('T E prices | norm of K_0 | with level weight 1/(1+l) | travel l: worst, typical')
    for T,E,name in ((30,2,'flat'),(30,4,'flat'),(60,4,'flat'),(60,6,'flat'),(60,4,'rand3'),(60,6,'rand3'),(60,6,'rand10'),(60,6,'day10')):
        p=np.zeros(T)
        if name.startswith('rand'): p=float(name[4:])*rng.normal(size=T)
        if name.startswith('day'): p=float(name[3:])*np.sin(2*np.pi*np.arange(T)/8+.3)
        a=run(T,E,4,p); b=run(T,E,4,p,theta=1/(1+a[1])); print(T,E,name,'|',round(a[0],2),'|',round(b[0],2),'|',round(a[1],1),round(a[2],1),flush=True)
