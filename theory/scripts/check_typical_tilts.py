# theory/31 par. 31.6: one store with ALL level limits. Norm of the crowding operator at the laws that really occur at time s of the information process (state from pi, r_a ~ Gamma(s, u_a)),
# against the flat price itself and against the worst tilt found by the review (alternating full power). Exact on a grid but for the drawing of r.
#   python -I check_typical_tilts.py T E PRICE SAMPLES s1 s2 ...      (T = 40: 20 s)
import numpy as np, sys
from scipy.sparse.linalg import eigsh
T=int(sys.argv[1]); E=float(sys.argv[2]); price=sys.argv[3]; ns=int(sys.argv[4]); S=[float(a) for a in sys.argv[5:]]; h=4; dl=.6; rng=np.random.default_rng(5)
N=int(round(E*h)); e=np.arange(N+1)/h; c=.5/h; d=e[None,:]-e[:,None]; ok=np.abs(d)<=1+1e-9; up,dn=np.where(ok,1+d+c,1),np.where(ok,1-d+c,1); lo,hi=e+c,E-e+c
p=np.zeros(T) if price=='flat' else float(price)*np.random.default_rng(0).normal(size=T)
z=np.exp(np.arange(np.log(.1/E),np.log(20*h),dl)); nz=len(z); lev=[np.exp(-np.outer(z,lo)),np.exp(-np.outer(z,hi))]; pw=[np.exp(-z[:,None,None]*up),np.exp(-z[:,None,None]*dn)]
def chain(wl,wp):     # wl: weights of the levels (T+1,N+1), wp: of the changes (T,N+1,N+1)
    P=[wp[s]*wl[s+1][None] for s in range(T)]; f=[wl[0]]
    for s in range(T): v=f[-1]@P[s]; f.append(v/v.sum())
    b=[np.ones(N+1)]
    for s in range(T-1,-1,-1): v=P[s]@b[-1]; b.append(v/v.max())
    b=b[::-1]; m=[f[t]*b[t]/(f[t]*b[t]).sum() for t in range(T+1)]; Q=[]
    for s in range(T): q=P[s]*b[s+1][None]; Q.append(q/np.maximum(q.sum(1,keepdims=True),1e-300))
    return m,Q
def norm(m,Q):
    it=[]
    for t in range(T+1):
        for g in lev: mm=g@m[t]; it.append(('l',t,(g-mm[:,None])/np.sqrt(mm)[:,None]*np.sqrt(dl)))
        if t<T:
            J=m[t][:,None]*Q[t]
            for g in pw: mm=np.einsum('ijk,jk->i',g,J); it.append(('p',t,(g-mm[:,None,None])/np.sqrt(mm)[:,None,None]*np.sqrt(dl)))
    K=len(it); right=[]; M=np.zeros((K*nz,K*nz))
    for k,t,G in it: right.append(G if k=='l' else np.einsum('jk,ljk->lj',Q[t],G))      # mean of the item given e_t
    start={}
    for b,(k,t,G) in enumerate(it): start.setdefault(t,b)
    for a,(k,t,G) in enumerate(it):
        A=slice(a*nz,(a+1)*nz)
        if k=='l': mu,tm=G*m[t][None],t
        else:
            J=m[t][:,None]*Q[t]
            for b in range(a,min(a+2,K)):
                if it[b][1]==t: M[A,b*nz:(b+1)*nz]=np.einsum('ijk,jk,ljk->il',G,J,it[b][2],optimize=True)
            mu,tm=np.einsum('ijk,jk->ik',G,J),t+1
        for tt in range(tm,T+1):
            B=[b for b in range(start[tt],start.get(tt+1,K)) if b>=a]
            if B: M[A,B[0]*nz:(B[-1]+1)*nz]=mu@np.concatenate([right[b] for b in B]).T
            if tt<T: mu=mu@Q[tt]
    M=np.triu(M)+np.triu(M,1).T; return eigsh(M,k=1,which='LA',return_eigenvectors=False)[0]
base=np.array([np.where(ok,np.exp(-p[s]*d),0) for s in range(T)]); one=np.ones((T+1,N+1)); m0,Q0=chain(one,base); print(f'T {T} E {E:g} price {price}: norm at s = 0: {norm(m0,Q0):.2f}',end=' ')
alt=np.array([np.where(ok,np.exp(-30*(-1)**s*d),0) for s in range(T)]); print(f'| worst tilt known: {norm(*chain(one,alt)):.1f}',flush=True)
for s in S:
    out=[]
    for k in range(ns):
        x=[rng.choice(N+1,p=m0[0])]; [x.append(rng.choice(N+1,p=Q0[t][x[-1]])) for t in range(T)]; x=np.array(x)
        r=lambda u: rng.gamma(s,1,size=np.shape(u))/u
        a,b=r(lo[x]),r(hi[x]); f,g=r(up[x[:-1],x[1:]]),r(dn[x[:-1],x[1:]])
        wl=lo[None]**s*hi[None]**s*np.exp(-a[:,None]*lo[None]-b[:,None]*hi[None]); wp=base*(up*dn)[None]**s*np.exp(-f[:,None,None]*up[None]-g[:,None,None]*dn[None]); wl/=wl.max(1,keepdims=True); wp/=wp.max((1,2),keepdims=True)
        out.append(norm(*chain(wl,wp)))
    print(f'   s = {s}: norm at {ns} typical tilts: median {np.median(out):.2f}, largest {max(out):.2f}   (always at most 1/s = {1/s:.1f})',flush=True)
