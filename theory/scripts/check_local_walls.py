# theory/31 par. 31.8: exact constants on fine grids (generalized eigenvalue problems, small).
#   one:  Var f <= c E f'^2 / (1/s^2 + 1/u^2) for a Gaussian of width 1 and centre th cut at u >= 0: c over th
#   two:  two walls, precision J = [[1,-r],[-r,1]]: Var f <= c E grad f (J + diag(1/u^2))^-1 grad f, against 1/(1-|r|)
#   two_off: the same, the second wall without a variable (no 1/u^2 for it): par. 31.10
#   soft: Theorem 41 on [0,1] and on the triangle: relaxation of the round that sees the relative rooms with noise of precision tau, between tau lam and 2 + 25 tau lam
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, scipy.linalg as la, sys
def grid(top,n): x=np.concatenate([np.geomspace(1e-5*top,top,n)]); e=np.r_[0,np.sqrt(x[1:]*x[:-1]),top]; return x,np.diff(e)
def const(W,Ds,ws,mass):     # largest c: sum mass (f-mean)^2 <= c * sum_k ws_k (D_k f)^2
    K=sum(D.T@sp.diags(w)@D for D,w in zip(Ds,ws)).tocsc(); M=sp.diags(mass).tocsc(); s=1e-7
    v=sl.eigsh(K,k=2,M=M,sigma=-s,which='LM',return_eigenvectors=False); return 1/np.sort(v)[1]
def one():
    out=[]
    for th in (-100,-30,-10,-3,-1,0,1,2,3,5,10):
        top=(th+7) if th>-1 else 25/abs(th); x,h=grid(top,1500); lr=-(x-th)**2/2; r=np.exp(lr-lr.max()); m=r*h; m/=m.sum(); d=np.diff(x); n=len(x); D=sp.diags([-1/d,1/d],[0,1],shape=(n-1,n)); xm=np.sqrt(x[1:]*x[:-1]); rm=np.exp(-(xm-th)**2/2-lr.max()); w=rm*d/(r*h).sum()/(1+1/xm**2); out.append((th,const(None,[D],[w],m)))
    print('one wall: c by centre: '+', '.join(f'{t}: {c:.2f}' for t,c in out))
def two(n=90, ths=(-2.,0.,1.5), rs=(0,.5,.8,.9,-.5,-.8,-.9), off=0):
    for th in ths:
        for r in rs:
            J=np.array([[1,-r],[-r,1.]]); sd=np.sqrt(1/(1-r*r)); top=max(th,0)+5*sd; x,h=grid(top,n); X,Y=np.meshgrid(x,x,indexing='ij'); q=lambda a,b:-.5*((a-th)**2-2*r*(a-th)*(b-th)+(b-th)**2); L=q(X,Y); m0=L.max(); ok=L-m0>-30; m=np.where(ok,np.exp(L-m0),0)*np.outer(h,h); Z=m.sum(); d=np.diff(x); xm=np.sqrt(x[1:]*x[:-1]); D1=sp.diags([-1/d,1/d],[0,1],shape=(n-1,n)); 
            a,b=np.meshgrid(xm,xm,indexing='ij'); cell=ok[1:,1:]&ok[:-1,1:]&ok[1:,:-1]&ok[:-1,:-1]; w=(np.where(cell,np.exp(q(a,b)-m0),0)*np.outer(d,d)/Z).ravel()/4; g11=1+1/a.ravel()**2; g22=1+(0 if off else 1/b.ravel()**2); det=g11*g22-r*r; i11,i22,i12=g22/det,g11/det,r/det
            S=[sp.eye(n-1,n,k=0),sp.eye(n-1,n,k=1)]; K=0
            for s0 in S:                                  # four triangles per cell: no checkerboard mode
                for s1 in S: DX=sp.kron(D1,s0).tocsr(); DY=sp.kron(s1,D1).tocsr(); C=DX.T@sp.diags(w*i12)@DY; K=K+DX.T@sp.diags(w*i11)@DX+DY.T@sp.diags(w*i22)@DY+C+C.T
            nd=np.zeros((n,n),bool); nd[1:,1:]|=cell; nd[:-1,1:]|=cell; nd[1:,:-1]|=cell; nd[:-1,:-1]|=cell; g=np.nonzero(nd.ravel())[0]; K=K.tocsr()[g][:,g]     # only where the density is above e^-30 of its maximum
            v=sl.eigsh(K.tocsc(),k=3,M=sp.diags(m.ravel()[g]/Z).tocsc(),sigma=-1e-6,which='LM',return_eigenvectors=False); v=np.sort(v); print(f'two walls{", second without a variable" if off else ""}: centre {th:4.1f} r {r:5.2f}: c {1/v[1]:6.2f}   1/(1-|r|) {1/(1-abs(r)):5.1f}')
def two_off(): two(off=1)
def soft():
    for name in ('interval','triangle'):
        if name=='interval': n=400; x=((np.arange(n)+.5)/n)[:,None]; U=np.c_[x,1-x]
        else:
            g=(np.arange(36)+.5)/36; X=np.array([(a,b) for a in g for b in g if a+b<1]); U=np.c_[X,1-X.sum(1)]
        Y=U/U.mean(0); lam=np.linalg.eigvalsh(np.cov(Y.T,bias=True))[-1]; res=[]; N=len(Y)
        w,V=np.linalg.eigh(np.cov(Y.T,bias=True)); Q=(Y-1)@V[:,w>1e-9]     # informative directions of the noise
        for tau in (3,10,30,100):
            d=Q.shape[1]; s=1/np.sqrt(tau); lo,hi=Q.min(0)-5*s,Q.max(0)+5*s; k=[max(12,int(np.ceil((hi[i]-lo[i])/(s/1.5)))) for i in range(d)]; Zs=np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],k[i]) for i in range(d)],indexing='ij'),-1).reshape(-1,d)
            P=np.exp(-tau/2*((Q[:,None,:]-Zs[None])**2).sum(2)); P/=P.sum(1,keepdims=True); pz=P.mean(0); B=P/np.sqrt(np.maximum(pz,1e-300))/np.sqrt(N); s2=np.sort(la.eigvalsh(B.T@B))[-2]; res.append(f'tau {tau}: {tau*lam:.2f} <= {1/(1-s2):.2f} <= {2+25*tau*lam:.0f}')
        print(f'soft round, {name}, lam {lam:.2f}: '+'; '.join(res))
for a in sys.argv[1:]: globals()[a]()
