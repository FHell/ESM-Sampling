# theory/31 par. 31.7: one step on a square grid of L x L nodes. One unit per node, output 0..1, half of all capacity in demand (spread evenly), lines |f| <= F, costs equal (spread 0) or random with the given spread
# (in units of temperature / capacity). law "kvl": flows fixed by the outputs (voltage law, equal lines); "transport": loops free. Exact draws along lines (pairs of neighbours, loops, all waves of the grid), many chains.
# Out: crowding number (largest eigenvalue of the covariances of the relative rooms): raw, and of the longest wave alone; the Gaussian estimate 2 s^2 / (F^2 mu2); events "room below 0.1 of the mean" (binding together).
#   python -I check_mesh_step.py L F kvl|transport SPREAD SWEEPS [SEED]     (L = 16: 40 s)
import numpy as np, sys
L=int(sys.argv[1]); F=float(sys.argv[2]); law=sys.argv[3]; spread=float(sys.argv[4]); sw=int(sys.argv[5]); rng=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 1)
N=L*L; idx=np.arange(N).reshape(L,L); E=[(idx[i,j],idx[i,j+1]) for i in range(L) for j in range(L-1)]+[(idx[i,j],idx[i+1,j]) for i in range(L-1) for j in range(L)]; E=np.array(E); m=len(E); C=96
A=np.zeros((N,m)); A[E[:,0],np.arange(m)]=1; A[E[:,1],np.arange(m)]=-1         # A f = p - demand
mu,V=np.linalg.eigh(A@A.T); H=A.T@(V[:,1:]/mu[1:])@V[:,1:].T                     # flows of equal lines
D=[np.r_[V[:,k],H@V[:,k]] for k in range(1,N)]
for e,(i,j) in enumerate(E):
    d=np.zeros(N); d[i]=1; d[j]=-1; f=np.zeros(m); f[e]=1; D.append(np.r_[d,H@d if law=='kvl' else f])
if law=='transport':
    num={tuple(x):k for k,x in enumerate(map(tuple,E))}
    for i in range(L-1):
        for j in range(L-1):
            f=np.zeros(m); f[num[(idx[i,j],idx[i,j+1])]]=1; f[num[(idx[i,j+1],idx[i+1,j+1])]]=1; f[num[(idx[i+1,j],idx[i+1,j+1])]]=-1; f[num[(idx[i,j],idx[i+1,j])]]=-1; D.append(np.r_[np.zeros(N),f])
D=np.array(D); cost=spread*rng.normal(size=N); g=D[:,:N]@cost; lo=np.r_[np.zeros(N),-F*np.ones(m)]; hi=np.r_[np.ones(N),F*np.ones(m)]
y=np.tile(np.r_[np.full(N,.5),np.zeros(m)],(C,1)); rec=[]
for s in range(sw):
    for k in rng.permutation(len(D)):
        nz=np.nonzero(np.abs(D[k])>1e-12)[0]; d=D[k,nz]; x=y[:,nz]; a=(lo[nz]-x)/d; b=(hi[nz]-x)/d; t0=np.minimum(np.minimum(a,b).max(1),0); t1=np.maximum(np.maximum(a,b).min(1),0); w=t1-t0; U=rng.random(C); q=g[k]*w
        with np.errstate(all='ignore'): t=np.where(np.abs(q)<1e-6,U*w,-np.log1p(U*np.expm1(-np.clip(q,-600,600)))/np.where(q==0,1,g[k]))
        y[:,nz]=np.clip(x+(t0+np.clip(t,0,w))[:,None]*d,lo[nz],hi[nz])
    if s>=sw//4: rec.append(y.copy())
R=np.array(rec); X=R.reshape(-1,N+m); n=len(X); u=np.concatenate([X-lo,hi-X],1); mean=u.mean(0); Y=(u-mean)/mean
top=lambda Z: np.linalg.eigvalsh(Z.T@Z/len(Z) if Z.shape[1]<=len(Z) else Z@Z.T/len(Z))[-1]
raw=top(Y); f=X[:,N:]; modes=[]
for k in range(1,6): c=np.r_[H@V[:,k]/mean[N:N+m]]; c2=np.r_[H@V[:,k]/mean[2*N+m:]]; modes.append(np.var(Y[:,N:N+m]@c-Y[:,2*N+m:]@c2)/(c@c+c2@c2))
ev=(u<.1*mean).astype(float); P=ev.mean(0); k=P>0; bind=top((ev[:,k]-P[k])/np.sqrt(P[k]))
sp=X[:,:N].var(0).mean(); half=[np.var(R[:len(R)//2,:,N:].reshape(-1,m)@(H@V[:,1])),np.var(R[len(R)//2:,:,N:].reshape(-1,m)@(H@V[:,1]))]
print(f'L {L:2d} N {N:4d} F {F:g} {law:9s} spread {spread:g}: crowding raw {raw:6.2f} (noise floor for {n} states, {Y.shape[1]} limits), longest wave {max(modes):6.2f} | estimate 2 s^2/(F^2 mu2) {2*sp/F**2/mu[1]:6.2f} | binding together {bind:5.2f} | share of time a line has less than 10 % of its mean room {P[np.r_[N:N+m,2*N+m:2*N+2*m]].mean():.4f}; longest wave, 1st/2nd half {half[0]/half[1]:.2f}',flush=True)
