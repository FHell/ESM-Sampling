"""Independent draws plus one convex solve (theory/reviews/03_new_samplers.md, Theorem A) against the flat law, one recorded step at 40 nodes.

Hard limits, voltage law, storage held; the flat reference is made of exact line draws, started from the samples. Written by the reviewer of 2026-12-23.

  python -I theory/scripts/check_solve_sampler.py n40_last STEPS SAMPLES SWEEPS 1        e.g. n40_last 200 300 80 1   (11 s a step)
"""
import numpy as np
def mom(r,u):                       # mean, variance of density ~exp(-r x) on [0,u]
    z=r*u; s=np.abs(z)<1e-3; zz=np.where(s,1.,z); e=np.exp(-np.abs(zz)); a=np.abs(zz)
    m=1/a-e/(1-e); v=1/a**2-e/(1-e)**2                     # for |z|, unit box
    m=np.where(zz<0,1-m,m)
    m=np.where(s,.5-z/12,m); v=np.where(s,1/12-z*z/240,v)
    return m*u,v*u*u
def logz(r,u):
    z=r*u; s=np.abs(z)<1e-6; zz=np.where(s,1.,z)
    a=np.abs(zz); l=np.log(-np.expm1(-a)/a)+np.where(zz<0,-zz,0.)
    return np.log(u)+np.where(s,-z/2,l)
def draw(r,u,rng,size):
    z=np.broadcast_to(r*u,(size,len(u))); U=rng.random((size,len(u))); a=np.abs(z)
    t=np.where(a<1e-6,U,-np.log1p(U*np.expm1(-np.maximum(a,1e-6)))/np.maximum(a,1e-6))
    t=np.clip(t,1e-14,1-1e-14)
    return np.where(z<0,1-t,t)*u     # near wall
class Model:
    def __init__(s,A,b,r0,u):        # density exp(-r0 x) on {A x=b, 0<=x<=u}
        s.A,s.b,s.r0,s.u=A,b,r0,u; k=len(b); pi=np.zeros(k)
        psi=lambda p: logz(r0+p@A,u).sum()+p@b
        f=psi(pi)
        for it in range(500):
            m,v=mom(r0+pi@A,u); gr=b-A@m; H=(A*v)@A.T; d=-np.linalg.lstsq(H+1e-12*np.trace(H)/k*np.eye(k),gr,rcond=None)[0]; dec=-gr@d
            if dec<1e-14: break
            t=1.
            while True:
                fn=psi(pi+t*d)
                if fn<=f-1e-4*t*dec or t<1e-10: break
                t*=.5
            pi=pi+t*d; f=fn
        s.it=it; s.pi=pi; s.r=r0+pi@A; s.m,s.v=mom(s.r,u); s.logZJ=f
        s.s=s.v/(s.m-(s.v+s.m**2)/u); s.res=np.abs(b-A@s.m).max()
    def lq(s,g):                     # log q_j(g) = log f_j(x) tau_j(x), x=u sigma(s g)
        y=s.s*g; ls=-np.logaddexp(0,-y); lc=-np.logaddexp(0,y)
        return -s.r*s.u*np.exp(ls)-logz(s.r,s.u)+np.log(s.s*s.u)+ls+lc
    def sample(s,M,rng,infl=1.):
        A,u,k=s.A,s.u,len(s.b); X=draw(s.r,u,rng,M); out=np.empty((M,len(u))); lw=np.empty(M); its=np.empty(M)
        for i in range(M):
            x=X[i]; z=s.r*u
            g=(np.log(x)-np.log(u-x))/s.s; lam=np.zeros(k)
            pot=lambda l:(u/s.s*np.logaddexp(0,s.s*(g+l@A))).sum()-l@s.b
            f=pot(lam)
            for it in range(200):
                gx=g+lam@A; x=u/(1+np.exp(-s.s*gx)); tau=s.s*x*(1-x/u); H=(A*tau)@A.T; gr=A@x-s.b
                d=-np.linalg.solve(H+1e-13*np.trace(H)/k*np.eye(k),gr); dec=-gr@d
                if dec<1e-13: break
                t=1.
                while True:
                    fn=pot(lam+t*d)
                    if fn<=f-1e-4*t*dec or t<1e-9: break
                    t*=.5
                lam=lam+t*d; f=fn
            its[i]=it; out[i]=x
            ld=np.linalg.slogdet(H)[1]
            q=lam@H@lam
            lw[i]=-k/2*np.log(2*np.pi)+ld/2-q/2 - ld-(s.lq(g)-s.lq(gx)).sum()
        return out,lw,its


# ---- the comparison ----
import sys,time
import h5py, warnings
from scipy.optimize import linprog
from scipy.linalg import qr, null_space
warnings.simplefilter("ignore")
t0=time.time(); rng=np.random.default_rng(3); BD=4e-5*24
name=sys.argv[1]; steps=[int(x) for x in sys.argv[2].split(",")]; M=int(sys.argv[3])
G=h5py.File("results/diag76/steps.h5","r")[name]
ch=0; N=G["lp_price_EUR_MWh"].shape[0]
l0,l1,bl,Ll=G["line_bus0"][:]-1,G["line_bus1"][:]-1,G["line_b"][:],G["line_limit_MW"][:]
k0,k1,Lk=G["link_bus0"][:]-1,G["link_bus1"][:]-1,G["link_limit_MW"][:]
cap,un,mc=G["unit_capacity_MW"][:,ch],G["unit_node"][:]-1,G["unit_marginal_cost_EUR_MWh"][:]
U=np.where(cap>1)[0]; K=np.where(Lk>1)[0]; L=len(l0)
inc=lambda a,b_,n:(lambda B:(np.add.at(B,(a,np.arange(n)),-1),np.add.at(B,(b_,np.arange(n)),1),B)[2])(np.zeros((N,n)))
BL,BK=inc(l0,l1,L),inc(k0[K],k1[K],len(K))
Cyc=null_space(BL/1.0)                                  # cycles z with BL z = 0; voltage law z.(f/b)=0
AU=np.zeros((N,len(U))); AU[un[U],np.arange(len(U))]=1
nK,nU=len(K),len(U); nc=Cyc.shape[1]
A=np.vstack([np.hstack([AU,-np.eye(N),np.eye(N),BL,BK]),np.hstack([np.zeros((nc,nU+2*N)),Cyc.T/bl*np.median(bl),np.zeros((nc,nK))])])
u=np.r_[cap[U],np.full(2*N,2e5),2*Ll,2*Lk[K]]; lo=np.r_[np.zeros(nU+2*N),-Ll,-Lk[K]]
c=np.r_[mc[U],np.full(N,5.),np.full(N,3000.),np.zeros(L+nK)]
print(name,"n=%d vars, k=%d equations, loops %d"%(A.shape[1],A.shape[0],nc))
SW=int(sys.argv[4]); KAP=float(sys.argv[5])
for t in steps:
    x=np.r_[G["lp_output_MW"][:,t,ch][U],G["lp_dump_MWh"][:,t,ch]/24,G["lp_shed_MWh"][:,t,ch]/24,G["lp_line_flow_MW"][:,t,ch],G["lp_link_flow_MW"][:,t,ch][K]]
    b=A@x; b[N:]=0; b=b-A@lo; il=slice(nU+2*N,nU+2*N+L); n=len(u); k=A.shape[0]
    lpc=linprog(c,A_eq=A,b_eq=b,bounds=np.c_[np.zeros(len(u)),u],method="highs-ds").fun*24/1e6
    Mo=Model(A,b,BD*c,u); Mo.s=Mo.s.copy(); Mo.s[nU+2*N:]*=KAP; s0=time.time(); X,lw,it=Mo.sample(M,rng); ts=time.time()-s0
    sd=X.std(0); piv=qr(A*sd,mode="r",pivoting=True)[1]; bas,non=piv[:k],piv[k:]; Dm=np.zeros((len(non),n)); Dm[np.arange(len(non)),non]=1; Dm[:,bas]=-np.linalg.solve(A[:,bas],A[:,non]).T; Dm[np.abs(Dm)<1e-11]=0
    Y=X.copy(); st=[]; s0=time.time(); bc=BD*c
    def move(Y,d,cols):                               # exact draw of exp(-bc.x) on the chord
        yy,uu=Y[:,cols],u[cols]; dd=d[...,cols] if d.ndim>1 else d[cols]
        with np.errstate(divide="ignore",invalid="ignore"):
            a1=-yy/dd; a2=(uu-yy)/dd
        hi=np.where(dd>0,a2,np.where(dd<0,a1,np.inf)).min(1); lw_=np.where(dd>0,a1,np.where(dd<0,a2,-np.inf)).max(1); hi=np.maximum(hi,0); lw_=np.minimum(lw_,0)
        r=(d@bc)*np.ones(len(Y)); w=np.maximum(hi-lw_,1e-300); z=r*w; q=rng.random(len(Y)); a=np.maximum(np.abs(z),1e-9); tt=-np.log1p(q*np.expm1(-a))/a; tt=np.where(z<0,1-tt,tt)
        Y[:,cols]=np.clip(yy+(lw_+tt*w)[:,None]*dd,0,uu)
    sup=[np.where(Dm[i]!=0)[0] for i in range(len(non))]
    stat=lambda F:np.c_[(F@c)*24/1e6-lpc,F[:,:nU].sum(1)/1e3,F[:,nU:nU+N].sum(1)/1e3,F[:,nU+N:nU+2*N].sum(1),((F[:,il]<.02*u[il])|(F[:,il]>.98*u[il])).mean(1)*L,(F[:,:nU]>.98*u[:nU]).sum(1),(F[:,:nU]<.02*u[:nU]).sum(1)]
    for sw in range(SW):
        for i in rng.permutation(len(non)): move(Y,Dm[i],sup[i])
        for i in range(40): (lambda pp:move(Y,X[pp]-X[np.roll(pp,1+rng.integers(M-1))],np.arange(n)))(rng.permutation(M))
        st.append((stat(Y).mean(0),stat(Y).std(0),Y[:,il].mean(0),Y[:,il].std(0)))
    print("t=%d kap=%g: %d iid samples %.1f s; reference: %d sweeps of exact line draws %.1f s, residual %.1e"%(t,KAP,M,ts,SW,time.time()-s0,np.abs(Y@A.T-b).max()))
    # capacity score d log Z / d cap per unit: flat (Rao-Blackwell on lines) against the explicit one f_j(cap)
    acc=np.zeros(nU); reps=30
    for rp in range(reps):
        for i in range(len(non)): move(Y,Dm[i],sup[i])
        for j in range(nU):
            i=np.argmax(np.abs(Dm[:,j])/(1+0*Dm[:,j])*(np.abs(Dm[:,j])<=1.0001)+2*(non==j)); d=Dm[i]; cs_=sup[i]; dd=d[cs_]; yy,uu=Y[:,cs_],u[cs_]
            a1=-yy/dd; a2=(uu-yy)/dd; hi=np.where(dd>0,a2,a1).min(1); lw_=np.where(dd>0,a1,a2).max(1); r=d@bc; tj=(u[j]-Y[:,j])/d[j]; end=hi if d[j]>0 else lw_
            at=np.abs(tj-end)<=1e-9*(1+np.abs(tj)); w=np.maximum(hi-lw_,1e-12); z=r*w; a=np.maximum(np.abs(z),1e-9); pe=np.where((z>0)==(d[j]>0),np.exp(-a),1.)*a/(-np.expm1(-a))/w
            acc[j]+=(pe*at).mean()/abs(d[j])
    fl_=acc/reps; nw=np.exp(-Mo.r[:nU]*u[:nU]-logz(Mo.r[:nU],u[:nU])); big=fl_>.02*fl_.max()
    print("   capacity score, 1/GW: sum flat %.3f explicit %.3f | units with a score %d: ratio explicit/flat quantiles 0/10/50/90/100 %s"%(1e3*fl_.sum(),1e3*nw.sum(),big.sum(),np.round(np.quantile(nw[big]/fl_[big],[0,.1,.5,.9,1]),2)))
    B=np.where((u[:nU]>200))[0]; print("   units above 200 MW: cap, score*cap flat, explicit, 1/(1) = free box:",[(int(u[j]),round(fl_[j]*u[j],2),round(nw[j]*u[j],2)) for j in B if .02<fl_[j]*u[j]][:14]); e=(nw-fl_)[B]; print("   sum over them, 1/GW: flat %.3f explicit %.3f, sum of absolute differences %.3f"%(1e3*fl_[B].sum(),1e3*nw[B].sum(),1e3*np.abs(e).sum()))
    S=stat(X); h=SW//2; av=lambda i,p:np.mean([q[i] for q in p],0)
    lab=["excess cost","gas GW","dump GW","shed MW","lines at limit","units at cap","units at 0"]
    for j,l in enumerate(lab): print("   %-15s new %8.3f (%.3f) | flat 2nd quarter %8.3f (%.3f)  last half %8.3f (%.3f)"%(l,S[:,j].mean(),S[:,j].std(),av(0,st[h//2:h])[j],av(1,st[h//2:h])[j],av(0,st[h:])[j],av(1,st[h:])[j]))
    fm,fs=av(2,st[h:]),av(3,st[h:]); print("   line flows: sd new/flat quantiles 10/50/90",np.round(np.quantile(X[:,il].std(0)/fs,[.1,.5,.9]),2),"|shift|/sd median %.2f max %.2f"%(np.median(np.abs(X[:,il].mean(0)-fm)/fs),np.max(np.abs(X[:,il].mean(0)-fm)/fs)),flush=True)
print("time %.1f"%(time.time()-t0))
