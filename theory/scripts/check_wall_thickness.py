# The wall at zero in the capacity step (theory/27 par. 27.17), run: python check_wall_thickness.py
# one capacity kappa in [0.1,hi], law exp(-(kappa-m D)^2/2D^2) ('gauss') or flat ('flat'), D=1 as unit; coordinate z=kappa+W log(1-exp(-kappa/W)); BAOAB as capacity_step!
import numpy as np, sys
rng=np.random.default_rng(1); eps,gam=0.15,0.5; o=np.exp(-gam*eps); D=1.0
def run(w,W,hi,m,kind,M=1500,n=5000,burn=600):
    lo=0.1/15.6*w if kind!='x' else 0.0
    place=lambda k: k+W*np.log(-np.expm1(-k/W)); cap=lambda z: np.where(z>0,z+W*np.log1p(np.exp(-np.abs(z)/W)),W*np.log1p(np.exp(-np.abs(z)/W)))
    zl,zh=place(lo),place(hi); k=np.clip(rng.uniform(lo,hi,M) if kind=='flat' else np.abs(m*D+D*rng.normal(size=M)),lo,hi); z=place(k); v=rng.normal(size=M)
    def F(k): g=-np.expm1(-k/W); f=-(k-m*D)/D**2 if kind=='gauss' else 0*k; return D*(g*f+(1-g)/W)
    f=F(k); K=np.empty((n-burn,M),np.float32); v2=0
    for t in range(n):
        v+=eps/2*f; z=z+eps/2*D*v; v=o*v+np.sqrt(1-o*o)*rng.normal(size=M); z=z+eps/2*D*v
        for _ in range(4):
            a=z<zl; b=z>zh; z=np.where(a,2*zl-z,np.where(b,2*zh-z,z)); v=np.where(a|b,-v,v)
        k=np.clip(cap(z),lo,hi); f=F(k); v+=eps/2*f
        if t>=burn: K[t-burn]=k; v2+=np.mean(v*v)/(n-burn)
    x=np.linspace(lo,hi,200001); p=np.exp(-(x-m*D)**2/2/D**2) if kind=='gauss' else np.ones_like(x); p/=p.sum(); mu=(p*x).sum(); sd=np.sqrt((p*(x-mu)**2).sum()); q=lambda c:(p[x<c]).sum()
    L=K-K.mean(0)*0-K.mean(); c0=np.mean(L*L); tau=1.0
    for l in range(1,400):
        r=np.mean(L[:-l]*L[l:])/c0; tau+=2*r
        if l>=5*tau: break
    return v2,(K.mean()-mu)/sd,K.std()/sd-1,np.mean(K<w)/max(q(w),1e-12),np.mean(K<.1)/max(q(.1),1e-12),tau
print("law            D/w  W/w | v2    mean(sd)  sd      P(k<w)/exact P(k<0.1D)/exact  tau")
for kind,hi,m in (('flat',3.7,0),('flat',6,0),('gauss',12,0),('gauss',12,1.5)):
    for r in (25,10,5):
        w=D/r
        for W in dict.fromkeys((w,max(w,D/8),max(w,D/4),max(w,D/2))):
            a=run(w,W,hi,m,kind); print(f"{kind:5s} hi {hi:4.1f} m {m:3.1f} {r:4d} {W/w:4.1f} | {a[0]:.2f}  {a[1]:+.4f}  {a[2]:+.4f}  {a[3]:.3f}  {a[4]:.3f}  {a[5]:.1f}",flush=True)
