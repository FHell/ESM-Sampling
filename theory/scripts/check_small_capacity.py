# Capacities near zero (theory/27 §27.9). 30 s.
# (1) kappa * s of one small store = steps T + what it earns: exact volume by a transfer matrix, s = d log Z / d kappa.
# (2) long steps in kappa and in log kappa against the exact law kappa^a exp(-lam kappa), a = r T = 0.365: mean, spread, share below 1 % of the mean, squared velocity, largest velocity. 20 000 chains.
import numpy as np
rng=np.random.default_rng(1)
def logZ(kap,T,h,beta,price,n=241):                  # level in [0,h kap], cyclic, |change| <= kap, cost price*change (release earns)
    E=h*kap; x=np.linspace(0,E,n); dx=E/(n-1); w=np.full(n,dx); w[[0,-1]]/=2; D=x[None,:]-x[:,None]; ok=(np.abs(D)<=kap*(1+1e-9))*1.; ok[np.isclose(np.abs(D),kap,rtol=1e-9)]=.5
    P=np.eye(n); lg=0.
    for t in range(T): P=P@(ok*np.exp(-beta*price[t]*D)*w[None,:]); m=P.max(); P/=m; lg+=np.log(m)
    return lg+np.log(np.trace(P))
T=48; price=60*np.cos(2*np.pi*np.arange(T)/24)*24; beta=4e-5
print("(1) one store, T = 48, 6 h of storage at daily-like steps; kappa*s against T")
for kap in (.1,1,5,20,100): e=1e-3; s=(logZ(kap*(1+e),T,6.,beta,price)-logZ(kap*(1-e),T,6.,beta,price))/(2*e); print(f"   kappa {kap:6.1f} MW: kappa s = {s:7.2f}")
print("(2) law kappa^0.365 exp(-kappa); noise of kappa*s 0.365*0.1/sqrt(3)")
a=.365; N=20000
def run(log,eps,steps=1500,noise=.021,sig=None):
    k=rng.gamma(1+a,size=N); q=np.log(k) if log else k.copy(); sig=sig or (.9 if log else 1.); v=rng.normal(size=N); lo=np.log(1e-4) if log else 1e-5
    def F(q): z=noise*rng.normal(size=N); return (1+a+z-np.exp(q)) if log else ((a+z)/q-1)
    f=F(q); o=np.exp(-eps); K=[]; V=[]; big=0
    for i in range(steps):
        v+=eps/2*sig*f; q+=eps/2*sig*v; v=o*v+np.sqrt(1-o*o)*rng.normal(size=N); q+=eps/2*sig*v; b=q<lo; q[b]=2*lo-q[b]; v[b]*=-1; f=F(q); v+=eps/2*sig*f
        big=max(big,np.abs(v).max())
        if i>=500 and i%5==0: K.append((np.exp(q) if log else q).copy()); V.append(np.mean(v*v))
    K=np.concatenate(K); m=1+a; return K.mean()/m,K.std()/np.sqrt(m),np.mean(K<.01*m),np.mean(V),big
ex=rng.gamma(1+a,size=10**7); print(f"   exact                      1.000  1.000  {np.mean(ex<.01*(1+a)):.5f}")
for log in (False,True):
    for eps in (.05,.1,.2): r=run(log,eps); print(f"   {'log kappa' if log else 'kappa    '} eps {eps:4.2f}: mean {r[0]:.3f} spread {r[1]:.3f} below 1 % {r[2]:.5f} squared velocity {r[3]:.3f} largest velocity {r[4]:.1f}")
print("(3) start far below, widths learned every ten steps up to step 166 (27 §27.1): squared velocity on the way; the drift is no error of the step")
def far(a,start,cap,eps=.1,N=8000,learn=166,steps=500):
    y=np.full(N,np.log(start)); hi,lo=np.log(1e3),np.log(1e-4); o=np.exp(-eps); sig=np.full(N,.3); v=rng.normal(size=N); f=1+a-np.exp(y); Y,G,V,K=[],[],[],[]
    for i in range(1,steps+1):
        v+=eps/2*sig*f; y=y+eps/2*sig*v; v=o*v+np.sqrt(1-o*o)*rng.normal(size=N); y=y+eps/2*sig*v
        for b,s in ((lo,-1),(hi,1)): m=s*(y-b)>0; y[m]=2*b-y[m]; v[m]*=-1
        f=1+a-np.exp(y); v+=eps/2*sig*f; Y.append(y.copy()); G.append(f.copy()); V.append(np.mean(v*v))
        if i<=learn and i%10==0: A,B=np.array(Y[len(Y)//2:]),np.array(G[len(G)//2:]); sig=np.minimum.reduce([np.sqrt(A.std(0,ddof=1)/np.maximum(B.std(0,ddof=1),1e-300)),2/np.maximum(np.abs(B.mean(0)),1e-300),np.full(N,min(cap,(hi-lo)/3))])
        if i>learn: K.append(np.exp(y))
    K=np.array(K); return [np.mean(V[p:q]) for p,q in ((0,10),(10,20),(20,30),(30,50),(50,100),(100,166),(166,500))],K.mean()/(1+a),K.std()/np.sqrt(1+a)
for a in (0.,.365):
    for cap in (99.,1.): V,m,s=far(a,.005,cap); print(f"   exponent {a:5.3f}, widths up to {cap:4.1f}: steps 1-10, -20, -30, -50, -100, -166, after: "+" ".join(f"{z:.2f}" for z in V)+f" | after learning mean {m:.3f} spread {s:.3f}")
