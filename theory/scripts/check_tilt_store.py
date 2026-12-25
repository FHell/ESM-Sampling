# One store at fixed prices: the centre of a tilted cost. A push towards full (empty) all year shrinks the seasonal contrast on BOTH sides; only the tilted quantity itself is sure to move apart (theory/29 §29.11). 1 s.
import numpy as np
T=120; E=1.0; pm=0.05; t=np.arange(T)
inflow=0.012*(1+0.9*np.sin(2*np.pi*(t-15)/T)); price=1+0.5*np.cos(2*np.pi*t/T)
half=np.where(t<T//2,1.,-1.)
def centre(c,b):
    # level x_t (cyclic), discharge p=x_{t-1}+in-x_t in (0,pm); min b*c.x - sum price*b.. - logs
    D=np.eye(T)-np.roll(np.eye(T),1,axis=0)       # Dx = x_t - x_{t-1}
    x=np.full(T,.5*E); 
    # feasible start: constant level, p=inflow
    g0=b*(D.T@price)                              # cost of -price*p
    for _ in range(300):
        p=inflow-D@x
        g=g0+c-1/x+1/(E-x)-D.T@(-1/p+1/(pm-p))
        H=np.diag(1/x**2+1/(E-x)**2)+D.T@np.diag(1/p**2+1/(pm-p)**2)@D
        s=-np.linalg.solve(H,g); dec=-g@s; h=1.
        while True:
            y=x+h*s; q=inflow-D@y
            if min(y.min(),(E-y).min(),q.min(),(pm-q).min())>0: break
            h/=2
        x=x+(h if dec<.06 else min(h,1/(1+np.sqrt(dec))))*s
        if dec<1e-12: break
    return x
K=lambda x:x[half>0].mean()-x[half<0].mean()
for b in (20.,200.,2000.):
    x0=centre(np.zeros(T),b); print(f"cold {b:6.0f}: plain mean {x0.mean():.3f} contrast {K(x0):+.3f}")
    for nm,w in (("20+10half (as now)",20+10*half),("20half (contrast only)",20*half),("20 (level only)",20+0*half)):
        r=[]
        for sg in (1,-1): x=centre(-sg*w/E,b); r+= [x.mean(),K(x)]
        print(f"   {nm:24s} side + mean {r[0]:.3f} contrast {r[1]:+.3f} | side - mean {r[2]:.3f} contrast {r[3]:+.3f}")
