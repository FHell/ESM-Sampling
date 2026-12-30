# X71, H115: what a held force does to one sum (model, width units; 34 §34.3). True force -c z + b(t). Held for M steps: the part 'delta z' (follows the sum) and b (varies by itself).
# Printed: rms change between two measurements | mean v^2 less the same without holding | variance of z times c, likewise | the heat by Prop. 133, from changes and moves alone.      python -I check_held_heat.py      (1 min)
import numpy as np
rng=np.random.default_rng(1); eps=.1; gam=.5; R=8000; a=np.exp(-gam*eps); s=np.sqrt(1-a*a)
def run(c,delta,sb,tb,M,n=4000,burn=1000):
    z=rng.normal(size=R)/np.sqrt(c); v=rng.normal(size=R); b=sb*rng.normal(size=R); ab=np.exp(-1/tb) if sb else 0
    zh=z.copy(); bh=b.copy(); V=Z=0.; ch=[]; k=0; k1=0; me=0.
    def f(z): return -(c-delta)*z-delta*zh+bh     # true: -c z + b, with b's own mean 0
    F=f(z)
    for t in range(1,n+1):
        v+=eps/2*F; z+=eps/2*v; v=a*v+s*rng.normal(size=R); z+=eps/2*v
        if sb: b=ab*b+np.sqrt(1-ab*ab)*sb*rng.normal(size=R)
        if t%M==0:
            d=(-delta*z+b)-(-delta*zh+bh); w=np.mean(d*(z-zh)); zh=z.copy(); bh=b.copy()
            if t>burn: ch.append(np.mean(d*d)); me+=w; k1+=1
        F=f(z); v+=eps/2*F
        if t>burn: V+=np.mean(v*v); Z+=np.mean(z*z); k+=1
    return V/k, Z/k*c, np.sqrt(np.mean(ch)), -me/k1/(2*gam*M*eps)
for c in (.5, .8, 1.5, 2.7):
    b0 = run(c, 0, 0, 1, 20)[:2]
    for d in (.03, .1, -.1): V, Z, ch, q = run(c, d, 0, 1, 20); print(f"c {c}: follows, delta {d}: change {ch:.2f} | {V-b0[0]:+.3f} = {(V-b0[0])/d:.2f} delta | {Z-b0[1]:+.3f} = {(Z-b0[1])/d:.2f} delta | Prop. 133: {q:+.3f}")
for c in (.5, 1.):      # b comes from outside, it is no function of the state: Prop. 133 does not hold for it, its number is printed to show that
    for tb in (20, 60): V, Z, ch, q = run(c, 0, .4, tb, 20); V1, Z1, *_ = run(c, 0, .4, tb, 1); print(f"c {c}: by itself, size 0.4, correlation time {tb}: change {ch:.2f} | {V-V1:+.3f} | {Z-Z1:+.3f} | Prop. 133: {q:+.3f}")
# two coupled capacities: right for the total, the heat moves between them
R2=20000; M=20
H=np.array([[1.,.5],[.5,.8]])
def two(B,n=2500,burn=500):          # linear held part B z (symmetric B: a force from a potential)
    z=rng.multivariate_normal([0,0],np.linalg.inv(H),R2).T; v=rng.normal(size=(2,R2)); zh=z.copy(); V=np.zeros(2); W=np.zeros(2); k=k1=0
    f=lambda z:-(H@z)+B@(z-zh)       # true force -Hz contains -Bz; held: -B zh
    F=f(z)
    for t in range(1,n+1):
        v+=eps/2*F; z+=eps/2*v; v=a*v+s*rng.normal(size=(2,R2)); z+=eps/2*v
        if t%M==0:
            if t>burn: W+=np.mean((B@(z-zh))*(z-zh),1); k1+=1
            zh=z.copy()
        F=f(z); v+=eps/2*F
        if t>burn: V+=np.mean(v*v,1); k+=1
    return V/k, W/k1/(2*gam*M*eps)
b=two(np.zeros((2,2)))[0]
for B in ([[0,.06],[.06,0]],[[.05,0],[0,0]],[[.05,-.05],[-.05,.02]]):
    V,q=two(np.array(B)); print("two coupled, held",B,": measured",(V-b).round(3),"total %.3f"%(V-b).sum(),"| Prop. 133",q.round(3),"total %.3f"%q.sum())
