# X65: how far the mean of v^2 along one direction scatters in a sound chain over 100 or 1 500 steps (one oscillator, BAOAB), and how often it passes a limit.      python -I check_direction_noise.py      (15 s)
import numpy as np
rng=np.random.default_rng(3); gam=.5; R=40000
for eps,n,ws in ((.1,100,(1.,2.8,4.5)),(.05,100,(2.8,)),(.1,1500,(2.8,))):
    for w in ws:
        a=np.exp(-gam*eps); s=np.sqrt(1-a*a); r=R if n==100 else 4000; z=rng.normal(size=r)/w; v=rng.normal(size=r); m=np.zeros(r); b=np.zeros((10,r))
        for t in range(-150,n):
            v+=-eps/2*w*w*z; z+=eps/2*v; v=a*v+s*rng.normal(size=r); z+=eps/2*v; v+=-eps/2*w*w*z
            if t>=0: m+=v*v; b[min(9,t*10//n)]+=v*v*10/n
        m/=n; e=b.std(0,ddof=1)/np.sqrt(10); print(f"eps {eps}, {n} steps, frequency left {w}: mean {m.mean():.3f}, scatter {m.std():.2f}, error by ten blocks {e.mean():.2f} | above 1.3: {np.mean(m>1.3):.3f}; above 1.3 + 2 own errors: {np.mean(m>1.3+2*e):.3f}; above 2: {np.mean(m>2):.3f}; 2.5: {np.mean(m>2.5):.4f}")
