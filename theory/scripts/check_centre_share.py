"""27 §27.12, X55: the noise that rounds in a share p of the steps add, (1-p)/p residual^2 + noise/p, with a constant per capacity learned on the other run, and how many calibrations the constant needs.
  check_centre_share.py DIR RHO      DIR: dumps cf_3 to cf_6 of check_centre_force_dump.jl and q.f64 (stiff direction); RHO: its width in the run (law.rho of the record)"""
import sys, numpy as np
sys.argv=['x',f'{sys.argv[1]}/cf_3,{sys.argv[1]}/cf_4',f'{sys.argv[1]}/cf_5,{sys.argv[1]}/cf_6',f'{sys.argv[1]}/q.f64',sys.argv[2]]
src=open('/p/projects/coen/esm/ESM-Sampling/theory/scripts/check_centre_force.py').read(); exec(src.split('print(f"delta')[0])
rho=float(sys.argv[4]); eps,gam=.1,.5
for p in (1,.5,.2,.1,.05,.02):
    out=[]
    for a,b in ((0,1),(1,0)):
        zf,df,nf,_=P[a]; zt,dt,nt,_=P[b]; res=dt-df.mean(0); v=(res**2).mean(0)-nt.mean(0); n=nt.mean(0); tot=(1-p)/p*v+n/p; s=((res@q)**2).mean()-(nt@(q*q)).mean(); st=rho**2*((1-p)/p*s+(nt@(q*q)).mean()/p); out.append((tot.mean(),np.quantile(tot,.99),tot.max(),st))
    o=np.mean(out,0); print(f"share {p:5.2f}: added variance of the force, constant only: mean {o[0]:.3f}, 99 % {o[1]:.2f}, largest {o[2]:.2f}, stiff direction in its own width {o[3]:.3f}; squared velocity above 1 by {eps/2/gam*o[0]:.4f}, {eps/2/gam*o[1]:.3f}, {eps/2/gam*o[2]:.3f}, {eps/2/gam*o[3]:.4f}")
# how fast a constant is learned: the first n states of a run, tried on the rest of the same run and on the other
for n in (3,10,30):
    print(n,[round(float((((P[b][1]-P[a][1][:n].mean(0))**2).mean(0)-P[b][2].mean(0)).mean()),4) for a,b in ((0,0),(0,1),(1,1),(1,0))])
