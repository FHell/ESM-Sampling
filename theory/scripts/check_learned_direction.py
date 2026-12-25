# Can the stiff direction of the capacities (the sum of gas, theory/27 par. 27.10) be learned from a run without naming it? Learned on parts of each of two runs, judged on the late parts of both together (forces and positions; mixed coordinate).
#   python -I check_learned_direction.py DIR      DIR written by extract_capacity_record.jl
import numpy as np, sys
D=sys.argv[1]; tab=[l.split() for l in open(D+"/caps.txt")]; car=np.array([t[0] for t in tab]); cost,K=(np.array([float(t[j]) for t in tab]) for j in (4,5)); rb=float(tab[0][6]); n=len(tab); r=1e-3; w=1/(rb*cost)
rd=lambda s,f: np.fromfile(f"{D}/{s}_{f}.f64").reshape(-1,n); Z={};F={};N={}
for s in ("E68","big"):
    k=rd(s,"kap"); x=k/w; g=1-np.exp(-x); Z[s]=w*(x+np.log1p(-np.exp(-x))); F[s]=g*(r*rd(s,"s")-rb*K)+(1-g)/w; N[s]=(rd(s,"noise")*g*r)**2/3
def fc(s,a,b): f=F[s][a:b]; return f.T@f/len(f)-np.diag(N[s][a:b].mean(0))
def stiff(s,a,b,m,passes=1):
    sp=Z[s][a:b].std(0); I=fc(s,a,b); W,V=np.linalg.eigh(I*np.outer(sp,sp)); return sp,W[::-1][:m],V[:,::-1][:,:m]
P=np.concatenate([Z[s][167:] for s in Z]); C=np.cov(P.T); IT=(fc("E68",167,501)+fc("big",167,501))/2; sp0=np.sqrt(np.diag(C)); a_gas=(car=="gas").astype(float)
def score(L): X=np.linalg.inv(L); a=np.linalg.eigvalsh(X@C@X.T)[-1]**.5; b=np.linalg.eigvalsh(L.T@IT@L)[-1]**.5; return a,b
def build(D_,Q,rho): return np.diag(D_)@(np.eye(n)-(Q*(1-rho))@Q.T)
print("sum of gas by hand: softest %.1f x steepest %.1f"%score(build(sp0,(lambda q:(q/np.linalg.norm(q))[:,None])(sp0*a_gas),np.array([.09]))),"; own spreads only: %.1f x %.1f"%score(np.diag(sp0)))
u={}
for s in Z:
    for a,b in ((50,167),(167,334),(167,501)):
        sp,W,V=stiff(s,a,b,8); u[s,a,b]=V[:,0]; q=sp*a_gas; q/=np.linalg.norm(q)
        for m in (1,2,3):
            x=((Z[s][a:b]/sp)@V[:,:m]).std(0); rho=np.minimum((x/np.sqrt(W[:m]))**.5,1); e="  %d learned: softest %.1f x steepest %.1f"%((m,)+score(build(sp0,V[:,:m],rho))); print((f"{s} steps {a}-{b}: frequencies {np.round(np.sqrt(W[:5]),1)}, first is the gas sum to {abs(q@V[:,0]):.2f}, share of gas {(V[car=='gas',0]**2).sum():.2f}, rho {rho[0]:.2f};" if m==1 else "")+e)
print("agreement of the first direction between the runs", [round(abs(float(u["E68",a,b]@u["big",a,b])),2) for a,b in ((50,167),(167,334),(167,501))])
