# 31 par. 31.40, Theorem 98: resources of a network never rise together. The induction step on random networks with smooth even potentials:
# nodes i, j, l (and one more), ground, one edge e=(j,l) taken out. Checks r>=0, p'<=r, q>=0, phi'>=q along the flow on e, and that the sum
# over |z|<=b stays >=0 for every b. Exact convolutions on a grid (FFT).
#   python theory/scripts/check_reverse_rule.py SEED SECONDS FOUR TAIL CUT ZMAX     used: 1 25 0 1.2 1e-4 .8; 3 30 1 1.2 1e-4 .8
# CUT: points whose density is below CUT times the largest are left out (rounding of the FFT; the error falls with CUT)
import sys, numpy as np, time
rng=np.random.default_rng(int(sys.argv[1])); secs=float(sys.argv[2]); four=int(sys.argv[3]); TAIL=float(sys.argv[4]); CUT=float(sys.argv[5])
ZM=float(sys.argv[6]); K=(64 if not four else 32); h=(6.0/64 if not four else 6.0/32); s=np.fft.fftfreq(K,1/K)*h
n=4 if four else 3; ks=np.meshgrid(*[np.fft.fftfreq(K,1/K)]*n,indexing='ij') # integer frequencies
def pot():
    a=rng.uniform(.5,6)*rng.integers(0,2); b=rng.uniform(0,6)*rng.integers(0,2); c=rng.uniform(.3,1.5); p=rng.choice([2,4,6])
    return a*s*s+b*np.sqrt(s*s+.05)+np.abs(s/c)**p*rng.uniform(.3,2)+TAIL*s*s
i,j,l=0,1,2
edges=[(a,None) for a in range(n)]+[(a,b) for a in range(n) for b in range(a+1,n) if (a,b)!=(j,l)]
lo=dict(r=9,rp=9,q=9,fq=9,T=9,by=0); cnt=0; ppos=0; pmix=0; t=time.time()
while time.time()-t<secs:
    H=1.
    for e in edges:
        if rng.random()<.2 and e!=(i,None): continue
        w=np.fft.fft(np.exp(-pot())).real   # even weight: real transform; density of the flow times its direction
        f=ks[e[0]] if e[1] is None else ks[e[0]]-ks[e[1]]
        H=H*w[f.astype(int)%K]
    if np.ndim(H)<n: continue
    M=np.fft.ifftn(H).real
    # connected?  M must be positive around the path
    z=np.arange(0,int(ZM/h)); ix=lambda dz,di=0,dj=0,dl=0:tuple(((np.array(v)%K) if np.ndim(v) else np.full(len(z),v%K)) for v in ([di+0*z,dz+dj,-dz+dl]+([0*z] if four else [])))
    def V(di=0,dj=0,dl=0): return -np.log(np.maximum(M[ix(z,di,dj,dl)],1e-300))
    if M[ix(z)].min()<CUT*M.max(): continue
    v0=V(); p=(V(1)-V(-1))/2/h; q=(V(0,1)-V(0,-1))/2/h; vl=(V(0,0,1)-V(0,0,-1))/2/h
    r=(V(1,1)-V(1,-1)-V(-1,1)+V(-1,-1))/4/h/h; ril=(V(1,0,1)-V(1,0,-1)-V(-1,0,1)+V(-1,0,-1))/4/h/h
    c=pot()[:len(z)]; c=c-c[0]; d=np.exp(-v0-c); sc=max(np.abs(r).max(),1e-3)
    pd=np.gradient(p,h); wt=np.full(len(z),2.); wt[0]=1
    lo['r']=min(lo['r'],r.min()/sc,ril.min()/sc); lo['rp']=min(lo['rp'],((r-pd)[1:-1]/sc).min()); lo['q']=min(lo['q'],q[1:].min()); lo['fq']=min(lo['fq'],(-vl)[1:].min())
    lo['by']=max(lo['by'],np.abs((pd-(r-ril))[1:-1]).max()/sc)
    T=(wt*(r-p*q)*d).sum()/(wt*d).sum(); 
    # full answer: V of the whole network at 0 by direct convolution over the edge
    cc=np.cumsum((wt*(r-p*q)*d)); lo['T']=min(lo['T'],cc.min()/(wt*d).sum()/sc); cnt+=1; pmix+= (p[1:].min()<-1e-6); ppos+=(p[1:].max()>1e-6)
print(f"{n} nodes: {cnt} networks (price at i positive somewhere {ppos}, negative somewhere {pmix}); relative minima: r, r_l {lo['r']:.1e}; r-p' {lo['rp']:.1e}; q {lo['q']:.1e}; phi'-q {lo['fq']:.1e}; partial sums of T {lo['T']:.1e}; |p'-(r-r_l)| <= {lo['by']:.1e}")
