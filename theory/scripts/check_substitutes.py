# 31 §31.40: are the net injections of the nodes of a transport network (links with limits, no voltage law) pairwise negatively correlated under a flat or log-concave law? Exact enumeration of integer flows on small complete graphs with loops.
# Law: prod_links w_l(f_l) prod_nodes m_i(q_i), q = what the links bring to node i, w and m log-concave (boxes with linear costs, or any). Random search, then hill climbing on the largest correlation and on the largest eigenvalue of the correlation matrix (at most 2 if all correlations are <= 0).
#   python theory/scripts/check_substitutes.py [seed=1] [seconds=40]                      integer flows, links and nodes any concave sequence
#   python theory/scripts/check_substitutes.py sym SEED NODES BOX SECONDS PARITY          the core claim: symmetric boxes, ground included, pointwise h(x,y) <= h(x,-y); used: 3 4 0; 3 5 1; 4 2 0; 4 3 1; 5 1 0; 5 1 1
#   python theory/scripts/check_substitutes.py lossy SEED SECONDS                         continuous: 2 nodes, 2 steps (cyclic), a store with losses that may charge and release at once
import sys, time, itertools, numpy as np
if sys.argv[1:2] == ['sym']:
    A = sys.argv[1:]
    rng=np.random.default_rng(int(A[1])); n=int(A[2]); B=int(A[3]); T=float(A[4]); par=int(A[5])
    E=list(itertools.combinations(range(n+1),2)); inner=[e for e in E if e[0]>0]; k=len(inner)
    # free coordinates: the inner edges; ground edges g_0i = outflow of i through inner edges
    F=np.array(list(itertools.product(range(-B,B+1),repeat=k)),dtype=np.int8); G=np.zeros((len(F),n),dtype=np.int16)
    for c,(i,j) in enumerate(inner): G[:,i-1]+=F[:,c]; G[:,j-1]-=F[:,c]
    t0=time.time(); worst=-9; c=0; bad=0; wp=0
    while time.time()-t0<T:
        b=rng.integers(0,B+1,k); keep=np.ones(len(F),bool)
        s=rng.integers(0,2,k) if par else None
        for q in range(k):
            keep&=np.abs(F[:,q])<=b[q]
            if par: keep&=((F[:,q]-s[q])%2==0)
        g=G[keep]
        if len(g)==0: c+=1; continue
        for _ in range(12):
            m=rng.integers(0,(n-1)*B+1,n); ok=(np.abs(g)<=m).all(axis=1); z=g[ok].astype(float); c+=1
            if len(z)<2: continue
            C=z.T@z/len(z); v=np.sqrt(np.maximum(np.diag(C),1e-300)); R=C/np.outer(v,v); off=(R-np.diag(np.diag(R))).max(); worst=max(worst,off); bad+=off>1e-9
            x,y=z[:,0].astype(int),z[:,1].astype(int); D=np.abs(z[:,:2]).max().astype(int)+1; H=np.zeros((2*D+1,2*D+1)); np.add.at(H,(x+D,y+D),1); P=H[D+1:,D+1:]; M=H[D+1:,:D][:,::-1]; wp=max(wp,(P-M).max())
    print(f"n={n} (K{n+1}), boxes to {B}, parity {par}: {c} laws, largest correlation {worst:+.5f}, violations {bad}, pointwise h(x,y)-h(x,-y) at most {wp}")
    sys.exit()
if sys.argv[1:2] == ['lossy']:
    A = sys.argv[1:]
    rng=np.random.default_rng(int(A[1])); budget=float(A[2]); n=150000
    def pts(m,r): return r.random((m,5))
    U=pts(n,rng)
    def law():
        eta=rng.choice([.95,.8,.6,.4]); H,Rr=rng.uniform(.2,2,2); F=rng.uniform(.1,2,2); E=rng.choice([.3,1,5]); lo=rng.uniform(-2,1,4); wd=rng.choice([.2,.7,2,4],4); c=rng.normal(size=4)*rng.choice([0,1,4]); return [eta,H,Rr,F,E,lo,wd,c]
    def ev(p,U):
        eta,H,Rr,F,E,lo,wd,c=p; h1,h2=U[:,0]*H,U[:,1]*H; r1=U[:,2]*Rr; f1,f2=(2*U[:,3]-1)*F[0],(2*U[:,4]-1)*F[1]; r2=eta**2*(h1+h2)-r1; ok=(r2>=0)&(r2<=Rr); dl=eta*h1-r1/eta; w=np.where(ok,np.maximum(E-np.abs(dl),0),0)
        q=np.stack([r1-h1-f1,r2-h2-f2,f1,f2],1); a=(q>=lo)&(q<=lo+wd); w=np.where(a.all(1),w,0); k=w>0
        if k.sum()<400: return None
        q,w=q[k],w[k]; L=-(q@c); w=w*np.exp(L-L.max()); s=w.sum(); ne=s*s/(w@w)
        if ne<400: return None
        w=w/s; m=w@q; C=(q*w[:,None]).T@q-np.outer(m,m); d=np.sqrt(np.diag(C)); R=C/np.outer(d,d); off=R-np.diag(np.diag(R)); return off.max()*np.sqrt(ne), off.max(), np.linalg.eigvalsh(R)[-1], ne
    t0=time.time(); top=[]; cnt=0; best=None
    while time.time()-t0<budget:
        p=law()
        if best is not None and rng.random()<.5: b=[np.copy(x) for x in best[1]]; i=rng.integers(8); b[i]=p[i]; p=b
        r=ev(p,U); 
        if r is None: continue
        cnt+=1
        if best is None or r[0]>best[0]: best=(r[0],p)
        top.append((r[0],r[1],r[2],p))
        if len(top)>400: top=sorted(top,key=lambda z:-z[0])[:12]
    top=sorted(top,key=lambda z:-z[0])[:12]; V=np.random.default_rng(999).random((3000000,5)); out=[]
    for z in top: r=ev(z[3],V); out.append((r[0],r[1],r[2]))
    print(f"{cnt} laws; the 12 with the most significant positive correlation, again on 20 times as many fresh points: largest correlation {max(o[1] for o in out):+.4f} at {max(o[0] for o in out):.1f} errors; largest eigenvalue of all {max(z[2] for z in top):.3f}")
    z=max(zip(out,top),key=lambda a:a[0][0]); print("  ",[np.round(x,3).tolist() for x in z[1][3]], z[0])
    sys.exit()
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1); T = float(sys.argv[2]) if len(sys.argv) > 2 else 40
class Net:
    def __init__(s, n, d, edges=None):
        s.n, s.d = n, d; s.E = edges or list(itertools.combinations(range(n), 2)); s.F = np.array(list(itertools.product(range(-d, d + 1), repeat=len(s.E))), dtype=np.int16)
        s.q = np.zeros((len(s.F), n), dtype=np.int16)
        for k, (i, j) in enumerate(s.E): s.q[:, i] -= s.F[:, k]; s.q[:, j] += s.F[:, k]
        s.D = np.abs(s.q).max()
    def draw(s):                                   # log-weights: linear cost and a box, or a random concave sequence
        def seq(R):
            k = np.arange(-R, R + 1)
            if rng.random() < 0.7:
                a, b = sorted(rng.integers(-R, R + 1, 2)); a, b = (a, b) if a < b or R == 0 else (max(a - 1, -R), min(b + 1, R)); y = rng.choice([0., 1.]) * rng.normal() * 1.5 * k; y[(k < a) | (k > b)] = -np.inf; return y
            inc = np.sort(rng.normal(size=2 * R) * rng.choice([.3, 1, 3]))[::-1]; return np.concatenate([[0], np.cumsum(inc)])
        return [seq(s.d) for _ in s.E], [seq(s.D) for _ in range(s.n)]
    def cov(s, p):
        w, m = p; L = np.zeros(len(s.F))
        for k in range(len(s.E)): L = L + w[k][s.F[:, k] + s.d]
        for i in range(s.n): L = L + m[i][s.q[:, i] + s.D]
        mx = L.max()
        if not np.isfinite(mx): return None
        W = np.exp(L - mx); W /= W.sum(); mu = W @ s.q; C = (s.q * W[:, None]).T @ s.q - np.outer(mu, mu); v = np.diag(C); ok = v > 1e-9
        if ok.sum() < 2: return None
        R = C[np.ix_(ok, ok)] / np.sqrt(np.outer(v[ok], v[ok])); off = R - np.diag(np.diag(R)); return off.max(), np.linalg.eigvalsh(R)[-1]
def run(name, net, budget):
    best = [(-9, None), (-9, None)]; t0 = time.time(); c = 0
    while time.time() - t0 < budget:
        k = c % 2; climb = best[k][1] is not None and rng.random() < 0.7; new = net.draw()
        if climb:
            w, m = ([x.copy() for x in y] for y in best[k][1]); nw, nm = new
            for _ in range(rng.integers(1, 3)):
                z = rng.integers(len(w) + len(m))
                if z < len(w): w[z] = nw[z]
                else: m[z - len(w)] = nm[z - len(w)]
            new = (w, m)
        r = net.cov(new); c += 1
        if r is None: continue
        for h in (0, 1):
            if r[h] > best[h][0]: best[h] = (r[h], new)
    print(f"{name}: {c} laws, largest correlation {best[0][0]:+.4f}, largest eigenvalue {best[1][0]:.3f}", flush=True); return best
nets = [("path of 3 (tree)", Net(3, 4, [(0, 1), (1, 2)])), ("triangle, flows -4..4", Net(3, 4)), ("ring of 4, -3..3", Net(4, 3, [(0, 1), (1, 2), (2, 3), (0, 3)])), ("ring with a chord, -2..2", Net(4, 2, [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)])), ("all of 4, -2..2", Net(4, 2))]
for nm, net in nets:
    b = run(nm, net, T / len(nets))
    if b[0][0] > 1e-9: w, m = b[0][1]; print("   links " + "; ".join(f"{e}: " + " ".join(f"{x:.2g}" for x in y) for e, y in zip(net.E, w))); print("   nodes " + "; ".join(" ".join(f"{x:.2g}" for x in y) for y in m))
