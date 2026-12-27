"""31 §31.43 (Lemma 107, Props. 108, 109): for h = f * g on the plane, f = e^-V, g = e^-W, -d_e d_e log h (z) = J(e) = min over fields theta of E[theta'V''theta + (e-theta)'W''(e-theta) + |grad theta|^2], law of u: f(u) g(z-u).
Solved on a grid by finite differences for random V, W of one-dimensional pieces v(x + lam y); compared with second differences of log h; J of the folded field against J(1,-1); corners counted.   check_plane_energy.py [CASES [GRID]]"""
import sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
cases = int(sys.argv[1]) if len(sys.argv) > 1 else 12; n = int(sys.argv[2]) if len(sys.argv) > 2 else 110; rng = np.random.default_rng(3); g = np.linspace(-5.5, 5.5, n); dx = g[1]-g[0]; X, Y = np.meshgrid(g, g, indexing='ij')
def pot():      # sum of a softplus-like convex function of x + lam y, lam >= 0, and a weak bowl: V_xy >= 0
    k = 3; lam = np.exp(rng.normal(0, 1.2, k)); a = rng.uniform(.3, 2, k); s = rng.uniform(1, 4, k); c = rng.uniform(-1.5, 1.5, k); nrm = np.sqrt(1+lam**2)
    V = lambda x, y: sum(ai*np.logaddexp(si*((x+l*y)/m-ci), -si*((x+l*y)/m-ci))/si for ai, si, ci, l, m in zip(a, s, c, lam, nrm))+.12*(x*x+y*y)
    def H(x, y):
        q = [ai*si/np.cosh(si*((x+l*y)/m-ci))**2/m**2 for ai, si, ci, l, m in zip(a, s, c, lam, nrm)]; return sum(q)+.24, sum(l*t for l, t in zip(lam, q)), sum(l*l*t for l, t in zip(lam, q))+.24
    return V, H
def lap(p):      # form of sum of p |grad|^2 on the grid
    N = n*n; idx = np.arange(N).reshape(n, n); rows = []
    for a, b, w in ((idx[:-1], idx[1:], (p[:-1]+p[1:])/2), (idx[:,:-1], idx[:,1:], (p[:,:-1]+p[:,1:])/2)):
        a, b, w = a.ravel(), b.ravel(), w.ravel()/dx**2; rows.append(sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(N, N)))
    return (rows[0]+rows[1]).tocsr()
fold = lambda t: np.where(t < 0, -t, np.where(t > 1, 2-t, t)); worst = 0; never = 0; bad = 0; low_bad = 0
for case in range(cases):
    V, HV = pot(); W, HW = pot(); z = rng.uniform(-1.5, 1.5, 2); p = np.exp(-V(X, Y)-W(z[0]-X, z[1]-Y)); p /= p.sum(); p = np.maximum(p, 1e-12); a, b = HV(X, Y), HW(z[0]-X, z[1]-Y); L = lap(p); D = lambda q: sp.diags((p*q).ravel())
    A = sp.bmat([[L+D(a[0]+b[0]), D(a[1]+b[1])], [D(a[1]+b[1]), L+D(a[2]+b[2])]]).tocsc(); F = sl.splu(A)
    def J(th, e): t1, t2 = th; r1, r2 = e[0]-t1, e[1]-t2; return (p*(a[0]*t1**2+2*a[1]*t1*t2+a[2]*t2**2+b[0]*r1**2+2*b[1]*r1*r2+b[2]*r2**2)).sum()+t1.ravel()@(L@t1.ravel())+t2.ravel()@(L@t2.ravel())
    def field(e): x = F.solve(np.r_[(p*(b[0]*e[0]+b[1]*e[1])).ravel(), (p*(b[1]*e[0]+b[2]*e[1])).ravel()]); return x[:n*n].reshape(n, n), x[n*n:].reshape(n, n)
    lh = lambda zz: np.log(np.exp(-V(X, Y)-W(zz[0]-X, zz[1]-Y)).sum()); d = .05; out = []
    for e in ((1, 1), (1, -1)): e = np.array(e, float); th = field(e); out.append((J(th, e), -(lh(z+d*e)-2*lh(z)+lh(z-d*e))/d**2, th))
    t1, t2 = out[0][2]; corner = p[((t1 > 1) & (t2 < 0)) | ((t1 < 0) & (t2 > 1))].sum(); comp = J((fold(t1), -fold(t2)), (1, -1)); err = max(abs(o[0]-o[1])/o[1] for o in out); worst = max(worst, err); never += corner == 0; bad += comp > out[0][0]*(1+1e-9)
    t1, t2 = field(np.array([1., 0.])); up = t2 > 0; low = (p*np.where(up, a[1]*t1+a[2]*t2, b[1]*(1-t1)-b[2]*t2)).sum(); mixed = (out[0][1]-out[1][1])/4; neg = (p*np.where(up, a[1]*np.minimum(t1, 0), b[1]*np.minimum(1-t1, 0))).sum(); low_bad += low > mixed*(1+2e-3)+1e-3
    c9 = p[(up & (t1 < 0)) | (~up & (t1 > 1))].sum(); print(f"mixed derivative {mixed:.4f} >= {low:.4f} (Prop. 109; circles take {neg:.4f}, weight of their corners {c9:.1e}) |", end=' ')
    print(f"J(1,1) {out[0][0]:.4f} (direct {out[0][1]:.4f}), J(1,-1) {out[1][0]:.4f} ({out[1][1]:.4f}), folded field {comp:.4f}, weight of the corners {corner:.1e}, shares {t1.min():.2f}..{t1.max():.2f}, {t2.min():.2f}..{t2.max():.2f}")
print(f"largest relative difference of the two ways {worst:.1e}; no corner in {never} of {cases}; folded field worse than J(1,1) in {bad}; bound of Prop. 109 above the truth in {low_bad}")
