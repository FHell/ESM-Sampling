"""27 §27.11: how well simple metrics for the capacity chain fit the curvature written by check_capacity_curvature.jl.
  check_capacity_groups.py CURVATURE.bin [r]
H = N^-1 (dispatch eliminated) without the weight w of the capacities' own bounds; capacities whose bounds make up less than half of the diagonal.
r given: r H + w for all capacities instead, the curvature of the law of the capacities at the ratio r of the two temperatures (walls in the Gaussian model).
  check_capacity_groups.py states CENTRE.bin A1.bin A2.bin A3.bin B1.bin B2.bin B3.bin     in the coordinate of the chain (27 §27.10), r = 1e-3, beta = 4e-5: metrics from the centre, and from the mean of one run's states for those of the other
  check_capacity_groups.py assemble CURVATURE.bin Q     puts together the parts of `check_capacity_curvature.jl … part=i/Q`
  check_capacity_groups.py two CENTRE.bin STATE.bin ...      the curvature in two parts, H(s) = P + diag(nu / c^2): P shared by all, nu local; both from the centre alone, tried at the states, with r and beta as above"""
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage

def load(path):
    f = open(path, 'rb'); k, most = np.fromfile(f, np.int64, 2); N = np.fromfile(f, float, k*most).reshape(most, k)
    w, c, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; meta = [l.split() for l in open(path+'.txt')]
    S = np.linalg.inv((N+N.T)/2); return (S+S.T)/2-np.diag(w), w, c, np.array([m[0] for m in meta]), np.array([m[2] == 'unit' for m in meta]), cost

def tree(X):
    """X with diagonal 1. Groups by average linkage of d = 2 - 2 X; an entry of the tree matrix is the mean entry of X between the two groups that join there"""
    m = len(X); dx = np.diag(X); D = np.maximum(dx[:,None]+dx[None]-2*X, 0); L = linkage(D[np.triu_indices(m, 1)], 'average')
    mem = [[i] for i in range(m)]; par = np.full(2*m-1, -1); lev = np.zeros(2*m-1); lev[:m] = dx; T = np.zeros((m, m))
    for a, (i, j, h, _) in enumerate(L): i, j = int(i), int(j); mem.append(mem[i]+mem[j]); par[i] = par[j] = m+a; lev[m+a] = X[np.ix_(mem[i], mem[j])].mean()
    for u in range(2*m-2, -1, -1):
        base = lev[par[u]] if par[u] >= 0 else 0.0; lev[u] = max(lev[u], base); add = lev[u]-base
        T[np.ix_(mem[u], mem[u])] += max(add, 1e-3) if u < m else add
    return T

def metrics(A):
    q = 1/np.sqrt(np.diag(A)); R = A*q[:,None]*q[None]; ev, vec = np.linalg.eigh(R); out = {'diagonal': np.eye(len(A))}
    for g in (1, 3, 10, 30):
        if g < len(A): out[f'+{g} stiffest'] = np.eye(len(A))+(vec[:,-g:]*(ev[-g:]-1))@vec[:,-g:].T
    out['tree of groups'] = tree(R); return {a: B/(q[:,None]*q[None]) for a, B in out.items()}, R, ev, vec
def ratio(A, B): e = eigh(A, B, eigvals_only=True); return e[-1]/e[0]
def signs(R): off = R[np.triu_indices(len(R), 1)]; return f"pairs below -0.01: {100*(off < -.01).mean():.2f} %, smallest {off.min():.3f}, median {np.median(off):.3f}, above 0.5: {100*(off > .5).mean():.1f} %"
show = lambda M, A: "largest / smallest eigenvalue in the metric: "+", ".join(f"{a} {ratio(A, B):.3g}" for a, B in M.items())

if sys.argv[1] == 'assemble':
    out, q = sys.argv[2], int(sys.argv[3]); N = None
    for i in range(1, q+1):
        f = open(f'{out}.part{i}of{q}', 'rb'); k, done = np.fromfile(f, np.int64, 2); head = np.fromfile(f, float, 5*k); js = range(i-1, k, q); assert done == len(js), f'part {i}: {done} of {len(js)} columns'
        if N is None: N = np.zeros((k, k)); first = head
        print(f'part {i}: other numbers than part 1 to {np.nanmax(np.abs(head-first)/np.maximum(np.abs(first), 1e-300)):.1e}'); N[list(js)] = np.fromfile(f, float, k*done).reshape(done, k)
    s = np.sqrt(np.diag(N)); print(f'{k} columns, largest asymmetry {np.abs(N-N.T).__truediv__(s[:,None]*s[None]).max():.1e} of the diagonal'); g = open(out, 'wb'); np.array([k, k]).tofile(g); N.tofile(g); first.tofile(g); sys.exit()
if sys.argv[1] == 'two':
    r, beta = 1e-3, 4e-5; H, _, c0, car, unit, cost = load(sys.argv[2]); k = len(c0); Z = [load(f) for f in sys.argv[3:]]; q = 1/np.sqrt(np.diag(H)); R = H*q[:,None]*q[None]; np.fill_diagonal(R, 0)
    p = R.max(1)*np.diag(H); nu = (np.diag(H)-p)*c0**2; P = H-np.diag(np.diag(H))+np.diag(p); q = 1/np.sqrt(p); Pt = tree(P*q[:,None]*q[None])/(q[:,None]*q[None])      # shared part of a diagonal entry: its largest scaled coupling to another capacity
    off = np.array([z[0] for z in Z]); iu = np.triu_indices(k, 1); big = np.abs(H[iu]) > 1e-2*np.sqrt(np.outer(np.diag(H), np.diag(H)))[iu]; print("couplings above 0.01:", big.sum(), "; largest over smallest among the states, 10, 50, 90 %:", np.quantile(off.max(0)[iu][big]/np.maximum(off.min(0)[iu][big], 1e-30), (.1, .5, .9)).round(2))
    C = np.array([z[2] for z in Z]); d = np.array([np.diag(z[0]) for z in Z]); sp = lambda y: float(np.quantile(y.max(0)/y.min(0), .5).round(1))
    for x in np.unique(car): b = car == x; print(f"  {x}: largest over smallest among the states, median: capacity {sp(C[:,b])}, H_ii {sp(d[:,b])}, H_ii c^2 {sp((d*C**2)[:,b])}; shared part of H_ii at the centre {np.median((p/np.diag(H))[b]):.2f}")
    w = 1/(r*beta*cost); res = {}
    for f, (H2, _, c, _, _, _) in zip(sys.argv[3:], Z):
        W = np.diag(1/(c+w)**2); A = r*H2+W; loc = r*np.diag(nu/c**2)+W; here = np.diag(np.diag(A)); qh = 1/np.sqrt(np.diag(A)); ev, vec = np.linalg.eigh(A*qh[:,None]*qh[None]); one = (np.eye(k)+(ev[-1]-1)*np.outer(vec[:,-1], vec[:,-1]))/(qh[:,None]*qh[None])
        for x, B in (('diagonal, from the state itself', here), ('that and its stiffest direction', one), ('centre: P + local part', r*P+loc), ('centre: tree of P + local part', r*Pt+loc)): res.setdefault(x, []).append(np.sqrt(ratio(A, B)))
    print("root of largest / smallest eigenvalue at each state:"); [print("  ", x, np.array(v).round(1)) for x, v in res.items()]; sys.exit()
if sys.argv[1] == 'states':
    r, beta = 1e-3, 4e-5
    def chain(path):
        H, _, c, car, unit, cost = load(path); w = 1/(r*beta*cost); g = 1-np.exp(-c/w); return r*H*g[:,None]*g[None]+np.diag(1/(c+w)**2), H, unit, car, c
    X = [chain(f) for f in sys.argv[2:9]]; means = [sum(X[a][0] for a in q)/3 for q in ((1, 2, 3), (4, 5, 6))]; M0 = metrics(X[0][0])[0]; tab = {}
    for a, (A, H, unit, car, c) in enumerate(X):
        u = np.where(unit)[0]; q = 1/np.sqrt(np.diag(H)); R = (H*q[:,None]*q[None])[np.ix_(u, u)]; Au = A[np.ix_(u, u)]; qu = 1/np.sqrt(np.diag(Au)); ev, vec = np.linalg.eigh(Au*qu[:,None]*qu[None]); t = vec[:,-1]; p = (t[t > 0]**2).sum()
        print(('centre' if a == 0 else f'state {a}')+f": units: {signs(R)}; stiffest direction {ev[-1]:.1f}, on one sign {100*max(p, 1-p):.1f} %, next", ev[-2:-6:-1].round(1), {str(x): round(float((t[car[u] == x]**2).sum()), 2) for x in np.unique(car[u])})
        rows = {'from here': metrics(A)[0], 'from the centre': M0}
        if a: rows["from the other run's three states"] = metrics(means[1 if a <= 3 else 0])[0]
        for b, M in rows.items():
            print("   metric", b+":", show(M, A))
            if a: [tab.setdefault((b, x), []).append(ratio(A, B)) for x, B in M.items()]
    print("\nmedian over the six states (root of it):"); [print("  ", b, x, f"{np.median(v):.3g} ({np.sqrt(np.median(v)):.1f}); all:", np.array(v).round(0)) for (b, x), v in tab.items()]
    sys.exit()
H, w, c, car, unit, _ = load(sys.argv[1]); r = float(sys.argv[2]) if len(sys.argv) > 2 else None; free = w < .5*np.diag(H+np.diag(w))
print(len(c), "capacities,", free.sum(), "away from their bounds;", "H alone, these only" if r is None else f"r H + walls, r = {r}, all")
if r is not None: H = r*H+np.diag(w); free[:] = True
for name, keep in (("units", np.where(free & unit)[0]), ("all", np.where(free)[0])):
    A = H[np.ix_(keep, keep)]; M, R, ev, vec = metrics(A); t = vec[:,-1]; p = (t[t > 0]**2).sum()
    print(f"{name}, {len(keep)}: {signs(R)}\n   stiffest direction {ev[-1]:.1f}, on one sign {100*max(p, 1-p):.1f} %, by carrier", {str(x): round(float((t[car[keep] == x]**2).sum()), 2) for x in np.unique(car[keep])}, "next", ev[-2:-9:-1].round(1), "smallest", ev[:3].round(5), "\n  ", show(M, A))
