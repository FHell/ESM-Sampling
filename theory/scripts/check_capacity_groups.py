"""27 §27.11: how well simple metrics for the capacity chain fit the curvature written by check_capacity_curvature.jl.
  check_capacity_groups.py CURVATURE.bin [r]
H = N^-1 (dispatch eliminated) without the weight w of the capacities' own bounds; capacities whose bounds make up less than half of the diagonal.
r given: r H + w for all capacities instead, the curvature of the law of the capacities at the ratio r of the two temperatures (walls in the Gaussian model).
  check_capacity_groups.py CURVATURE.bin r OTHER.bin ...     the metrics are made from the first file, the curvatures are those of the others, all in units of the capacities at their own place"""
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage

def load(path):
    f = open(path, 'rb'); k, most = np.fromfile(f, np.int64, 2); N = np.fromfile(f, float, k*most).reshape(most, k)
    w, c, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; meta = [l.split() for l in open(path+'.txt')]
    S = np.linalg.inv((N+N.T)/2); return (S+S.T)/2-np.diag(w), w, c, np.array([m[0] for m in meta]), np.array([m[2] == 'unit' for m in meta])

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

H, w, c, car, unit = load(sys.argv[1]); r = float(sys.argv[2]) if len(sys.argv) > 2 else None; free = w < .5*np.diag(H+np.diag(w))
print(len(c), "capacities,", free.sum(), "away from their bounds;", "H alone, these only" if r is None else f"r H + walls, r = {r}, all")
if r is not None: H = r*H+np.diag(w); free[:] = True
for name, keep in (("units", np.where(free & unit)[0]), ("all", np.where(free)[0])):
    A = H[np.ix_(keep, keep)]; M, R, ev, vec = metrics(A); t = vec[:,-1]; p = (t[t > 0]**2).sum()
    print(f"{name}, {len(keep)}: {signs(R)}\n   stiffest direction {ev[-1]:.1f}, on one sign {100*max(p, 1-p):.1f} %, by carrier", {str(x): round(float((t[car[keep] == x]**2).sum()), 2) for x in np.unique(car[keep])}, "next", ev[-2:-9:-1].round(1), "smallest", ev[:3].round(5), "\n  ", show(M, A))
if len(sys.argv) > 3:
    M = metrics(H*c[:,None]*c[None])[0]
    for f in sys.argv[3:]:
        H2, w2, c2, _, _ = load(f); u = np.where(unit)[0]; X = H2[np.ix_(u, u)]; q = 1/np.sqrt(np.maximum(np.diag(X), 1e-300)); f2 = np.where((w2 < .5*np.diag(H2+np.diag(w2))) & unit)[0]; Y = H2[np.ix_(f2, f2)]; q = 1/np.sqrt(np.diag(Y))
        A = (r*H2+np.diag(w2))*c2[:,None]*c2[None]; print(f"\n{f}: capacities / those of the first place, 10, 50, 90 %:", np.quantile(c2/c, (.1, .5, .9)).round(2), "; units,", len(f2), "away from bounds:", signs(Y*q[:,None]*q[None]))
        print("   metric from the first place:", show(M, A)); print("   metric from here:", show(metrics(A)[0], A))
