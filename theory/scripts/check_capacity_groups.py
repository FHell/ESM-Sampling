"""27 §27.11: how well simple metrics for the capacity chain fit the curvature written by check_capacity_curvature.jl.
  check_capacity_groups.py CURVATURE.bin [r]
H = N^-1 (dispatch eliminated) without the weight w of the capacities' own bounds; capacities whose bounds make up less than half of the diagonal.
r given: r H + w for all capacities instead, the curvature of the law of the capacities at the ratio r of the two temperatures (walls in the Gaussian model)."""
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage

f = open(sys.argv[1], 'rb'); k, most = np.fromfile(f, np.int64, 2); N = np.fromfile(f, float, k*most).reshape(most, k)
own, c, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; meta = [l.split() for l in open(sys.argv[1]+'.txt')]
car = np.array([m[0] for m in meta]); node = np.array([int(m[1]) for m in meta]); unit = np.array([m[2] == 'unit' for m in meta])
N = (N+N.T)/2; S = np.linalg.inv(N); S = (S+S.T)/2; free = own < .5*np.diag(S); H = S-np.diag(own)
if len(sys.argv) > 2: r_ = float(sys.argv[2]); H = r_*H+np.diag(own); free[:] = True; print(f'with r = {r_}')
print(f"{k} capacities, {free.sum()} away from their bounds:", {q: (int((car == q).sum()), int((free & (car == q)).sum())) for q in np.unique(car)})
# fixed capacities at their bounds: rows and columns left out; the others move freely
def report(name, keep):
    A = H[np.ix_(keep, keep)]; dg = np.diag(A); q = 1/np.sqrt(dg); R = A*q[:,None]*q[None]; m = len(R); off = R[np.triu_indices(m, 1)]
    ev, vec = np.linalg.eigh(R); top = vec[:,-1]; w = top**2; w1 = w[top > 0].sum(); w1 = max(w1, 1-w1)
    print(f"{name}: {m} capacities; pairs below -0.01: {100*(off < -.01).mean():.2f} %, smallest {off.min():.3f}, median {np.median(off):.3f}, above 0.5: {100*(off > .5).mean():.1f} %")
    print(f"   stiffest direction: {ev[-1]:.1f}, one sign {100*w1:.1f} %, by carrier", {t: round(float(w[car[keep] == t].sum()), 2) for t in np.unique(car[keep])}, "next:", ev[-2:-9:-1].round(1), "smallest:", ev[:4])
    cond = lambda B: (lambda e: (e[-1]/e[0], e[0], e[-1]))(eigh(A, B, eigvals_only=True))
    out = {'diagonal': cond(np.diag(dg))[0]}
    for g in (1, 3, 10, 30):
        if g < m: v = vec[:,-g:]; out[f'+{g} stiffest'] = cond(np.diag(dg)+(v/q[:,None]*(ev[-g:]-1))@(v/q[:,None]).T)[0]
    for scaled in (False, True):       # distances of H itself, or of the matrix scaled to diagonal 1
        X = R if scaled else A; dx = np.diag(X); D = np.maximum(dx[:,None]+dx[None]-2*X, 0)
        L = linkage(D[np.triu_indices(m, 1)], 'average'); top_h = dx.mean() if scaled else np.median(dx)
        T = np.zeros((m, m)); mem = [[i] for i in range(m)]; ht = np.zeros(2*m-1); par = np.full(2*m-1, -1)
        for a, (i, j, h, _) in enumerate(L): i, j = int(i), int(j); mem.append(mem[i]+mem[j]); ht[m+a] = h; par[i] = par[j] = m+a
        # H_ab ~ (common part): entry of a pair = mean entry of the pairs joined there; the root keeps the mean, each group adds what its members share beyond that
        lev = np.zeros(2*m-1)
        for a, (i, j, h, _) in enumerate(L): i, j = int(i), int(j); lev[m+a] = X[np.ix_(mem[i], mem[j])].mean()
        lev[:m] = dx
        for u in range(2*m-2, -1, -1):
            base = lev[par[u]] if par[u] >= 0 else 0.0; lev[u] = max(lev[u], base); add = lev[u]-base
            if u < m: add = max(add, 1e-3*dx[u])
            T[np.ix_(mem[u], mem[u])] += add
        B = T/(q[:,None]*q[None]) if scaled else T; r = cond(B); out['tree of groups'+(', scaled' if scaled else '')] = r[0]
    print("   largest / smallest eigenvalue in the metric:", {a: float(f"{b:.3g}") for a, b in out.items()})
report("units", np.where(free & unit)[0]); report("all", np.where(free)[0])
