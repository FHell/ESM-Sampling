"""theory/31 par. 31.22: levels of a ring of steps, energy sum |l_t - l_(t+1)|^2_(F_t) + |l_t|^2_(Lam_t). Block elimination as usual (D = F_t + F_(t-1) + Lam_t, Schur complements by subtraction) and
with the block row sums carried along (nothing is subtracted): error of a level that is constant all year (the answer to its force is known: 1). One step has a stiff direction of weight w.
  python -I theory/scripts/check_row_sums.py"""
import numpy as np
rng = np.random.default_rng(5)
def ring(b, T, w): F = [(lambda q: q.T @ q)(rng.normal(size=(b, b))) for _ in range(T)]; v = rng.normal(size=b); F[3] = F[3] + w * np.outer(v, v); return F, 10 ** rng.uniform(-6, 0, (T, b)) * 10 ** rng.uniform(-2, 0, b)
def rounds(T):
    r = list(range(T)); out = []
    while len(r) > 1: out.append([(r[i], r[i - 1], r[(i + 1) % len(r)]) for i in range(1, len(r), 2)]); r = r[::2]
    return out, r[0]
def usual(F, L, c):
    T = len(F); D = [F[t] + F[t - 1] + np.diag(L[t]) for t in range(T)]; K = [f.copy() for f in F]; R, k = rounds(T); c = [x.copy() for x in c]; H = {}; X = {}
    for g in R:
        for p, l, r in g:
            i = np.linalg.inv; h = np.linalg.solve; A, B = K[l].copy(), K[p].copy(); H[p] = D[p]; X[p] = (A, B)
            if l == r: D[l] = D[l] - (A + B.T) @ h(D[p], (A + B.T).T); c[l] = c[l] + (A + B.T) @ h(D[p], c[p])
            else: D[l] = D[l] - A @ h(D[p], A.T); D[r] = D[r] - B.T @ h(D[p], B); c[l] = c[l] + A @ h(D[p], c[p]); c[r] = c[r] + B.T @ h(D[p], c[p]); K[l] = A @ h(D[p], B)
    x = [None] * T; x[k] = np.linalg.solve(D[k], c[k])
    for g in R[::-1]:
        for p, l, r in g: x[p] = np.linalg.solve(H[p], c[p] + X[p][0].T @ x[l] + X[p][1] @ x[r])
    return x
def sums(F, L, c):
    T = len(F); g_ = [np.diag(l) for l in L]; K = [f.copy() for f in F]; R, k = rounds(T); c = [x.copy() for x in c]; H = {}; X = {}; h = np.linalg.solve
    for g in R:
        for p, l, r in g:
            A, B = K[l].copy(), K[p].copy(); M = g_[p] + A.T + B; M = (M + M.T) / 2; H[p] = M; X[p] = (A, B); s = h(M, g_[p])
            g_[l] = g_[l] + A @ s; g_[r] = g_[r] + B.T @ s; c[l] = c[l] + A @ h(M, c[p]); c[r] = c[r] + B.T @ h(M, c[p]); K[l] = A @ h(M, B)
    x = [None] * T; x[k] = h(g_[k], c[k])
    for g in R[::-1]:
        for p, l, r in g: x[p] = h(H[p], c[p] + X[p][0].T @ x[l] + X[p][1] @ x[r])
    return x
b, T = 4, 9; print("b = 4, T = 9; largest error of the answer to a constant level of 1, over all stores; median of 20 rings")
for w in (1e2, 1e6, 1e10, 1e14):
    e = []
    for _ in range(20):
        F, L = ring(b, T, w); o = []
        for f in (usual, sums): o.append(max(max(abs(x - np.eye(b)[i]).max() for x in f(F, L, [L[t] * np.eye(b)[i] for t in range(T)])) for i in range(b)))
        e.append(o)
    a = np.median(e, axis=0); print(f"  stiff direction {w:.0e}: usual {a[0]:.1e}, row sums {a[1]:.1e}")
