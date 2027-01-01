# theory/43 §43.5 (i), Lemma 181: where the year's elimination loses its digits, and the cure.  H_t e_t + g_t - k g_(t+1) = f_t,  e_t - k e_(t-1) - Q_t g_t = q_t;  e levels, g their prices, Q_t = C_t w_t C_t', w squared room of the flows.
#   now:        Q_t added up in double in units of the levels, W = k X k + Q = L L', X = L (I + L' H L)^-1 L'; prices as n - H e
#   own flows:  the same in units of the step's loosest flows: B a basis of them, V = (C_B w_B^1/2)^-1, V Q V' = I + E E', W' = V Q V' + (V k Y)(V k Y)', L = V^-1 L'
#   two stages: own flows, and the loose limits b taken in by the levels, P = L (I + L_b' H_b L_b)^-1 L', then the tight ones a by their prices, S = 1/H_a + P_aa
# Networks with wide flows inside, crossings between kinds and ways out narrower by c decades; starts given. Error after each pass: energy norm against long double.    python3 -I theory/scripts/check_own_flows.py [STEPS=10]   (2 s)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import sys
import numpy as np
LD = np.longdouble; rng = np.random.default_rng(4); T = int(sys.argv[1]) if len(sys.argv) > 1 else 10; R, K = 8, 4; n = R * K; k = np.where(np.arange(n) % K == 0, 1.0, 0.999)
def chol(A):
    n = len(A); L = np.zeros_like(A)
    for j in range(n):
        p = A[j, j] - L[j, :j] @ L[j, :j]
        if not p > 0: raise np.linalg.LinAlgError
        L[j, j] = np.sqrt(p); L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L
def low(L, B):                                    # L^-1 B
    X = np.array(B)
    for j in range(len(L)): X[j] = (X[j] - L[j, :j] @ X[:j]) / L[j, j]
    return X
up = lambda L, B: low(L[::-1, ::-1].T, B[::-1])[::-1]  # L'^-1 B
def scaled(W): d = np.sqrt(np.diag(W)); L = chol(W / np.outer(d, d)); return d[:, None] * L, float(np.diag(L).min() ** 2)
def basis(A):                                     # rows of A (flows x levels), largest first: elimination with pivots by size
    A = A.copy(); o = np.arange(len(A))
    for j in range(A.shape[1]): i = j + int(np.argmax(np.abs(A[j:, j]))); A[[j, i]] = A[[i, j]]; o[[j, i]] = o[[i, j]]; A[j + 1:] -= np.outer(A[j + 1:, j] / A[j, j], A[j])
    return o[:A.shape[1]], o[A.shape[1]:]
def problem(c, loose):                            # flows as columns; kinds 0 and 1 have open networks
    C = []; w = []; u = lambda a, b: LD(10) ** LD(rng.uniform(a, b))
    for _ in range(T):
        c_, w_ = [], []
        def flow(size, *ends): x = np.zeros(n); [x.__setitem__(i, y) for i, y in ends]; c_.append(x); w_.append(size)
        for i in range(K):
            for r in range(R): flow(u(-1, 0) if i < 2 else u(-c, -c / 2), (r * K + i, 1.0), ((r + 1) % R * K + i, -1.0))
        for r in range(R):
            for i in range(K): flow(u(-c, -c + 2), (r * K + i, 0.7), (r * K + (i + 1) % K, -1.0)); flow(u(-c, -c + 2), (r * K + i, 1.0))
        C.append(np.array(c_).T); w.append(np.array(w_))
    return C, w, [np.array([u(-loose, -loose + 2) if i % K == 0 else u(-3, c) for i in range(n)]) for _ in range(T)]
def form(way, C, w, H, k, ty=np.float64, caps=None):
    grown = None if caps is None else np.eye(caps[0][0].shape[1], dtype=ty) * ty(1e-6); M = 0
    I = np.eye(n, dtype=ty); h = [x.astype(ty) for x in H]; kk = k.astype(ty); Y = None; kept = []; least = 1.0
    for t in range(T):
        c, r = C[t].astype(ty), np.sqrt(w[t]).astype(ty)
        if way == "now": W = (c * r) @ (c * r).T + (kk[:, None] * (Y @ Y.T) * kk if t else 0); L, x = scaled(W)
        else:
            B, N = basis((C[t] * np.sqrt(w[t]).astype(float)).T); inv = np.round(np.linalg.inv(C[t][:, B]), 14).astype(ty); E = (inv @ c[:, N]) * r[N] / r[B][:, None]; W = I + E @ E.T
            if t: P = (inv @ (kk[:, None] * Y)) / r[B][:, None]; W = W + P @ P.T
            L, x = scaled(W); L = c[:, B] @ (r[B][:, None] * L)
        least = min(least, x); G = chol(I + (L.T * h[t]) @ L); Y = low(G, L.T).T; X = Y @ Y.T
        if caps is not None: P0 = kk[:, None] * M + caps[0][t].astype(ty) if t else caps[0][t].astype(ty); D = caps[1][t].astype(ty) - P0; M = P0 + Y @ (Y.T @ (h[t][:, None] * D))      # capacities' rows: always in units of the levels
        if way != "two stages":
            if caps is not None: q = np.sqrt(h[t])[:, None]; G = low(chol(I + q * (L @ L.T) * q.T), q * D); grown = grown + G.T @ G
            kept.append((X,)); continue
        tight = h[t] * np.sum(L * L, 1) > 1 if RULE == "W" else h[t] * np.diag(X) > 0.5; a, b = np.flatnonzero(tight), np.flatnonzero(~tight); P = low(chol(I + (L[b].T * h[t][b]) @ L[b]), L.T).T; kept.append((P[b] @ P[b].T, P[b] @ P[a].T, scaled(P[a] @ P[a].T + np.diag(1 / h[t][a]))[0], a, b))
        if caps is not None: q = np.sqrt(h[t][b])[:, None]; G = low(chol(np.eye(len(b), dtype=ty) + q * (L[b] @ L[b].T) * q.T), q * D[b]); J = low(kept[-1][2], D[a] - kept[-1][1].T @ (h[t][b][:, None] * D[b])); grown = grown + G.T @ G + J.T @ J
    def give(t, r):                               # from r = n - H p: what the level adds to p, and the price n - H e
        if len(kept[t]) == 1: d = kept[t][0] @ r; return d, r - h[t] * d
        Pb, Pba, F, a, b = kept[t]; d = np.empty(n, ty); g = np.empty(n, ty); g[a] = up(F, low(F, r[a] / h[t][a] - Pba.T @ r[b])); d[a] = (r[a] - g[a]) / h[t][a]; d[b] = Pb @ r[b] + Pba @ g[a]; g[b] = r[b] - h[t][b] * d[b]; return d, g
    def solve(f, g):
        m = None; p = [None] * T; e = [None] * T; pr = [None] * T; nx = np.zeros(n, ty)
        for t in range(T): p[t] = (kk * m if t else 0) + g[t]; m = p[t] + give(t, f[t] - h[t] * p[t])[0]
        for t in range(T - 1, -1, -1): d, nx = give(t, f[t] + kk * nx - h[t] * p[t]); e[t] = p[t] + d; pr[t] = nx
        return e, pr
    return solve, least, grown
RULE = sys.argv[2] if len(sys.argv) > 2 else "W"      # tight: H_i W_ii > 1 ("W") or H_i X_ii > 1/2 ("X")
for c, loose in ((8, 8), (10, 8), (12, 12), (14, 12)):
    C, w, H = problem(c, loose); kl = k.astype(LD); Q = [(x.astype(LD) * y) @ x.T for x, y in zip(C, w)]; S = [(lambda Y: Y.T @ Y)(low(chol(x), np.eye(n, dtype=LD))) for x in Q]; zero = [np.zeros(n, LD)] * T; f = [rng.standard_normal(n) * np.sqrt(H[t] + np.diag(S[t]) * 1e-3) for t in range(T)]
    def left(e, g): return [f[t] - H[t] * e[t] - g[t] + (kl * g[t + 1] if t + 1 < T else 0) for t in range(T)], [-e[t] + (kl * e[t - 1] if t else 0) + Q[t] @ g[t] for t in range(T)]
    def energy(e): d = [e[t] - (kl * e[t - 1] if t else 0) for t in range(T)]; return np.sqrt(float(sum(d[t] @ (S[t] @ d[t]) + e[t] @ (H[t] * e[t]) for t in range(T))))
    ex, gx = zero, zero; exact, _, _ = form("now", C, w, H, kl, LD)
    for _ in range(7): a, b = exact(*left(ex, gx)); ex = [x + y for x, y in zip(ex, a)]; gx = [x + y for x, y in zip(gx, b)]
    e0 = energy(ex); print(f"crossings narrower by up to {c} decades, loosest stores 1e-{loose}, {T} steps (reference stands to {energy(a) / e0:.0e})")
    for way in ("now", "own flows", "two stages"):
        try: solve, least, _ = form(way, C, w, H, k)
        except np.linalg.LinAlgError: print(f"   {way:10s}: breaks down"); continue
        e, g = zero, zero; out = []
        for _ in range(5): r1, r2 = left(e, g); a, b = solve([x.astype(float) for x in r1], [x.astype(float) for x in r2]); e = [x + y for x, y in zip(e, a)]; g = [x + y for x, y in zip(g, b)]; out.append(energy([x - y for x, y in zip(e, ex)]) / e0)
        print(f"   {way:10s}: " + " ".join(f"{x:.0e}" for x in out) + f"   (smallest pivot {least:.0e})")
    # the capacities' matrix (Lemma 177, the levels' part): 12 capacities, each moving some flows of every step; some tight levels are the tops of stores that can grow. Error against long double, in units of the matrix itself
    nk = 12; B_ = [C[t] @ (rng.random((C[t].shape[1], nk)) * (rng.random((C[t].shape[1], nk)) < 0.1)) for t in range(T)]; F_ = [(rng.random((n, nk)) < 1 / nk) * (H[t] > 1)[:, None] * 1.0 for t in range(T)]; G = form("now", C, w, H, kl, LD, (B_, F_))[2]; l = scaled(G)[0]; out = []
    for way in ("now", "own flows", "two stages"):
        try: x = form(way, C, w, H, k, caps=(B_, F_))[2] - G; out.append(f"{way} {np.linalg.norm(low(l, low(l, x).T).astype(float), 2):.0e}")
        except np.linalg.LinAlgError: out.append(way + " breaks down")
    print("   capacities' matrix: " + ", ".join(out))
