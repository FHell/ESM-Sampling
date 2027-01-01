# theory/43 §43.5 (d): which form of the year's elimination keeps its digits?  H_t e_t + g_t - k g_(t+1) = f_t,  e_t - k e_(t-1) - Q_t g_t = q_t;  e levels, g their prices, Q_t = S_t^-1 what a step can move.
#   costs:       pivots P_t = H_t + S_t + k S_(t+1) k - k S_t P_(t-1)^-1 S_t k, the pair reduced to the levels (loses LOOSE directions: H far below S)
#   flexibility: W_t = k X_(t-1) k + Q_t = L L', I + L'H L = R R', X_t = L R^-T R^-1 L' (sums of positive matrices only; loses STIFF directions: small eigenvalues of W)
#   factor:      as before, but what is kept is the triangle Y with X = Y Y' (QR of R^-1 L'); "roots": W's factor from a QR of [k Y_(t-1), root of Q_t] as well, W never formed
# The loosest stores lose nothing with time and start where they like, so their level can be lifted as a whole against its own far limits only.
# Passes: residuals of both equations in long double, correction by the form. Error: energy norm against a solution in long double.    python3 -I theory/scripts/check_year_forms.py   (seconds)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import sys
import numpy as np
LD = np.longdouble; rng = np.random.default_rng(4)
def chol(A, guard=False):                         # any precision; guard: a pivot lost to round-off is set to zero, its direction is taken as fixed
    A = np.array(A); n = len(A); L = np.zeros_like(A); d = np.diag(A).copy(); lost = 0; tol = 4 * n * np.finfo(A.dtype).eps
    for j in range(n):
        p = A[j, j] - L[j, :j] @ L[j, :j]
        if p <= tol * d[j] and guard: lost += 1; continue
        if not p > 0: raise np.linalg.LinAlgError
        L[j, j] = np.sqrt(p); L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L, lost
def low(L, B):                                    # L^-1 B
    X = np.array(B)
    for j in range(len(L)): X[j] = (X[j] - L[j, :j] @ X[:j]) / L[j, j]
    return X
def problem(R, K, T, c, loose):                   # kind 0 and 1 have open networks; converters and ways out over c decades; loose: stores held only by far limits
    n = R * K; Q = []; u = lambda a, b: LD(10) ** LD(rng.uniform(a, b))
    for _ in range(T):
        L = np.zeros((n, n), LD)
        def edge(a, b, g, eta=LD(1)): L[a, a] += g * eta * eta; L[b, b] += g; L[a, b] -= g * eta; L[b, a] -= g * eta
        for k in range(K):
            for r in range(R): edge(r * K + k, (r + 1) % R * K + k, u(-1, 0) if k < 2 else u(-c, -c / 2))
        for r in range(R):
            for k in range(K): edge(r * K + k, r * K + (k + 1) % K, u(-c, -c / 4), LD(0.7)); L[r * K + k, r * K + k] += u(-c, -c / 2)
        Q.append(L)
    H = [np.array([u(-loose, -loose + 2) if i % K == 0 else u(-3, c) for i in range(n)]) for _ in range(T)]
    return Q, H
def forms(Q, H, k, ty, keep):
    T, n = len(Q), len(Q[0]); q = [x.astype(ty) for x in Q]; h = [x.astype(ty) for x in H]; I = np.eye(n, dtype=ty)
    def costs():
        S = []
        for t in range(T): Y = low(chol(q[t])[0], I); S.append(Y.T @ Y)
        P = []
        for t in range(T):
            A = np.diag(h[t]) + S[t] + (k[:, None] * S[t + 1] * k if t + 1 < T else 0)
            if t: Y = low(P[-1], k[:, None] * S[t]); A = A - Y.T @ Y
            P.append(chol((A + A.T) / 2)[0])
        P = [p.astype(keep) for p in P]; S = [s.astype(np.float64) for s in S]
        cap = lambda p, v: low(p[::-1, ::-1].T, low(p, v)[::-1])[::-1]
        def solve(f, g):                          # right-hand sides of the two equations
            b = [f[t] + S[t] @ g[t] - (k * (S[t + 1] @ g[t + 1]) if t + 1 < T else 0) for t in range(T)]
            for t in range(1, T): b[t] = b[t] + S[t] @ (k * cap(P[t - 1], b[t - 1]))
            e = [None] * T; e[-1] = cap(P[-1], b[-1])
            for t in range(T - 2, -1, -1): e[t] = cap(P[t], b[t] + k * (S[t + 1] @ e[t + 1]))
            return e, [S[t] @ (e[t] - (k * e[t - 1] if t else 0) - g[t]) for t in range(T)]
        return solve, 0
    def flex(root=False, arrays=False, twice=False):
        X = []; lost = 0; tri = lambda A: np.linalg.qr(A, mode="r").T          # lower triangle with the same A'A
        for t in range(T):
            if arrays: B, l = chol(q[t], True); L = tri(np.vstack([(k[:, None] * X[-1]).T, B.T]).astype(ty)) if t else B
            else: W = q[t] + (k[:, None] * (X[-1] @ X[-1].T if root else X[-1]) * k if t else 0); L, l = chol((W + W.T) / 2, True)
            if twice:                             # X = (H + W^-1)^-1 by two inverses
                if l: raise np.linalg.LinAlgError
                Z = low(L, I); Y = low(chol(np.diag(h[t]) + Z.T @ Z)[0], I); X.append(Y.T @ Y); lost += l; continue
            lost += l; R, _ = chol(I + (L.T * h[t]) @ L); Y = low(R, L.T); X.append(tri(Y) if root else Y.T @ Y)
        X = [x.astype(keep).astype(ty if ty != np.float32 else float) for x in X]
        class Pair:                               # Y Y' applied as two triangles
            def __init__(s, Y): s.Y = Y
            def __matmul__(s, v): return s.Y @ (s.Y.T @ v)
        if root: X = [Pair(Y) for Y in X]
        def solve(f, g):
            m = [None] * T; e = [None] * T; pr = [None] * T
            for t in range(T): p = (k * m[t - 1] if t else 0) + g[t]; m[t] = p + X[t] @ (f[t] - h[t].astype(float) * p)
            nx = np.zeros(n)
            for t in range(T - 1, -1, -1): e[t] = m[t] + X[t] @ (k * nx); nx = pr[t] = f[t] - h[t].astype(float) * e[t] + k * nx
            return e, pr
        return solve, lost
    return {"costs": costs, "flexibility": flex, "factor": lambda: flex(True), "factor, roots": lambda: flex(True, True), "flexibility, two inverses": lambda: flex(twice=True)}
R, K, T = 8, 4, 10; n = R * K; k = np.where(np.arange(n) % K == 0, 1.0, 0.999)
for c, loose in ((4, 4), (8, 4), (12, 4), (4, 13), (8, 13), (12, 13), (14, 15)):
    Q, H = problem(R, K, T, c, loose); Q[0] += np.diag(np.where(np.arange(n) % K == 0, 1 / H[0], 0)); kl = k.astype(LD); S = []
    for t in range(T): Y = low(chol(Q[t])[0], np.eye(n, dtype=LD)); S.append(Y.T @ Y)
    def res(e, g, f, q): return [f[t] - H[t] * e[t] - g[t] + (kl * g[t + 1] if t + 1 < T else 0) for t in range(T)], [q[t] - e[t] + (kl * e[t - 1] if t else 0) + Q[t] @ g[t] for t in range(T)]
    def energy(e):
        d = [e[t] - (kl * e[t - 1] if t else 0) for t in range(T)]; return np.sqrt(float(sum(d[t] @ (S[t] @ d[t]) + e[t] @ (H[t] * e[t]) for t in range(T))))
    f = [rng.standard_normal(n) * np.sqrt(H[t] + np.diag(S[t]) * 1e-3) for t in range(T)]; zero = [np.zeros(n, LD) for _ in range(T)]
    ex = [z.copy() for z in zero]; gx = [z.copy() for z in zero]; sol, _ = forms(Q, H, kl, LD, LD)["flexibility"]()
    def solld(f, g):                              # the same form, all in long double, repeated until it stands
        return sol(f, g)
    for _ in range(6): r1, r2 = res(ex, gx, f, zero); a, b = solld(r1, r2); ex = [x + y for x, y in zip(ex, a)]; gx = [x + y for x, y in zip(gx, b)]
    r1, r2 = res(ex, gx, f, zero); a, b = solld(r1, r2); e0 = energy(ex); ref = energy(a) / e0; out = []
    for name in ("costs", "flexibility", "flexibility, two inverses") + (("factor", "factor, roots") if "all" in sys.argv[1:] else ()):
        for lab, ty, keep in (("double", np.float64, np.float64), ("double, kept in single", np.float64, np.float32), ("single", np.float32, np.float32)):
            try: so, lost = forms(Q, H, k, ty, keep)[name]()
            except np.linalg.LinAlgError: out.append(f"{name}, {lab}: breaks down"); continue
            e = [z.copy() for z in zero]; g = [z.copy() for z in zero]; h = []
            for it in range(4):
                r1, r2 = res(e, g, f, zero); a, b = so([x.astype(float) for x in r1], [x.astype(float) for x in r2])
                e = [x + y for x, y in zip(e, a)]; g = [x + y for x, y in zip(g, b)]; h.append(energy([x - y for x, y in zip(e, ex)]) / e0)
            out.append(f"{name}, {lab}: " + " ".join(f"{x:.0e}" for x in h) + (f" ({lost} lost pivots)" if lost else ""))
    print(f"flows over {c} decades, loosest stores 1e-{loose} (reference stands to {ref:.0e})\n   " + "\n   ".join(out))
