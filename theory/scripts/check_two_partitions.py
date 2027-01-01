# theory/43 §43.5: levels of R regions x K kinds over T steps; every kind has a network, every region converts between its kinds. Matrix of the levels after all flows of a step are eliminated.
# (1) Lemma 175: block elimination in time keeps one triangle per step, the coupling to the next step is applied by the step's own solve. (2) iterations of conjugate gradients with groups by region,
# by kind, and both: added, or one after the other, each divided by its largest eigenvalue (undamped it is not a valid preconditioner).      python3 -I theory/scripts/check_two_partitions.py   (seconds)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np
rng = np.random.default_rng(2)
def steps(R, K, T, cold, conv=0.3):                        # S_t: least cost (quadratic) of a change of the levels; prices at R*K buses: (flows' conductance)^-1. Weights of flows spread over `cold` decades
    n = R * K; out = []
    w = lambda: 10 ** (cold * (rng.random() - 0.5))
    for _ in range(T):
        L = np.zeros((n, n))
        def edge(a, b, g): L[a, a] += g; L[b, b] += g; L[a, b] -= g; L[b, a] -= g
        for k in range(K):
            s = [1e2, 10, 1, 1e-2, 1e-2][k % 5]  # how open the kind's network is
            for r in range(R): edge(r * K + k, (r + 1) % R * K + k, s * w()); edge(r * K + k, (r * 7 + 3) % R * K + k, s * w()) if (r * 7 + 3) % R != r else None
        for r in range(R):
            for k in range(K): edge(r * K + k, r * K + (k + 1) % K, conv * w()); L[r * K + k, r * K + k] += 0.03 * w()      # converters; units and ways out
        out.append(np.linalg.inv(L))             # cost of a change d: d' L^-1 d / 2
    return out
def full(S, D):                                  # levels e_1..e_T, e_0 = 0: sum (e_t - e_{t-1})' S_t (e_t - e_{t-1}) + e_t' D_t e_t
    T, n = len(S), len(S[0]); M = np.zeros((T * n, T * n))
    for t in range(T):
        i = slice(t * n, t * n + n); M[i, i] += S[t] + np.diag(D[t])
        if t: j = slice(t * n - n, t * n); M[j, j] += S[t]; M[i, j] -= S[t]; M[j, i] -= S[t]
    return M
def pivots(S, D):                                # Lemma 175: only the Cholesky factors of the pivots are kept
    T = len(S); P = []
    for t in range(T):
        A = S[t] + np.diag(D[t]) + (S[t + 1] if t + 1 < T else 0)
        if t: Y = np.linalg.solve(P[-1], S[t]); A = A - Y.T @ Y
        P.append(np.linalg.cholesky((A + A.T) / 2))
    return P
def solve(P, S, b):                              # S[t] @ v stands for the sparse solve of step t
    T, n = len(S), len(S[0]); y = b.reshape(T, n).copy(); c = lambda L, v: np.linalg.solve(L.T, np.linalg.solve(L, v))
    for t in range(1, T): y[t] += S[t] @ c(P[t - 1], y[t - 1])
    x = np.zeros_like(y); x[-1] = c(P[-1], y[-1])
    for t in range(T - 2, -1, -1): x[t] = c(P[t], y[t] + S[t + 1] @ x[t + 1])
    return x.ravel()
def cg(M, B, tol=1e-8, most=2000):
    b = rng.standard_normal(len(M)); xt = np.linalg.solve(M, b); e0 = np.sqrt(xt @ (M @ xt)); x = 0 * b; r = b.copy(); z = B(r); p = z.copy(); g = r @ z; g0 = g
    for i in range(1, most + 1):
        q = M @ p; a = g / (p @ q); x += a * p; r -= a * q; z = B(r); gn = r @ z
        if i % 1 == 0 and np.sqrt(max(0, (x - xt) @ (M @ (x - xt)))) < tol * e0: return i      # true error in the energy norm
        p = z + gn / g * p; g = gn
    return most
for R, K, T, conv in ((12, 5, 12, 0.3), (30, 5, 8, 0.3), (30, 5, 8, 10), (30, 5, 8, 100), (12, 10, 10, 10)):
    for cold in (1, 4, 7):
        n = R * K; S = steps(R, K, T, cold, conv); D = [10 ** (cold * (rng.random(n) - 0.5)) * 1e-2 for _ in range(T)]; M = full(S, D); idx = np.arange(T * n).reshape(T, R, K)
        b = rng.standard_normal(T * n); x = solve(pivots(S, D), S, b); err = np.abs(M @ x - b).max()
        G1 = [idx[:, r, :].ravel() for r in range(R)]; G2 = [idx[:, :, k].ravel() for k in range(K)]; f = lambda G: [(g, np.linalg.inv(M[np.ix_(g, g)])) for g in G]; F1, F2 = f(G1), f(G2)
        def one(F): return lambda r: sum_(F, r)
        def sum_(F, r): z = np.zeros_like(r); [z.__setitem__(g, A @ r[g]) for g, A in F]; return z
        def top(F): v = rng.standard_normal(T * n); [v := (lambda y: y / np.linalg.norm(y))(sum_(F, M @ v)) for _ in range(30)]; y = sum_(F, M @ v); return 1.05 * np.linalg.norm(y)      # largest eigenvalue of (sum of the groups' solves) M; above 2 the undamped sequence is not positive
        t1, t2 = top(F1), top(F2); plus = lambda r: sum_(F1, r) + sum_(F2, r)
        def seq(r): z = sum_(F1, r) / t1; z = z + sum_(F2, r - M @ z) / t2; return z + sum_(F1, r - M @ z) / t1
        d = 1 / np.diag(M); print(f"{R} regions, {K} kinds, {T} steps, converters {conv}, weights over {cold} decades: one triangle per step solves to {err:.0e}; iterations: single {cg(M, lambda r: d * r)}, regions {cg(M, one(F1))}, kinds {cg(M, one(F2))}, both added {cg(M, plus)}, one after the other, damped {cg(M, seq)} (largest eigenvalues {t1:.0f}, {t2:.0f})")
