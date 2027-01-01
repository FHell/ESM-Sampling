# theory/43 §43.5 (e), Lemma 177: free capacities K as a state that never changes. Cost: sum_t (d_t - B_t K)' Q_t^-1 (d_t - B_t K)/2 + K' A_t K/2 + h1 e^2/2 + h2 (e - eta K)^2/2 - linear, d_t = e_t - k e_(t-1).
#   sums:       C grows by A_t + r_t + (F-P)'(H^-1 + W)^-1 (F-P), positive terms only; one pass forth, nothing kept but X_t; a second plain pass forth and back with K known
#   difference: C = sum of the direct curvatures less the levels' and flows' response, from a solve for every capacity
#   right side of K: by the surprises (limit less forecast, D_t kept or the pass made together with the factorisation), or h2 e as it stands ("plain right side")
# Error of K and of the levels in the energy norm after 1..4 passes, double precision, residuals in long double.
# Flat: every fourth store is full all the time (its upper limit presses hard), loses nothing, starts where it likes, and could as well be larger with its level lifted along: held by 10^-flat only.
#       python3 -I theory/scripts/check_year_capacities.py   (seconds)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import numpy as np
LD = np.longdouble; rng = np.random.default_rng(3)
def chol(A):
    L = np.zeros_like(A)
    for j in range(len(A)):
        p = A[j, j] - L[j, :j] @ L[j, :j]
        if not p > 0: raise np.linalg.LinAlgError
        L[j, j] = np.sqrt(p); L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L
def low(L, B):
    X = np.array(B)
    for j in range(len(L)): X[j] = (X[j] - L[j, :j] @ X[:j]) / L[j, j]
    return X
def spd(A, b): L = chol((A + A.T) / 2); return low(L[::-1, ::-1].T, low(L, b)[::-1])[::-1]
def scaled(A, b): d = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300)); return (d * spd(A * np.outer(d, d), (d * b.T).T).T).T
class Year:
    def __init__(s, n, m, T, c, flat):           # n levels, m flows each with a capacity, plus one capacity per level; weights over c decades
        s.n, s.nc, s.T = n, m + n, T; s.k = np.where(np.arange(n) % 4 == 0, LD(1), LD(0.999)); u = lambda a, b, size: LD(10) ** rng.uniform(a, b, size).astype(LD)
        N = np.zeros((n, m), LD)
        for j in range(m): a, b = rng.choice(n, 2, replace=False); N[a, j] = -1; N[b, j] = 0.7 if j % 3 else 1
        for j in range(n): N[:, j] = 0; N[j, j] = 1                       # a unit and a way out at every level
        s.Q, s.B, s.A, s.h1, s.h2 = [], [], [], [], []; far = rng.random(m + n) < 0.3; full = np.arange(n) % 4 == 0
        for _ in range(T):
            w1, w2 = u(0, c, m), u(0, c, m) * np.where(far[:m], LD(10) ** -LD(flat), 1); th = w1 + w2; s.Q.append((N / th) @ N.T); s.B.append(np.hstack([N * (w2 / th), np.zeros((n, n), LD)]))
            s.A.append(np.concatenate([w1 * w2 / th, np.zeros(n, LD)])); s.h1.append(np.where(full, LD(10) ** -LD(flat), u(-1, c / 2, n))); s.h2.append(np.where(full, u(c / 2, c, n), u(-1, c / 2, n)))
        s.Q[0] = s.Q[0] + np.diag(np.where(full, LD(10) ** LD(flat), 0))
        s.C0 = LD(10) ** -LD(flat) * np.ones(m + n, LD); s.m = m
    def residual(s, e, g, K, f, q, c):
        r1, r2, r3 = [], [], c - s.C0 * K; Kl = K[s.m:]
        for t in range(s.T):
            r1.append(f[t] - (s.h1[t] + s.h2[t]) * e[t] + s.h2[t] * Kl - g[t] + (s.k * g[t + 1] if t + 1 < s.T else 0))
            r2.append(q[t] - e[t] + (s.k * e[t - 1] if t else 0) + s.B[t] @ K + s.Q[t] @ g[t])
            r3 = r3 - s.A[t] * K + s.B[t].T @ g[t]; r3[s.m:] += s.h2[t] * (e[t] - Kl)
        return r1, r2, r3
    def energy(s, e, K):
        x = s.C0 @ K ** 2
        for t in range(s.T): d = e[t] - (s.k * e[t - 1] if t else 0) - s.B[t] @ K; x += d @ spd(s.Q[t], d) + s.A[t] @ K ** 2 + s.h1[t] @ e[t] ** 2 + s.h2[t] @ (e[t] - K[s.m:]) ** 2
        return np.sqrt(float(x))
    def solver(s, ty, form, near=True):
        n, nc, T, m = s.n, s.nc, s.T, s.m; c = lambda x: x.astype(ty); k = c(s.k); Q, B, A, h1, h2 = ([c(x) for x in y] for y in (s.Q, s.B, s.A, s.h1, s.h2)); C0 = c(s.C0); I = np.eye(n, dtype=ty)
        H = [a + b for a, b in zip(h1, h2)]; X, J, DD, FF = [], [], [], []; C = np.diag(C0).copy(); M = np.zeros((n, nc), ty)
        for t in range(T):
            W = Q[t] + (k[:, None] * X[-1] * k if t else 0); L = chol((W + W.T) / 2); R = chol(I + (L.T * H[t]) @ L); Y = low(R, L.T); X.append(Y.T @ Y); J.append(chol(W + np.diag(1 / H[t])))
            if form == "sums":
                P = k[:, None] * M + B[t]; F = np.hstack([np.zeros((n, m), ty), np.diag(h2[t] / H[t])]); D = low(J[t], F - P); DD.append(D); FF.append(F); C += np.diag(A[t] + np.concatenate([np.zeros(m, ty), h1[t] * h2[t] / H[t]])) + D.T @ D
                M = P + X[t] @ (H[t][:, None] * (F - P))
        def levels(f, q):                        # K fixed: plain pass forth and back
            mm = np.zeros_like(q[0]); ms = []; e = [None] * T; g = [None] * T; HH = (lambda t, x: (H[t] * x.T).T); kk = lambda x: (k * x.T).T
            for t in range(T): p = kk(mm) + q[t]; mm = p + X[t] @ (f[t] - HH(t, p)); ms.append(mm)
            nx = 0 * mm
            for t in range(T - 1, -1, -1): e[t] = ms[t] + X[t] @ kk(nx); nx = g[t] = f[t] - HH(t, e[t]) + kk(nx)
            return e, g
        if form == "difference":
            Z = lambda t: np.hstack([np.zeros((n, m), ty), np.diag(h2[t])]); e, g = levels([Z(t) for t in range(T)], B)
            for t in range(T): C += np.diag(A[t] + np.concatenate([np.zeros(m, ty), h2[t]])) - B[t].T @ g[t] - Z(t).T @ e[t]
        C = (C + C.T) / 2; scaled(C, np.ones(nc, ty))     # fails here if C has lost its positivity
        def solve(f, q, c):
            b = c.copy()           # right side of the capacities: what is left of theirs after the levels have answered
            if form == "sums" and near:           # by the surprises: (F-P)'(H^-1 + W)^-1 (p - f/H), no large terms that cancel
                mm = 0 * q[0]
                for t in range(T): p = k * mm + q[t]; b = b + FF[t].T @ f[t] + DD[t].T @ low(J[t], p - f[t] / H[t]); mm = p + X[t] @ (f[t] - H[t] * p)
            else:                                 # ( h2 e through the prices, F'(f - g_t + k g_(t+1)), is no better: tried, 1 January 2027 )
                e, g = levels(f, q)
                for t in range(T): b = b + B[t].T @ g[t]; b[m:] = b[m:] + h2[t] * e[t]
            K = scaled(C, b)
            if not near: e, g = levels([f[t] + h2[t] * K[m:] for t in range(T)], [q[t] + B[t] @ K for t in range(T)]); return e, g, K
            o = [np.where(h2[t] > h1[t], K[m:], 0) for t in range(T)]          # every level measured from the limit that presses harder
            e, g = levels([f[t] + np.where(h2[t] > h1[t], -h1[t], h2[t]) * K[m:] for t in range(T)], [q[t] + B[t] @ K - (o[t] - (k * o[t - 1] if t else 0)) for t in range(T)])
            return [a.astype(LD) + a0.astype(LD) for a, a0 in zip(e, o)], g, K
        return solve
n, m, T = 12, 30, 10
for c, flat in ((4, 4), (8, 4), (12, 4), (4, 8), (8, 8), (10, 10), (12, 8), (8, 12)):
    y = Year(n, m, T, c, flat); z = [np.zeros(n, LD) for _ in range(T)]; f = [rng.standard_normal(n) * np.sqrt(y.h1[t]) for t in range(T)]; cc = rng.standard_normal(n + m) * np.sqrt(y.C0) * LD(1); out = []
    ref = y.solver(LD, "sums"); ex = [z[0], z[0], 0]; ex = ([a.copy() for a in z], [a.copy() for a in z], np.zeros(n + m, LD))
    for _ in range(6): d = ref(*y.residual(*ex, f, z, cc)); ex = ([a + b for a, b in zip(ex[0], d[0])], [a + b for a, b in zip(ex[1], d[1])], ex[2] + d[2])
    e0 = y.energy(ex[0], ex[2]); d = ref(*y.residual(*ex, f, z, cc)); rs = y.energy(d[0], d[2]) / e0
    for form, near in (("sums", True), ("sums", False), ("difference", True)):
        lab = form + ("" if near else ", plain right side")
        try: so = y.solver(np.float64, form, near)
        except np.linalg.LinAlgError: out.append(f"{lab}: breaks down"); continue
        x = ([a.copy() for a in z], [a.copy() for a in z], np.zeros(n + m, LD)); h = []
        for _ in range(4):
            r = y.residual(*x, f, z, cc); d = so([a.astype(float) for a in r[0]], [a.astype(float) for a in r[1]], r[2].astype(float))
            x = ([a + b for a, b in zip(x[0], d[0])], [a + b for a, b in zip(x[1], d[1])], x[2] + d[2]); h.append(y.energy([a - b for a, b in zip(x[0], ex[0])], x[2] - ex[2]) / e0)
        out.append(f"{lab}: " + " ".join(f"{a:.0e}" for a in h))
    print(f"weights over {c} decades, flat capacities 1e-{flat} (reference {rs:.0e}) | " + " | ".join(out))
