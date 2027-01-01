# theory/43 §43.5 (g), question of review 25: does the capacities' factor of an OLDER Newton step still serve when stores are always full and free to grow? The class is that of check_year_capacities.py (Lemma 177).
# The levels are factored with the new weights, C is the old one; GMRES around it on the whole system (levels, prices, capacities), products in double, residual in long double every 20 applications.
# Weights changed by a factor up to 2, or also 5 % of them by 100. Error in the energy norm after 1, 5, 10, 20, 40, 60 applications.     python3 -I theory/scripts/check_kept_flat.py   (3 s)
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
        s.N = N; s.w = []; s.full = None; s.c, s.flat = c, flat; s.Q, s.B, s.A, s.h1, s.h2 = [], [], [], [], []; far = rng.random(m + n) < 0.3; full = np.arange(n) % 4 == 0
        for _ in range(T):
            w1, w2 = u(0, c, m), u(0, c, m) * np.where(far[:m], LD(10) ** -LD(flat), 1); s.w.append((w1, w2)); th = w1 + w2; s.Q.append((N / th) @ N.T); s.B.append(np.hstack([N * (w2 / th), np.zeros((n, n), LD)]))
            s.A.append(np.concatenate([w1 * w2 / th, np.zeros(n, LD)])); s.h1.append(np.where(full, LD(10) ** -LD(flat), u(-1, c / 2, n))); s.h2.append(np.where(full, u(c / 2, c, n), u(-1, c / 2, n)))
        s.full = full; s.Q[0] = s.Q[0] + np.diag(np.where(full, LD(10) ** LD(flat), 0))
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
    def solver(s, ty, form, near=True, old=None, give=None):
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
        C = (C + C.T) / 2
        if give is not None: give.append(C)
        if old is not None: C = old
        scaled(C, np.ones(nc, ty))     # fails here if C has lost its positivity
        def solve(f, q, c):
            b = c.copy()           # right side of the capacities: what is left of theirs after the levels have answered
            if form == "sums" and near and old is None:           # by the surprises: (F-P)'(H^-1 + W)^-1 (p - f/H), no large terms that cancel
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

import copy
def changed(y, spread, share, jump):
    z = copy.deepcopy(y); m = y.m; n = y.n
    f = lambda k: (LD(10) ** rng.uniform(-spread, spread, k)) * np.where(rng.random(k) < share, LD(10) ** (jump * rng.choice([-1, 1], k)), 1)
    for t in range(y.T):
        w1, w2 = y.w[t][0] * f(m), y.w[t][1] * f(m); th = w1 + w2; z.w[t] = (w1, w2); z.Q[t] = (y.N / th) @ y.N.T; z.B[t] = np.hstack([y.N * (w2 / th), np.zeros((n, n), LD)]); z.A[t] = np.concatenate([w1 * w2 / th, np.zeros(n, LD)]); z.h1[t] = y.h1[t] * f(n); z.h2[t] = y.h2[t] * f(n)
    z.Q[0] = z.Q[0] + np.diag(np.where(y.full, LD(10) ** LD(y.flat), 0)); return z
def pack(r): return np.concatenate([np.concatenate(r[0]), np.concatenate(r[1]), r[2]]).astype(float)
def unpack(v, y): n, T = y.n, y.T; return [v[n * t:n * t + n] for t in range(T)], [v[n * (T + t):n * (T + t) + n] for t in range(T)], v[2 * n * T:]
def outer(y, so, f, cc, ex, e0, cycles=3, inner=20):          # GMRES around the solver `so`, products and residuals in double inside a cycle, residual in long double between cycles
    T, n = y.T, y.n; z = [np.zeros(n, LD) for _ in range(T)]; d = copy.copy(y); [setattr(d, a, [q.astype(float) for q in getattr(y, a)]) for a in ("Q", "B", "A", "h1", "h2")]; d.C0 = y.C0.astype(float); d.k = y.k.astype(float); z0 = [np.zeros(n) for _ in range(T)]
    sc = np.concatenate([np.concatenate([1 / np.sqrt((y.h1[t] + y.h2[t]) + 1 / np.diag(y.Q[t])) for t in range(T)]), np.concatenate([1 / np.sqrt(np.diag(y.Q[t])) for t in range(T)]), 1 / np.sqrt(sum(np.concatenate([np.zeros(y.m), y.h2[t]]) + y.A[t] for t in range(T)) + y.C0)]).astype(float)
    x = (z, z, np.zeros(y.nc, LD)); out = []; err = lambda x: y.energy([a - b for a, b in zip(x[0], ex[0])], x[2] - ex[2]) / e0
    for cyc in range(cycles):
        r = pack(y.residual(*x, f, z, cc)) * sc; be = np.linalg.norm(r); V = [r / be]; Z = []; Hh = np.zeros((inner + 1, inner))
        for j in range(inner):
            a = so(*unpack(V[-1] / sc, y)); Z.append(a); w = -pack(d.residual(a[0], a[1], a[2], z0, z0, np.zeros(y.nc))) * sc
            for _ in range(2):
                for i, v in enumerate(V): h = v @ w; Hh[i, j] += h; w = w - h * v
            Hh[j + 1, j] = np.linalg.norm(w); V.append(w / Hh[j + 1, j])
            if (cyc * inner + j + 1) in (1, 5, 10, 20, 40, 60):
                q = np.linalg.lstsq(Hh[:j + 2, :j + 1], be * np.eye(j + 2)[0], rcond=None)[0]; xx = ([sum((q[i] * Z[i][0][t] for i in range(j + 1)), x[0][t]) for t in range(T)], [sum((q[i] * Z[i][1][t] for i in range(j + 1)), x[1][t]) for t in range(T)], sum((q[i] * Z[i][2] for i in range(j + 1)), x[2])); out.append(err(xx))
        x = xx
    return " ".join(f"{a:.0e}" for a in out)
n, m, T = 12, 30, 10
print("error after 1, 5, 10, 20, 40, 60 applications")
for c, flat in ((4, 4), (8, 4), (6, 8), (8, 8)):
    y0 = Year(n, m, T, c, flat); old = []; y0.solver(np.float64, "sums", give=old)
    for name, ch in (("weights within a factor 2", (0.3, 0, 0)), ("and 5 % of them by 100", (0.3, 0.05, 2))):
        y = changed(y0, *ch); z = [np.zeros(n, LD) for _ in range(T)]; f = [rng.standard_normal(n) * np.sqrt(y.h1[t]) for t in range(T)]; cc = rng.standard_normal(n + m) * np.sqrt(y.C0)
        ref = y.solver(LD, "sums"); ex = ([a.copy() for a in z], [a.copy() for a in z], np.zeros(n + m, LD))
        for _ in range(6): d = ref(*y.residual(*ex, f, z, cc)); ex = ([a + b for a, b in zip(ex[0], d[0])], [a + b for a, b in zip(ex[1], d[1])], ex[2] + d[2])
        e0 = y.energy(ex[0], ex[2]); d = ref(*y.residual(*ex, f, z, cc)); rs = y.energy(d[0], d[2]) / e0; new = []; y.solver(np.float64, "sums", give=new)
        w = np.linalg.cholesky(new[0] / np.sqrt(np.outer(np.diag(new[0]), np.diag(new[0])))); 
        print(f"{c} decades, flat 1e-{flat}, {name} (reference {rs:.0e}) | new factor: {outer(y, y.solver(np.float64, 'sums'), f, cc, ex, e0)} | new factor, plain right side: {outer(y, y.solver(np.float64, 'sums', old=new[0]), f, cc, ex, e0)} | old factor: {outer(y, y.solver(np.float64, 'sums', old=old[0]), f, cc, ex, e0)}")
