"""31 §31.26: the multiplier that moves shares, for one whole store between its corners (flat law, free start level, weights that follow the store's scale).
Usage: check_store_shares.py derivative | family E NAMES SECONDS [m] | free E level|change SECONDS SEED [pad], each with w=own or w=lev for weighted level limits (31.27).
derivative: the condition against the numerical divergence of the field.   family: largest C near corners (run, cycle, mixed, long) at all scales, minimiser in few coordinates; without and with shares.
free: hill climbing in all steps of the year, from a state of a family and from a random walk.   C = largest (1 - al c + eta al^2 price) tau_aa/u_a^2 (Prop. 67 b), al = 3, 1/eta = 5.5."""
import sys, time, numpy as np
from scipy.optimize import minimize
AL, ETA, TH, R0 = 3., 1 / 5.5, 3., .5
class Store:                                              # rooms: a_t = 1-x_t, b_t = 1+x_t (t = 1..T), f_t = E-l_t, e_t = l_t (t = 0..T); coordinates l_0, x_1..x_T
    W = None
    def __init__(s, T, E, m=2):
        s.T, s.E, s.m, s.k, s.M = T, E, m, int(np.ceil(E - 1e-9)), 4 * T + 2; L = np.tril(np.ones((T + 1, T + 1))); X = np.eye(T + 1)[1:]; s.n = np.vstack([X, -X, L, -L]); s.b = np.r_[np.ones(2 * T), np.full(T + 1, E), np.zeros(T + 1)]; s.ia = np.arange(T); s.ib = T + s.ia; s.jf = 2 * T + np.arange(T + 1); s.je = s.jf + T + 1; s.lev = np.arange(s.M) >= 2 * T
    def cond(s, x, on=True, field=False):                 # returns c, price, tau_aa/u^2, u, C per limit
        T, M, m, n = s.T, s.M, s.m, s.n; u = s.b - n @ x; k = np.where(s.lev, u**3, 0); t2 = 1 / (u * (1 + k)); ze = 1 + 3 * k / (1 + k); tau = np.linalg.inv((n.T * t2) @ n); B = n @ tau @ n.T; d = np.diag(B); l = B @ (ze * t2 * d / u)
        g = 1 / (1 + k); c = g * (2 * d / u - l) + np.where(s.lev, 3 * u * u * g * g, 0) * d; nu = np.diag(g)
        if on:                                            # y: rooms, mu = ab/2, D = b (a/2)^m (rooms of steps down near full power), U = a (b/2)^m; J their gradients in terms of rooms, Ly = L y
            a, b = u[s.ia], u[s.ib]; A, Bb = a / 2, b / 2; f = [(a * b / 2, 1 - a, -np.ones(T)), (b * A**m, -A**m + b * m / 2 * A**(m - 1), -m * A**(m - 1) + b * m * (m - 1) / 4 * A**(m - 2)), (a * Bb**m, Bb**m - a * m / 2 * Bb**(m - 1), -m * Bb**(m - 1) + a * m * (m - 1) / 4 * Bb**(m - 2))]
            y = np.r_[u, f[0][0], f[1][0], f[2][0]]; Y = len(y); J = np.zeros((Y, M)); J[:M] = np.eye(M); Ly = np.r_[l, np.zeros(3 * T)]
            for q in range(3): J[M + q * T + s.ia, s.ia] = f[q][1]; Ly[M + q * T:M + (q + 1) * T] = f[q][1] * l[s.ia] + f[q][2] * d[s.ia]
            cm = np.r_[0, np.cumsum(f[0][0])]; lv = (s.je, s.jf); rows, gate, Ea, Eg, Ef, Ew = [], [], [], [], [], []
            for si in (0, 1):                             # side of the limit at the two ends of the stretch: 0 empty, 1 full
                for sj in (0, 1):
                    R = max(3., s.E / 4) if si != sj else 2.; sig = u[lv[si]][:, None] + u[lv[sj]][None] + cm[None] - cm[:, None]
                    for i, j in zip(*np.where(np.triu(sig < R, 1))):
                        G = np.zeros(Y); G[lv[si][i]] += 1; G[lv[sj][j]] += 1; G[M + i:M + j] = 1; st = np.arange(i, j); P = np.zeros(Y); Q = np.zeros(Y); P[lv[si][i]] = 1; (P if si != sj else Q)[lv[sj][j]] = 1; tp = 1 if si == 0 else 2; P[M + tp * T + st] = 1; Q[M + (3 - tp) * T + st] = 1
                        for side, lev_, typ in ((P, [(lv[si][i], 1)] + ([(lv[sj][j], 0)] if si != sj else []), tp), (Q, [(lv[sj][j], 0)] if si == sj else [], 3 - tp)):
                            q = len(rows); rows.append(side + G / s.k if si != sj else G / 2); gate.append(G / R)
                            for w, gg in lev_: Ea.append(w); Eg.append(gg); Ef.append(q); Ew.append(w)
                            Ea += list((s.ib if typ == 1 else s.ia)[st]); Eg += [0] * len(st); Ef += [q] * len(st); Ew += list(M + typ * T + st)
            if rows:                                      # S = 1/R0 + sum h(sigma/R)/r, psi = -ln S
                m_ = np.array(rows); q_ = np.array(gate); r = m_ @ y; z = q_ @ y; h = (1 - z * z)**3; h1 = -6 * z * (1 - z * z)**2; h2 = -6 * (1 - z * z)**2 + 24 * z * z * (1 - z * z); mJ = m_ @ J; qJ = q_ @ J; mB = mJ @ B; qB = qJ @ B
                LG = -h / r**2 * (m_ @ Ly) + h1 / r * (q_ @ Ly) + 2 * h / r**3 * (mB * mJ).sum(1) - 2 * h1 / r**2 * (mB * qJ).sum(1) + h2 / r * (qB * qJ).sum(1); V = (-h / r**2)[:, None] * mJ + (h1 / r)[:, None] * qJ; Ea, Eg, Ef, Ew = map(np.array, (Ea, Eg, Ef, Ew)); wi = np.zeros((2, M), int); wi[Eg, Ea] = Ew
                for gg in (0, 1):
                    o = Eg == gg; K = np.zeros((M, len(r))); K[Ea[o], Ef[o]] = 1; act = K.any(1); Sa = 1 / R0 + K @ (h / r); w = K @ V / Sa[:, None]; wB = w @ B; wy = y[wi[gg]]
                    c = c + np.where(act, TH * (-wy * (K @ LG / Sa - (wB * w).sum(1)) - (J[wi[gg]] @ B * w).sum(1) + 2 * wy * np.diag(wB) / u), 0); nu = nu + TH * np.where(act, wy, 0)[:, None] * w
        if s.W:                                           # level limits count with a weight pi (31.27): own = r^2/(r^2+u^2), r = ab/2 of the change into the level; lev = leverage. c gets -V.grad ln pi
            V_ = -nu @ n @ tau; pi = np.ones(M); dl = np.zeros((M, n.shape[1]))
            if s.W == 'own':
                a, b = u[s.ia], u[s.ib]; r = np.r_[1., a * b / 2]; dr = np.vstack([np.zeros(n.shape[1]), -n[s.ia] / a[:, None] - n[s.ib] / b[:, None]])
                for q in (s.je, s.jf): pi[q] = r**2 / (r**2 + u[q]**2); dl[q] = 2 * (1 - pi[q])[:, None] * (dr + n[q] / u[q][:, None])
            else:
                f3 = -ze * t2 / u; dtau = -np.einsum('ab,b,bi->ai', B**2, f3, -n) / d[:, None]; q = s.lev; pi[q] = (t2 * d)[q]; dl[q] = ((f3 / t2)[:, None] * -n + dtau)[q]
            c = c - (V_ * dl).sum(1)
            if field: return c, V_, pi
            pr = d / u**2 * ((nu @ B) * nu).sum(1); return c, pr, d / u**2, u, (1 - AL * c + ETA * AL**2 * pr) * np.minimum(d / u**2, pi / (u**2 * t2))
        if field: return c, -nu @ n @ tau
        pr = d / u**2 * ((nu @ B) * nu).sum(1); return c, pr, d / u**2, u, (1 - AL * c + ETA * AL**2 * pr) * d / u**2
def chains(k): zz = lambda s, n, j=1: [(s, s, j)] * n; return {'run': [(1, 0, k)], 'cycle': [(1, 0, k), (0, 1, k)], 'mixed': zz(0, 2) + [(0, 1, k)] + zz(1, 2), 'long': zz(1, 1, 2) + [(1, 0, k)] + zz(0, 3)}
class Family:                                             # a chain of touches, scaled by exp(z[-1]), with slow steps before and after
    def __init__(s, E, name, pad=6, m=2): s.E = E; s.k = int(np.ceil(E - 1e-9)); s.segs = chains(s.k)[name]; s.n = len(s.segs) + 1; s.pad = pad; s.D = 2 * len(s.segs) + 2; s.T = 2 * pad + sum(k if a != b else 2 * k for a, b, k in s.segs); s.st = Store(s.T, E, m)
    def x(s, z):
        la = np.exp(min(z[-1], 1.2)); u = np.minimum(la * np.exp(z[:s.n] - z[:s.n].max()), s.E / 2.2); st = []
        for j, (a, b, k) in enumerate(s.segs):
            if a == b: r = max(u[j], u[j + 1]) + la * np.exp(z[s.n + j]); e, f = (r - u[j + 1], r - u[j])[::1 - 2 * a]; e, f = e / k, f / k; st += ([1 - e] * k + [f - 1] * k) if a == 0 else ([f - 1] * k + [1 - e] * k)
            else: w = np.ones(k); w[0] = np.exp(z[s.n + j]); R = (u[j] + u[j + 1] + s.k - s.E) * w / w.sum(); st += list((1 - R) if b == 1 else (R - 1))
        l0 = s.E - u[0] if s.segs[0][0] else u[0]; e = lambda l: np.sign(l - s.E / 2) * min(.5, abs(s.E / 2 - l) / s.pad); return np.r_[l0 - s.pad * e(l0), np.full(s.pad, e(l0)), st, np.full(s.pad, -e(l0 + sum(st)))]
    def ok(s, z): return abs(z).max() < 12 and (s.st.b - s.st.n @ s.x(z)).min() > 1e-7
    def rand(s, rng):
        while True:
            z = np.r_[rng.normal(0, rng.choice([.3, 1, 2]), s.D - 1), rng.uniform(-6, 1)]
            if s.ok(z): return z
def family(E, names, tmax, m=2):
    for nm in names.split(','):
        F = Family(E, nm, m=m); out = []
        for on in (False, True):
            rng = np.random.default_rng(0); best = [-1e9, -1e9]; t0 = time.time(); n = 0
            while time.time() - t0 < (tmax if on else tmax / 3):
                Z = [F.rand(rng) for _ in range(8)]; C = [F.st.cond(F.x(z), on)[4] for z in Z]; n += 1
                for i, mk in enumerate((F.st.lev, ~F.st.lev)): z0 = Z[int(np.argmax([c[mk].max() for c in C]))]; r = minimize(lambda z: -F.st.cond(F.x(z), on)[4][mk].max() if F.ok(z) else 1e9, z0, method='Nelder-Mead', options=dict(maxfev=250, initial_simplex=z0 + np.vstack([np.zeros(F.D), .4 * np.eye(F.D)]))); best[i] = max(best[i], -r.fun)
            out.append(f'{"with shares" if on else "without"}: levels {best[0]:.3g} changes {best[1]:.3g} ({n} rounds)')
        print(f'E {E:5} T {F.T:3d} {nm:6s} m {m} | ' + ' | '.join(out), flush=True)
def free(E, kind, tmax, seed, pad=6):
    rng = np.random.default_rng(seed); res = []; n = 0
    for st in range(2):
        F = Family(E, ['run', 'cycle', 'mixed', 'long'][seed % 4], pad); S = F.st; T = F.T; mk = S.lev if kind == 'level' else ~S.lev; val = lambda x: S.cond(x)[4][mk].max() if (S.b - S.n @ x).min() > 1e-7 else -1e9; X = []
        for _ in range(40):
            if st == 0: X.append(F.x(F.rand(rng))); continue
            l = rng.uniform(0, E); x = [l]; sg = rng.uniform(.2, 1)
            for t in range(T): lo, hi = max(-1, -l), min(1, E - l); e = rng.uniform(lo, hi) if rng.random() < sg else np.clip(rng.choice([-1, 1]) * (1 - 10**-rng.uniform(1, 4)), .999 * lo, .999 * hi); x.append(e); l += e
            X.append(np.array(x))
        v = [val(x) for x in X]; x = X[int(np.argmax(v))]; f = max(v); q = .3; t0 = time.time()
        while time.time() - t0 < tmax / 2:
            y = x.copy(); a = rng.random(); i = rng.integers(T) + 1
            if a < .25: y[i] += q * rng.normal(); y[rng.integers(T + 1)] -= q * rng.normal() * (rng.random() < .5)
            elif a < .5: e = q * rng.normal(); y[i] += e; y[min(T, i + rng.integers(1, 4))] -= e
            elif a < .65: y = x + .3 * q * rng.normal(size=T + 1) * (rng.random(T + 1) < .3)
            else:
                k = rng.integers(S.M); e = (1 - np.exp(2 * q * rng.normal())) * (S.b[k] - S.n[k] @ y); i = k % T + 1 if k < 2 * T else (k - 2 * T) % (T + 1); y[i] += e * S.n[k][i if k < 2 * T else 0]; j = min(T, i + (rng.integers(1, 3) if k < 2 * T else 1))
                if rng.random() < .7: y[j] -= e * S.n[k][i if k < 2 * T else 0]
            g = val(y); n += 1
            if g > f: x, f = y, g; q = min(.7, 1.4 * q)
            else: q = max(1e-3, .99 * q)
        res.append(f)
    print(f'E {E:5} T {T:3d} {kind:6s} seed {seed}: worst found {res[0]:.3g} (from a corner), {res[1]:.3g} (from a random walk), {n} states', flush=True)
def derivative():
    for E, x in ((4.3, np.r_[.3, .97, .9, .95, .93, .2, -.3, .25, -.2, -.92, -.95, -.9, -.97, .5, -.45]), (3., np.r_[.05, .98, .97, .93, -.96, .95, -.93, .99, -.98, -.97, -.99, .9, -.92, .95])):
        s = Store(len(x) - 1, E); c, V = s.cond(x, field=True)[:2]; h = 1e-6; F = [(s.cond(x + h * e, field=True), s.cond(x - h * e, field=True)) for e in np.eye(len(x))]; dv = sum((p[1] - q[1])[:, i] / (2 * h) for i, (p, q) in enumerate(F))
        lp = sum(V[:, i] * np.log(p[2] / q[2]) / (2 * h) for i, (p, q) in enumerate(F)) if s.W else 0; W, Store.W = Store.W, None; c0 = s.cond(x, False)[0]; Store.W = W
        print('E', E, 'weight', s.W, 'largest difference', abs(-dv - lp - 2 * (V * s.n).sum(1) / (s.b - s.n @ x) - c).max(), 'effect of shares and weight', abs(c - c0).max())
if __name__ == '__main__':
    a = sys.argv[1:]; Store.W = next((q[2:] for q in a if q.startswith('w=')), None); a = [q for q in a if not q.startswith('w=')]; family(float(a[1]), a[2], float(a[3]), *map(int, a[4:])) if a[0] == 'family' else free(float(a[1]), a[2], float(a[3]), *map(int, a[4:])) if a[0] == 'free' else derivative()
