"""31 §31.24: multipliers from a limit's own speed and from the cluster of near limits; weights that follow a store's scale.
Usage: check_own_speed.py identity | nearest | held | typical 0 (weights w/u) or 1 (falling) | worst T E level|change SECONDS [alpha beta kappa eta].
identity: both identities on polygons with a cost, unequal weights and theta'' = w/(u (1+(u/r)^3)).   typical: one store, exact draws: the constant C, the crowding, the slowest wave of L.
nearest: the identity of Prop. 73 (31 §31.28), limit a with limit b treated first, all pairs, on the same polygons.
held: the identity of Prop. 75 on a tetrahedron, all a: two limits held, both, one or none of them split off; one held, none split off. With two held the field crosses the fourth wall d; there the term F = density at the wall x p^2 x (rate at which V moves u_d) is added.
worst: hill climbing for the state with the largest (1 - c_a) tau_aa/u_a^2; level limits implied by the start get no variable."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.linalg as sl
from check_curvature import poly, SHAPES, one, draws, limits
def state(n, b, x, w, r):
    u = b - n @ x; k = (u / r)**3; t2 = w / (u * (1 + k)); ze = 1 + 3 * k / (1 + k); tau = np.linalg.inv((n.T * t2) @ n); B = n @ tau @ n.T; d = np.diag(B); return u, d, t2 * d, ze, tau, B
def coefficient(n, b, x, w, r, al, be, kap, eta, I, c=None):    # c_a of the field V = -(al/s_a) tau n_a + be sum_b om_b tau n_b, less the price eta (tau_aa/u_a^2) nu' tau nu
    u, d, sg, ze, tau, B = state(n, b, x, w, r); Q, dI, uI = B[I], d[I], u[I]; cost = 0 if c is None else n @ (tau @ c)
    X = ((1 - Q**2 / (dI[:, None] * d[None])) * (Q / dI[:, None]) * (uI[:, None] / u[None])) @ (ze * sg) + (0 if c is None else uI * cost[I] / dI); l = B @ (ze * sg / u) + cost
    z = u[None] / (kap * uI[:, None]); om = 1 / (1 + z * z); dom = -2 * z * om * om / kap * (-d[None] / uI[:, None] + u[None] * Q / uI[:, None]**2)
    cS = om @ l - dom.sum(1) - 2 * (om * Q).sum(1) / uI; nu = be * om; nu[np.arange(len(I)), I] -= al * uI / dI; f = dI / uI**2
    return al * (1 - X) + be * cS - eta * f * np.einsum('ai,ij,aj->a', nu, B, nu), f, X, nu, om @ sg
def identity():
    gx, gw = np.polynomial.legendre.leggauss(24); gx = (gx + 1) / 2; gw = gw / 2; c = np.array([1.3, -.8])
    for name in ('cut', 'corner170'):
        n, b, v = poly(SHAPES[name]); w = np.linspace(.6, 1.5, len(b)); r = np.linspace(.5, .2, len(b)); c0 = v.mean(0); I = np.zeros((4, len(b))); Z = 0; A = np.arange(len(b))
        gu = lambda x: np.array([np.cos(x[0] + 2 * x[1]) + x[1]**2, 2 * np.cos(x[0] + 2 * x[1]) + 2 * x[0] * x[1]]); q = lambda x: state(n, b, x, w, r)[4] @ gu(x)
        for i in A:
            a, d = v[i], v[(i + 1) % len(v)]; ar = abs(np.linalg.det(np.array([a - c0, d - c0])))
            for y, wy in zip(gx, gw):
                for z, wz in zip(gx, gw):
                    rr = 1 - (1 - y)**3; t = z * z * (3 - 2 * z); x = c0 + rr * (a * (1 - t) + d * t - c0); m = ar * rr * 3 * (1 - y)**2 * 6 * z * (1 - z) * wy * wz * np.exp(-c @ x); Z += m
                    u, dd, _, _, tau, _ = state(n, b, x, w, r); h = 1e-4 * min(1, u.min()); J = np.array([(q(x + h * e) - q(x - h * e)) / (2 * h) for e in np.eye(2)]).T; p = n @ q(x) / u; D = J @ tau
                    for k, (al, be) in enumerate(((1, 0), (.7, .4))): cc, _, _, nu, _ = coefficient(n, b, x, w, r, al, be, 2., 0., A, c); I[2 * k] += m * p**2 * cc; I[2 * k + 1] += 2 * m * p * np.einsum('ai,ij,aj->a', n, D, nu @ n) / u
        I /= Z; print(name, 'own speed:', I[0].round(5), '=', I[1].round(5), '\n   with cluster:', I[2].round(5), '=', I[3].round(5), flush=True)
def nearest():
    gx, gw = np.polynomial.legendre.leggauss(24); gx = (gx + 1) / 2; gw = gw / 2; c = np.array([1.3, -.8])
    for name in ('cut', 'corner170'):
        n, b, v = poly(SHAPES[name]); w = np.linspace(.6, 1.5, len(b)); r = np.linspace(.5, .2, len(b)); c0 = v.mean(0); nb = len(b); L = np.zeros((nb, nb)); R = np.zeros((nb, nb)); R0 = np.zeros((nb, nb)); Z = 0
        gu = lambda x: np.array([np.cos(x[0] + 2 * x[1]) + x[1]**2, 2 * np.cos(x[0] + 2 * x[1]) + 2 * x[0] * x[1]]); q = lambda x: state(n, b, x, w, r)[4] @ gu(x)
        for i in range(nb):
            a, d = v[i], v[(i + 1) % len(v)]; ar = abs(np.linalg.det(np.array([a - c0, d - c0])))
            for y, wy in zip(gx, gw):
                for z, wz in zip(gx, gw):
                    rr = 1 - (1 - y)**3; t = z * z * (3 - 2 * z); x = c0 + rr * (a * (1 - t) + d * t - c0); m = ar * rr * 3 * (1 - y)**2 * 6 * z * (1 - z) * wy * wz * np.exp(-c @ x); Z += m
                    u, dd, sg, ze, tau, B = state(n, b, x, w, r); h = 1e-4 * min(1, u.min()); J = np.array([(q(x + h * e) - q(x - h * e)) / (2 * h) for e in np.eye(2)]).T; q0 = n @ q(x); D = J @ tau; cost = n @ (tau @ c)
                    for f in range(nb):                # f is treated first
                        g = B[:, f] / dd[f]; BN = B - np.outer(g, B[f]); nv = n - np.outer(g, n[f]); cN = cost - g * cost[f]; ex = g * q0[f] / u
                        for k in range(nb):
                            if k == f or abs(np.linalg.det(np.array([n[k], n[f]]))) < 1e-9: continue
                            s0 = BN[k, k]; dN = np.maximum(np.diag(BN), 1e-300); th = sg / dd; C2 = BN[k]**2 / (s0 * dN); o = np.arange(nb) != f
                            X = (ze * th * dN * (1 - C2) * BN[k] * u[k] / (s0 * u))[o].sum() + u[k] * cN[k] / s0; pv = nv[k] @ q(x) / u[k]
                            L[k, f] += m * pv**2 * (1 - X); hv = nv[k] @ D @ nv[k] / s0; R0[k, f] -= 2 * m * pv * hv; R[k, f] -= 2 * m * pv * (hv + (ze * th * dN * C2 * ex)[o].sum())
        L /= Z; R /= Z; R0 /= Z; print(name, 'left:', L[L != 0].round(4), '\n   right:', R[L != 0].round(4), '\n   largest difference %.1e of %.2f; without the coupling to the first limit %.1e' % (abs(L - R).max(), abs(L).max(), abs(L - R0).max()), flush=True)
def held(k=20):
    gx, gw = np.polynomial.legendre.leggauss(k); gx = (gx + 1) / 2; gw = gw / 2; gw = gw * 6 * gx * (1 - gx); gx = gx * gx * (3 - 2 * gx); c = np.array([.9, -.6, .4]); w = np.linspace(.6, 1.5, 4); r = np.linspace(.5, .2, 4)
    v = np.array([[0, 0, 0], [1.3, .1, 0], [.2, 1., .3], [.4, .3, 1.1]]); n = []; b = []
    for i in range(4):                                 # the face opposite to corner i, outward normal, u = b - n x
        a = [j for j in range(4) if j != i]; e = np.cross(v[a[1]] - v[a[0]], v[a[2]] - v[a[0]]); e = e / np.linalg.norm(e) * -np.sign(e @ (v[i] - v[a[0]])); n.append(e); b.append(e @ v[a[0]])
    n = np.array(n) * np.array([1, .7, 1.4, 1.1])[:, None]; b = np.array(b) * np.array([1, .7, 1.4, 1.1])
    gu = lambda x: np.array([np.cos(x[0] + 2 * x[1]) + x[1]**2 + x[2], 2 * np.cos(x[0] + 2 * x[1]) + 2 * x[0] * x[1], x[0] + 3 * x[2]**2]); q = lambda x: state(n, b, x, w, r)[4] @ gu(x); L = {}; R = {}; Z = 0
    for x1, w1 in zip(gx, gw):
        for x2, w2 in zip(gx, gw):
            for x3, w3 in zip(gx, gw):
                x = v[0] * (1 - x1) + x1 * (v[1] * (1 - x2) + x2 * (v[2] * (1 - x3) + x3 * v[3])); m = x1**2 * x2 * w1 * w2 * w3 * np.exp(-c @ x); Z += m
                u, dd, sg, ze, tau, B = state(n, b, x, w, r); h = 1e-4 * min(1, u.min()); J = np.array([(q(x + h * e) - q(x - h * e)) / (2 * h) for e in np.eye(3)]).T; q0 = n @ q(x); D = J @ tau; cost = n @ (tau @ c); th = sg / dd
                for a in range(4):
                    for N, N1 in [(N, N1) for i in range(4) for j in range(i) if a not in (i, j) for N, N1 in (((i, j), (i, j)), ((i, j), (i,)), ((i, j), (j,)), ((i, j), ()))] + [((i,), ()) for i in range(4) if i != a]:
                        N, N1 = list(N), list(N1); G = np.linalg.solve(B[np.ix_(N, N)], B[N]).T; BN = B - G @ B[N]; cN = cost - G @ cost[N]; nv = n[a] - G[a] @ n[N]; s0 = BN[a, a]; o = np.array([j not in N for j in range(4)])
                        G1 = np.linalg.solve(B[np.ix_(N1, N1)], B[N1]).T if N1 else np.zeros((4, 0)); B1 = B - G1 @ B[N1]; n1 = n[a] - G1[a] @ n[N1]; ex = G1 @ q0[N1] / u; dN = np.maximum(np.diag(BN), 1e-300)
                        X = (ze * th * (dN - BN[a]**2 / s0) * BN[a] * u[a] / (s0 * u))[o].sum() + u[a] * cN[a] / s0; pv = n1 @ q(x) / u[a]; key = (a, *N, 'split', *N1)
                        L[key] = L.get(key, 0) + m * pv**2 * (1 - X); R[key] = R.get(key, 0) - 2 * m * pv * (n1 @ D @ nv / s0 + (ze * th * BN[a] * B1[a] / s0 * ex)[o].sum())
    F = dict.fromkeys(L, 0.)
    for d in range(4):                                 # wall d: the triangle of the other three corners
        z0, z1, z2 = v[[j for j in range(4) if j != d]]; ar = np.linalg.norm(np.cross(z1 - z0, z2 - z0)) / np.linalg.norm(n[d]) / abs(np.linalg.det(v[1:] - v[0]))
        for x1, w1 in zip(gx, gw):
            for x2, w2 in zip(gx, gw):
                x = z0 * (1 - x1) + x1 * (z1 * (1 - x2) + x2 * z2); m = ar * x1 * w1 * w2 * np.exp(-c @ x); x = x - 1e-7 * n[d] / (n[d] @ n[d]); u, dd, sg, ze, tau, B = state(n, b, x, w, r); qx = q(x)
                for key in L:
                    a = key[0]; k = key.index('split'); N, N1 = list(key[1:k]), list(key[k + 1:])
                    if d in N or d == a: continue
                    G = np.linalg.solve(B[np.ix_(N, N)], B[N]).T; BN = B - G @ B[N]; n1 = n[a] - (np.linalg.solve(B[np.ix_(N1, N1)], B[N1, a]) @ n[N1] if N1 else 0); f = m * (n1 @ qx / u[a])**2 * -u[a] * BN[a, d] / BN[a, a]; F[key] += f
    l, t, f = (np.array([y[z] for z in L]) / Z for y in (L, R, F))
    for name, g in (('two held, both split off', lambda z: len(z) == 6), ('two held, one split off', lambda z: len(z) == 5), ('two held, none split off', lambda z: len(z) == 4), ('one held, none split off', lambda z: len(z) == 3)):
        i = [j for j, z in enumerate(L) if g(z)]; print(f'{name}: {len(i)} cases, left {np.abs(l[i]).min():.3f} to {np.abs(l[i]).max():.3f}, wall term {f[i].min():.3f} to {f[i].max():.3f}, largest difference without it {np.abs(l - t)[i].max():.1e}, with it {np.abs(l + f - t)[i].max():.1e}', flush=True)
def typical(which):
    for m, r0 in (((0, 1e9), (3, 1.))[which],):
        for T, E in ((24, 3.), (40, 6.), (100, 10.), (400, 20.)):
            n, b = one(T, E); every, sets = limits(T, E); s = sets['one per cell']; XX = draws(T, E, 30 if T < 150 else 6); w = np.ones(4 * T); r = np.r_[np.full(2 * T, 1e9), np.full(2 * T, r0)]; C = []; Th = []; G = 0
            t = (np.arange(T) + .5) / T; W = np.array([np.sin(np.pi * (j + 1) * t) for j in range(max(4, int(2 * T / E**2)))]) @ np.tril(np.ones((T, T)))
            for x in XX:
                c, f, X, _, _ = coefficient(n, b, x, w, r, 1., 0., 1., 0., np.arange(4 * T)); C.append(((.3 - c) * f)[2 * T:].max()); tau, B = state(n, b, x, w, r)[4:]; G = G + W @ tau @ W.T / len(XX); g = np.sqrt(np.diag(B)[s]); Th.append(np.linalg.eigvalsh(B[np.ix_(s, s)] / np.outer(g, g))[-1])
            V = np.cov((np.array(draws(T, E, 2000 if T < 150 else 200)) @ W.T).T); lam = sl.eigh(G, V + 1e-9 * np.trace(V) * np.eye(len(V)), eigvals_only=True)[0]
            print(f'weights {"falling like u^-4 beyond one step" if m else "w/u throughout"} | T {T} E {E}: C of the levels at delta 0.3 {max(C):.2f}, crowding {np.median(Th):.1f}, rate of the slowest wave {lam:.3f}', flush=True)
def worst(T, E, kind, tmax, al=4., be=.4, kap=3., eta=.02):
    rng = np.random.default_rng(int(E * 10) + T); n, b = one(T, E); w = np.ones(4 * T); r = np.r_[np.full(2 * T, 1e9), np.ones(2 * T)]; I = (2 * T + np.arange(int(np.floor(E / 2 + 1e-9)), T)) if kind == 'level' else np.arange(2 * T); res = []
    def val(x):
        if (b - n @ x).min() < 1e-7: return None
        c, f, X, _, nS = coefficient(n, b, x, w, r, al, be, kap, eta, I); q = (1 - c) * f; k = int(np.argmax(q)); return q[k], c[k], X[k], f[k], nS[k]
    X0 = draws(T, E, 30); v = [val(x)[0] for x in X0]
    for st in range(3):                                # from: up and down every step at the limit; full to empty and back at full power; the worst typical state
        x = X0[int(np.argmax(v))].copy(); f = val(x); q = .3; t0 = time.time()
        if st == 0: x1 = np.r_[np.full(int(E / 2), .98), E / 2 - int(E / 2) - .02 + .02 * int(E / 2), np.tile([-.97, .97], T)][:T]
        if st == 1:
            z = [.99] * int(E / 2); lev = E / 2 + .99 * int(E / 2); dr = -1
            while len(z) < T:
                room = lev if dr < 0 else E - lev
                if room < .05: dr = -dr; continue
                e = min(.99, room - .01); z.append(dr * e); lev += dr * e
            x1 = np.array(z[:T])
        if st < 2 and val(x1) is not None: x = x1; f = val(x)
        while time.time() - t0 < tmax / 3:
            y = x.copy(); a = rng.random()
            if a < .3: y[rng.integers(T)] += q * rng.normal()
            elif a < .55: i, j = rng.integers(T, size=2); e = q * rng.normal(); y[i] += e; y[j] -= e
            else:
                k = rng.integers(4 * T); i = k % T; e = (1 - np.exp(1.5 * rng.normal())) * (b[k] - n[k] @ y); sgn = n[k][i]; y[i] += e * sgn
                if k >= 2 * T and i + 1 < T and rng.random() < .7: y[i + 1] -= e * sgn
                if k < 2 * T and rng.random() < .5: y[rng.integers(T)] -= e * sgn
            g = val(y)
            if g is not None and g[0] > f[0]: x, f = y, g; q = min(.5, 1.5 * q)
            else: q = max(1e-5, .99 * q)
        res.append(f)
    f = max(res); print(f'T {T} E {E} {kind}: typical {max(v):.1f}, worst found {f[0]:.3g} (three starts {["%.3g" % z[0] for z in res]}); there c {f[1]:.2f}, X {f[2]:.2f}, tau/u^2 {f[3]:.3g}, near limits {f[4]:.1f}', flush=True)
if __name__ == '__main__':
    a = sys.argv[1:]; worst(int(a[1]), float(a[2]), a[3], float(a[4]), *map(float, a[5:])) if a[0] == 'worst' else typical(int(a[1])) if a[0] == 'typical' else nearest() if a[0] == 'nearest' else held(*map(int, a[1:])) if a[0] == 'held' else identity()
