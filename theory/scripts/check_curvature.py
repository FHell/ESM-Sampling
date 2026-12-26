"""31 §31.23: a metric that fades at the walls. Usage: check_curvature.py [identity | explicit | formula | plane | line | store | trial]; each up to a minute.
identity: E (div q)^2 = E tr (grad q)^2 and the identity with multipliers, on polygons with costs and unequal weights.   explicit: the bound of Prop. 65 on polygons.
formula: the curvature R of Hess(sum w u ln u) against its definition; K = sup G/R on simple bodies.
plane:   sup_u E q'Gq / E (Lu)^2 with q = tau grad u by finite elements, beside the constant c_p itself.
line:    the inequality (H) in one variable.   store: crowding number in the local metric.   trial: the averaged inequality for one store, trial functions."""
import sys
import numpy as np, scipy.linalg as sl
from scipy.spatial import Delaunay
rng = np.random.default_rng(3)
def rg(n, u, w, sel=None, c=0.):                     # R, G, tau at rooms u = b - n x for phi = sum w u ln u and the density exp(-c x)
    M = (n.T * (w / u)) @ n; tau = np.linalg.inv(M); B = n @ tau @ n.T; f = (w / u**2 * np.diag(B)) @ n + c
    m = n.T * (w / u**2); R = -.25 * m @ (B**2) @ m.T + (n.T * (w / u**3 * np.diag(B))) @ n - .5 * (n.T * (w / u**2 * (n @ (tau @ f)))) @ n
    p = (n / u[:, None]) if sel is None else (n[sel] / u[sel, None]); return R, p.T @ p, tau
def ratio(R, G): s = 1 / np.sqrt(np.diag(G)); s = np.outer(s, s); e = sl.eigh(R * s, G * s, eigvals_only=True); return 1 / e[0] if e[0] > 0 else np.inf
def parts(n, b, x, w, c=0.):                          # rooms, tau, B_ab = n_a tau n_b, s_a = B_aa/u_a, drift l_a of the room
    u = b - n @ x; tau = np.linalg.inv((n.T * (w / u)) @ n); B = n @ tau @ n.T; return u, tau, B, np.diag(B) / u, n @ (tau @ ((w / u**2 * np.diag(B)) @ n + c))
def poly(verts): v = np.array(verts, float); e = np.roll(v, -1, 0) - v; n = np.c_[e[:, 1], -e[:, 0]]; n /= np.linalg.norm(n, axis=1)[:, None]; return n, np.sum(n * v, 1), v
def reg(k): return [(np.cos(2 * np.pi * i / k), np.sin(2 * np.pi * i / k)) for i in range(k)]
def corner(deg): return [(0, 0), (1, 0), (1, 1), (.5, 1 + .5 * np.tan(np.radians((180 - deg) / 2))), (0, 1)]
SHAPES = dict(square=reg(4), triangle=reg(3), cut=[(0, 0), (1, 0), (1, .5), (.5, 1), (0, 1)], hexagon=reg(6), twelve=reg(12), corner178=corner(178), corner170=corner(170))
def identity():
    gx, gw = np.polynomial.legendre.leggauss(24); gx = (gx + 1) / 2; gw = gw / 2; c = np.array([1.3, -.8])
    for name in ('cut', 'corner178', 'twelve'):
        n, b, v = poly(SHAPES[name]); w = np.linspace(.6, 1.5, len(b)); c0 = v.mean(0); I = np.zeros(6); Z = 0
        gu = lambda x: np.array([np.cos(x[0] + 2 * x[1]) + x[1]**2, 2 * np.cos(x[0] + 2 * x[1]) + 2 * x[0] * x[1]]); q = lambda x: np.linalg.solve((n.T * (w / (b - n @ x))) @ n, gu(x))
        for i in range(len(v)):
            a, d = v[i], v[(i + 1) % len(v)]; ar = abs(np.linalg.det(np.array([a - c0, d - c0])))
            for y, wy in zip(gx, gw):
                for z, wz in zip(gx, gw):
                    r = 1 - (1 - y)**3; t = z * z * (3 - 2 * z); x = c0 + r * (a * (1 - t) + d * t - c0); m = ar * r * 3 * (1 - y)**2 * 6 * z * (1 - z) * wy * wz * np.exp(-c @ x); Z += m
                    u, tau, B, s, l = parts(n, b, x, w, c); h = 1e-4 * min(1, u.min()); J = np.array([(q(x + h * e) - q(x - h * e)) / (2 * h) for e in np.eye(2)]).T; qq = q(x); p = n @ qq / u; ha = np.einsum('ai,ij,aj->a', n, J @ tau, n) / u
                    I += m * np.array([(np.trace(J) - c @ qq)**2, np.trace(J @ J), (p**2 * (l - 2 * s)).sum(), 2 * (p * ha).sum(), (w**2 * ha**2).sum(), (p**2).sum()])
        I /= Z; print(f'{name:10s} E(div q)^2 {I[0]:.5f} = E tr(grad q)^2 {I[1]:.5f} | sum E p^2(l-2s) {I[2]:.5f} = 2 sum E p h {I[3]:.5f} | sum (w h)^2 {I[4]:.4f} | sum p^2 {I[5]:.4f}', flush=True)
def explicit():                                       # 2 s_a - l_a >= delta - C u_a, K = ((1 + sqrt(1 + delta C / gap)) / delta)^2; gap of L from 'plane'
    gap = dict(square=1.414, triangle=2.0, cut=1.787, hexagon=.934, twelve=.467, corner178=1.329, corner170=1.354)
    for name, verts in SHAPES.items():
        n, b, v = poly(verts); c0 = v.mean(0); A = []
        for i in range(len(v)):
            for r in 1 - np.logspace(-6, 0, 40) * .999999:
                for t in np.r_[np.logspace(-5, -1, 12), np.linspace(.12, .88, 16), 1 - np.logspace(-1, -5, 12)]: u, _, _, s, l = parts(n, b, c0 + r * (v[i] * (1 - t) + v[(i + 1) % len(v)] * t - c0), np.ones(len(b))); A.append(np.c_[2 * s - l, u])
        A = np.concatenate(A); r = []
        for d in np.linspace(.05, 1, 20): C = max(0, ((d - A[:, 0]) / A[:, 1]).max()); r.append((((1 + np.sqrt(1 + d * C / gap[name])) / d)**2, d, C))
        print(f'{name:10s} least 2s-l {A[:, 0].min():6.3f}; bound {min(r)[0]:7.1f} with delta {min(r)[1]:.2f}, C {min(r)[2]:.1f}', flush=True)
def formula():
    n = rng.normal(size=(7, 3)); b = np.ones(7); w = rng.uniform(.5, 2, 7); x = np.array([.05, -.03, .02]); c = np.array([.7, -.4, .2]); u = b - n @ x
    T3 = np.einsum('a,ai,aj,ak->ijk', w / u**2, n, n, n); T4 = 2 * np.einsum('a,ai,aj,ak,al->ijkl', w / u**3, n, n, n, n); t = np.linalg.inv((n.T * (w / u)) @ n)
    R = -.25 * np.einsum('iab,jcd,ac,bd->ij', T3, T3, t, t) + .5 * np.einsum('ijab,ab->ij', T4, t) - .5 * np.einsum('ijk,kl,l->ij', T3, t, np.einsum('lab,ab->l', T3, t) + c)
    print('formula, largest error', np.abs(R - rg(n, u, w, None, c)[0]).max())
    for d in (2, 5, 20):
        ns, nc = np.r_[-np.eye(d), np.ones((1, d))], np.r_[np.eye(d), -np.eye(d)]; best = [0, 0]
        for _ in range(3000):
            y = rng.exponential(size=d + 1)**rng.choice([1, 4, 12]); y = np.maximum(y / y.sum(), 1e-5); y /= y.sum(); z = np.clip(rng.uniform(size=d)**rng.choice([1, 4]), 1e-5, 1 - 1e-5); best = [max(best[0], ratio(*rg(ns, y, np.ones(d + 1))[:2])), max(best[1], ratio(*rg(nc, np.r_[1 - z, z], np.ones(2 * d))[:2]))]
        print(f'dimension {d}: simplex K {best[0]:.3f}, cube K {best[1]:.3f} (largest of 3000 points)')
    for k in ('square', 'triangle', 'cut', 'hexagon', 'twelve', 'corner178'):
        n, b, v = poly(SHAPES[k]); c = v.mean(0); K = 0
        for i in range(len(v)):
            for r in 1 - np.logspace(-6, 0, 24) * .999999:
                for s in np.r_[np.logspace(-5, -1, 8), np.linspace(.12, .88, 12), 1 - np.logspace(-1, -5, 8)]: K = max(K, ratio(*rg(n, b - n @ (c + r * (v[i] * (1 - s) + v[(i + 1) % len(v)] * s - c)), np.ones(len(b)))[:2]))
        print(f'{k:10s} K = sup over all points {K:.2f}')
def plane(h):
    for name, verts in SHAPES.items():
        n, b, v = poly(verts); c0 = v.mean(0); k = len(v); nr = int(1 / h); pts = [c0]
        for i in range(1, nr + 1):
            r = 1 - (1 - i / nr)**2
            for j in range(k):
                a, d = v[j], v[(j + 1) % k]; m = max(1, int(np.ceil(np.linalg.norm(d - a) * r / h))); pts += [c0 + r * (a + (d - a) * q / m - c0) for q in range(m)]
        p = np.array(pts); t = Delaunay(p).simplices; J = np.stack([p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]], 1); ar = np.abs(np.linalg.det(J)) / 2; ok = ar > 1e-13; t, J, ar = t[ok], J[ok], ar[ok]
        g = np.einsum('eij,jk->eik', np.linalg.inv(J), np.array([[-1., 1, 0], [-1, 0, 1]])); N = len(p); A, M, Q, D = (np.zeros((N, N)) for _ in range(4))
        for lam in ([2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]):
            x = np.einsum('q,eqd->ed', lam, p[t]); u = b - x @ n.T; m = ar / 3; tau = np.linalg.inv(np.einsum('ea,ai,aj->eij', 1 / u, n, n)); G = np.einsum('ea,ai,aj->eij', 1 / u**2, n, n); tg = tau @ g; L = np.array(lam)
            for X, Y in ((A, np.einsum('e,eki,ekj->eij', m, g, tg)), (Q, np.einsum('e,eki,ekl,elj->eij', m, tg, G, tg)), (M, np.einsum('e,i,j->eij', m, L, L)), (D, np.einsum('e,eki,ekj->eij', m, g, np.linalg.solve(G, g)))): np.add.at(X, (t[:, :, None], t[:, None, :]), Y)
        cp = 1 / sl.eigh(D, M, eigvals_only=True, subset_by_index=[1, 1])[0]; e, V = sl.eigh(A, M); V, e = V[:, 1:], e[1:]; K = np.linalg.eigvalsh((V.T @ Q @ V) / np.outer(e, e))[-1]
        print(f'{name:10s} nodes {N:5d}  c_p {cp:5.2f}  K averaged {K:5.2f}  gap of L {e[0]:.3f}', flush=True)
def line():
    def C(m, Z=2., n=2400):
        a = np.r_[0, np.geomspace(1e-7, Z / 2, n // 2)]; x = np.r_[a, Z - a[::-1][1:]]; c = (x[1:] + x[:-1]) / 2; d = np.diff(x); mc = m(c); mc = mc / np.sum(mc * d); h = np.sum(mc * c * d)
        tau = (np.cumsum((h - c) * mc * d) - (h - c) * mc * d / 2) / mc; K = np.zeros((len(x),) * 2); P = K.copy(); L = K.copy(); i = np.arange(len(d)); k = .5 * mc / d
        for A, s, o in ((K, k, -k), (P, .5 / tau * mc * d / 4, .5 / tau * mc * d / 4), (L, mc * d / 4 / c**2, mc * d / 4 / c**2)): A[i, i] += s; A[i + 1, i + 1] += s; A[i, i + 1] += o; A[i + 1, i] += o
        return sl.eigh(L[1:, 1:], (K + P)[1:, 1:], eigvals_only=True, subset_by_index=[len(x) - 2] * 2)[0]
    print('flat', round(C(lambda z: 1 + 0 * z), 2))
    for c in (3, 10, 18): print(f'cost over the length {2 * c}: near wall {C(lambda z: np.exp(-c * z)):.2f}  far wall {C(lambda z: np.exp(-c * (2 - z))):.2f}')
    for a in (.5, 1, 2, 4): print(f'density z^{a}: {C(lambda z: z**a):.2f}')
    for dl in (1e-1, 1e-2, 1e-3, 1e-4): print(f'density z + {dl:g}: {C(lambda z: z + dl):.2f}')
def one(T, E): I = np.eye(T); L = np.tril(np.ones((T, T))); return np.r_[I, -I, L, -L], np.r_[np.ones(2 * T), np.full(2 * T, E / 2)]     # changes in [-1, 1], levels in [0, E], start E/2, flat law
def draws(T, E, k, h=.05):                                # exact up to the grid h: weights of the future backwards, then forwards
    g = np.arange(h / 2, E, h); W = (np.abs(g[:, None] - g[None]) < 1).astype(float); f = np.ones((T + 1, len(g))); out = []
    for t in range(T - 1, -1, -1): f[t] = W @ f[t + 1]; f[t] /= f[t].max()
    while len(out) < k:
        i = len(g) // 2; x = [E / 2]
        for t in range(T): p = W[i] * f[t + 1]; i = rng.choice(len(g), p=p / p.sum()); x.append(g[i] + rng.uniform(-h / 2, h / 2))
        d = np.diff(x)
        if np.abs(d).max() < 1: out.append(d)
    return out
def limits(T, E): every = max(1, int(round(E * E / 4))); lev = np.arange(every - 1, T, every); return every, {'every level': np.arange(4 * T), 'one per cell': np.r_[np.arange(2 * T), 2 * T + lev, 3 * T + lev]}
def store():
    for E, T in ((1.5, 60), (3, 60), (6, 120), (10, 240), (20, 480)):
        n, b = one(T, E); every, sets = limits(T, E); w = np.r_[np.ones(2 * T), np.full(2 * T, .3)]; r = {k: [] for k in sets}; K = {k: [] for k in sets}
        for d in draws(T, E, 8 if T > 200 else 20):
            for k, sel in sets.items():
                R, G, tau = rg(n, b - n @ d, w, sel); B = n[sel] @ tau @ n[sel].T; s = np.sqrt(np.diag(B)); C = B / np.outer(s, s); r[k].append((np.linalg.eigvalsh(C**2)[-1], np.linalg.eigvalsh(C)[-1])); K[k].append(ratio(R, G))
        print(f'E {E:4} T {T:4d} one per {every:3d}: ' + ' | '.join(f'{k}: squared {np.median(np.array(r[k])[:, 0]):5.1f} (largest {np.array(r[k])[:, 0].max():5.1f}), plain {np.median(np.array(r[k])[:, 1]):5.1f}; G/R at a point, median {np.median(K[k]):5.1f}' for k in sets), flush=True)
def trial():
    for T, E, N in ((12, 1.5, 4000), (24, 3., 3000), (24, 6., 3000), (50, 10., 1500)):
        n, b = one(T, E); every, sets = limits(T, E); w = np.r_[np.ones(2 * T), np.full(2 * T, .3)]; L = np.tril(np.ones((T, T))); t = np.arange(1, T + 1) / (T + 1); half = []
        V = np.r_[np.eye(T), L / E, [np.sin(np.pi * k * t) @ L / E for k in (1, 2, 3)]]; X = draws(T, E, N); g = np.r_[V, V, V]
        for part in (0, 1):
            A = {k: 0. for k in sets}; Bm = 0.
            for x in X[part::2]:
                u = b - n @ x; tau = np.linalg.inv((n.T * (w / u)) @ n); f = (w / u**2 * np.einsum('ai,ij,aj->a', n, tau, n)) @ n; s = V @ x
                G = np.r_[V, 2 * s[:, None] * V, 3 * (s**2)[:, None] * V]; h = np.r_[0 * s, 2 + 0 * s, 6 * s]; Lu = h * np.einsum('ki,ij,kj->k', g, tau, g) - G @ (tau @ f); q = G @ tau; Bm = Bm + np.outer(Lu, Lu)
                for k, sel in sets.items(): P = (q @ n[sel].T) / u[sel]; A[k] = A[k] + P @ P.T
            half.append((A, Bm))
        for k in sets:
            r = []
            for i in (0, 1): A1, B1 = half[i][0][k], half[i][1]; d = np.sqrt(np.diag(B1)); y = sl.eigh(A1 / np.outer(d, d), B1 / np.outer(d, d) + 1e-6 * np.eye(len(d)))[1][:, -1] / d; r.append((y @ half[1 - i][0][k] @ y) / (y @ half[1 - i][1] @ y))
            print(f'T {T} E {E} {k} ({every}): averaged ratio, best of {len(g)} trial functions, chosen on one half and tested on the other: {r[0]:.2f} {r[1]:.2f}', flush=True)
if __name__ == '__main__':
    k = sys.argv[1] if len(sys.argv) > 1 else 'formula'; dict(identity=identity, explicit=explicit, formula=formula, plane=lambda: plane(float(sys.argv[2]) if len(sys.argv) > 2 else .05), line=line, store=store, trial=trial)[k]()
