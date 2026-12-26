"""31 §31.25: corners of a store's polytope; the multiplier that moves a limit's share of a balance (Prop. 68) and its form for chains of touches.
Usage: check_corner_chains.py single | derivative | chain NAME SECONDS [theta q p] | names.
single: closed form at the corner over a product of simplices against numerical derivatives.   derivative: the chain's condition against the numerical divergence of the field.
chain: minimiser over all states of a corner (scale free): smallest condition for levels and changes without and with the balances, largest price, and the constant 1/eta they give together."""
import sys, time, numpy as np
from scipy.optimize import minimize
zz = lambda s, k, j=1: [(s, s, j, j)] * k; up = lambda k: [(0, 1, k, 0)]; dn = lambda k: [(1, 0, 0, k)]     # segment: side from, side to (0 empty, 1 full), steps up, steps down at full power
SH = {'run3': dn(3), 'run10': dn(10), 'run40': dn(40), 'cycle10': dn(10) + up(10), 'cycle40': dn(40) + up(40), 'cycles10': (dn(10) + up(10)) * 2, 'cycles40': (dn(40) + up(40)) * 2, 'cycles1': (up(1) + dn(1)) * 4, 'cycles3': (up(3) + dn(3)) * 3,
      'zigzag4': zz(0, 4), 'zigzag8': zz(0, 8), 'zigzag16': zz(0, 16), 'zigzag32': zz(0, 32), 'uneven': zz(0, 1, 3) + zz(0, 1) + zz(0, 1, 6) + zz(0, 1) + zz(0, 1, 2), 'mixed10': zz(0, 2) + up(10) + zz(1, 2), 'mixed40': zz(0, 2) + up(40) + zz(1, 2),
      'mixed80': zz(0, 2) + up(80) + zz(1, 2), 'there_and_back30': zz(0, 2) + up(30) + dn(30) + zz(0, 2), 'there_and_back7': zz(0, 4) + up(7) + dn(7) + zz(0, 4), 'both_sides20': up(20) + zz(1, 3) + dn(20) + zz(0, 3), 'short_mixed': (up(2) + dn(2)) * 2 + zz(0, 2)}
class Corner:                                             # coordinates: first level, rooms of all changes.  A x = all rooms (levels first); m: balances (rows of 0/1), ln: their steps
    def __init__(s, segs):
        K = sum(p + q for *_, p, q in segs); mL = s.mL = len(segs) + 1; M = s.M = mL + K; lev = np.zeros(K + 1); lev[0] = 1; rows = [lev * (1 - 2 * segs[0][0])]; R = []; pos = mL; i = 1; s.idx = list(range(mL)); s.segs = segs
        for j, (a, b, p, q) in enumerate(segs):
            for h in range(p + q): lev = lev.copy(); lev[i] = -1 if h < p else 1; i += 1
            rows.append(lev * (1 - 2 * b)); r = np.zeros(M); r[j] = 1 - 2 * a; r[j + 1] = -(1 - 2 * b); r[pos:pos + p] = -1; r[pos + p:pos + p + q] = 1; s.idx += [pos, pos + p] if a == b else [pos, pos + p + q - 1]; pos += p + q; R.append(r)
        s.A = np.vstack([rows, np.eye(K + 1)[1:]]); m, st, en, ln = [], [], [], []
        for i in range(len(R)):
            for j in range(i + 1, len(R) + 1):
                r = sum(R[i:j])
                for sg in (1, -1): m.append((r * sg > 0).astype(float)); st.append(i); en.append(j); ln.append(abs(r[mL:]).sum())
        s.m = np.array(m); s.ln = np.array(ln); L = np.arange(M)[:, None] < mL; o = np.arange(M)[:, None]; s.gs = (s.m.T * np.where(L, o == np.array(en), True), s.m.T * (L & (o == np.array(st))))     # levels: balances to the left, to the right; changes: all that contain them
    def field(s, x, th, q, p):                            # condition c_a = -div V + 2 grad u.V/u and price tau_aa/u^2 |nu|^2 of V_a = tau nu_a, nu_a = grad u_a - th u_a sum_sides grad log rho; rho = (sum (r/ln^q)^-p)^(-1/p); all weights 1
        A = s.A; u = A @ x; t2 = 1 / u; tau = np.linalg.inv((A.T * t2) @ A); B = A @ tau @ A.T; d = np.diag(B); l = B @ (t2 * d / u); r = s.m @ u; c0 = 2 * d / u - l; c = c0.copy(); nu = np.eye(s.M); y = (r / s.ln**q)**-p; mr = s.m / r[:, None]; Gl = ((mr @ B) * mr).sum(1); Ll = (s.m @ l) / r
        for g in s.gs:
            t = g * y; z = t.sum(1, keepdims=True); t = np.divide(t, z, out=np.zeros_like(t), where=z > 0); v = t @ mr; Bv = v @ B; c += th * (u * (t @ Ll + p * (Bv * v).sum(1) - (p + 1) * (t @ Gl)) - np.diag(Bv)); nu -= th * u[:, None] * v
        return c0, c, d / u**2 * ((nu @ B) * nu).sum(1), nu @ A @ tau, B
    def point(s, z):                                      # free coordinates: log levels; per zigzag the log of the slack, per run the share of its first step
        n = s.mL; u = np.exp(z[:n] - z[:n].max()); z = z[n:]; rest = []
        for j, (a, b, p, q) in enumerate(s.segs):
            if a == b: r = max(u[j], u[j + 1]) + np.exp(z[j]); e, f = (r - u[j + 1], r - u[j])[::1 - 2 * a]; rest += [e / p] * p + [f / q] * q
            else: w = np.ones(p + q); w[0] = np.exp(z[j]); rest += list((u[j] + u[j + 1]) * w / w.sum())
        return np.r_[u[0] * (1 - 2 * s.segs[0][0]), rest]
def chain(name, tmax, th=5., q=0., p=4., al=3.):
    s = Corner(SH[name]); D = 2 * len(s.segs) + 1; rng = np.random.default_rng(1); best = {}; n = 0; L = s.idx[:s.mL]; ch = s.idx[s.mL:]
    goals = {'level, no balances': (L, lambda F, a: F[0][a]), 'change, no balances': (ch, lambda F, a: F[0][a]), 'level': (L, lambda F, a: F[1][a]), 'change': (ch, lambda F, a: F[1][a]), 'price': (s.idx, lambda F, a: -F[2][a]), '1/eta': (s.idx, lambda F, a: -al**2 * F[2][a] / max(al * F[1][a] - 1, 1e-3))}; t0 = time.time(); clip = lambda z: np.maximum(z - z[:s.mL].max(), -14).clip(None, 14)
    def crowd(F, I): g = np.sqrt(np.diag(F[4])[I]); return -np.linalg.eigvalsh(F[4][np.ix_(I, I)] / np.outer(g, g))[-1]
    goals['crowding, changes'] = ([0], lambda F, a: crowd(F, np.arange(s.mL, s.M))); goals['crowding, all'] = ([0], lambda F, a: crowd(F, np.arange(s.M)))
    while time.time() - t0 < tmax:
        for k, (ids, f) in goals.items():
            Z = []; S = []                                # half the starts: levels nearly equal, slacks on the scale of their differences
            for _ in range(8):
                e = 1. if rng.random() < .5 else 10**-rng.uniform(.5, 4.5); sc = np.r_[np.full(s.mL, e), np.ones(D - s.mL)]; z = rng.normal(0, rng.choice([.5, 2, 4]), D) * sc; run = np.array([g[0] != g[1] for g in s.segs]); z[s.mL:] += np.where(run, 0, np.log(e)); Z.append(clip(z)); S.append(sc)
            v = [(f(F, a), i, a) for i, z in enumerate(Z) for F in [s.field(s.point(z), th, q, p)] for a in ids]; _, i, a = min(v)
            def h(y):
                z = Z[i] + S[i] * y
                if abs(z - z[:s.mL].max()).max() > 15: return 1e3
                return f(s.field(s.point(z), th, q, p), a)
            r = minimize(h, np.zeros(D), method='L-BFGS-B', options=dict(maxiter=60, eps=1e-5)); best[k] = min(best.get(k, 1e9), r.fun, min(v)[0])
        n += 1
    print(f'{name:16s} theta {th} q {q} p {p}: smallest condition without balances {best["level, no balances"]:6.2f} {best["change, no balances"]:6.2f} | with: levels {best["level"]:5.2f} changes {best["change"]:5.2f} | largest price {-best["price"]:5.1f} | 1/eta at alpha {al}: {-best["1/eta"]:5.1f} | crowding of changes {-best["crowding, changes"]:.1f}, all {-best["crowding, all"]:.1f} ({n} rounds)', flush=True)
def single():
    rng = np.random.default_rng(1)
    for k, w, e in ((3, 1., 0.), (10, 1., 0.), (10, .06, 0.), (6, .3, 2.)):
        kap = 1 + w + e; er = [0, 0]; N = np.vstack([np.eye(k + 1), np.append(np.ones(k), -1.)]); W = np.append(np.ones(k), [w, w]); R = np.append(np.ones(k), 0.)
        tau = lambda x: np.linalg.inv((N.T * (W / (N @ x))) @ N + e / (R @ x) * np.outer(R, R))
        for _ in range(20):
            x = np.exp(rng.normal(0, 2, k)); x = np.append(x, x.sum() * rng.random()); u = N @ x; al = u / (R @ x); H = [1e-5 * min(x[i], x[:k].sum() - x[k] if i == k else 1e9) * np.eye(k + 1)[i] for i in range(k + 1)]
            for j, V in enumerate((lambda x: N @ tau(x), lambda x: (N - np.outer(N @ x, R) / (R @ x)) @ tau(x))): c = W * (-sum((V(x + h) - V(x - h))[:, i] / (2 * h[i]) for i, h in enumerate(H)) + 2 * (V(x) * N).sum(1) / u); f = np.append(1 + (k - 2) * al[:k], np.ones(2)); er[j] = max(er[j], abs(c - f + (0 if j else W * (k - 1) / kap * al)).max())
        print(f'k {k} w {w} e {e}: closed forms off by {er[0]:.1e} (plain), {er[1]:.1e} (share of r)')
def derivative():
    from scipy.optimize import linprog
    rng = np.random.default_rng(3)
    for nm in ('zigzag4', 'cycles3', 'short_mixed'):
        s = Corner(SH[nm]); x = s.point(rng.normal(0, 1, 2 * len(s.segs) + 1)); h = 1e-6 * (s.A @ x).min() / abs(s.A @ x).max(); V = lambda x: s.field(x, 5., .25, 4.)[3]; u = s.A @ x; dv = sum((V(x + e) - V(x - e))[:, i] / 2e-6 for i in range(len(x)) for e in [1e-6 * np.eye(len(x))[i]]); print(nm, 'largest difference', abs(-dv + 2 * (V(x) * s.A).sum(1) / u - s.field(x, 5., .25, 4.)[1]).max())
if __name__ == '__main__':
    a = sys.argv[1:]; chain(a[1], float(a[2]), *map(float, a[3:])) if a[0] == 'chain' else single() if a[0] == 'single' else derivative() if a[0] == 'derivative' else print(*SH)
