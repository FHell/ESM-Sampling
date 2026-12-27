"""31 §31.36, Theorem 93: nodes with units, shedding s >= 0, dump d >= 0 (from the balance), one store (charge h, release r, level x, cyclic year), links with limits. For every near limit the field of Prop. 91:
V = sum over its directions e of w f e, 1/f = 1/u_a + sum t^2 / u over the rooms that e raises (but for levels inside a block). Checked at random states with nearly everything at its limit:
gain 2 (-V u_a) / u_a + div V (difference quotients) against a quarter of delta = min 1 / (sum of t) >= eta^2 / 6; price; largest eigenvalue of the sum of z z'; shedding and dump: free if u <= kappa delta / (8 n^2), else the mean of the others, sum of the weights <= 1 + 8 n^2 / delta; never both tied at one node and step.
Usage: check_grid.py [seed] [states] [nodes] [steps]   (seeds side by side; ring of links, with chords from 4 nodes on)"""
import sys, numpy as np
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); states = int(sys.argv[2]) if len(sys.argv) > 2 else 12
N, K, T, eta = (int(sys.argv[3]) if len(sys.argv) > 3 else 3), 2, (int(sys.argv[4]) if len(sys.argv) > 4 else 16), .9; LK = [(i, (i + 1) % N) for i in range(N)] + [(i, i + 2) for i in range(0, N - 2, 3) if N > 3]; L = len(LK); W = 2 * N + N * K + L                # per step: s, h, units, links; then levels
nz = T * (W + N); iS = lambda i, t: (t % T) * W + i; iH = lambda i, t: (t % T) * W + N + i; iG = lambda i, k, t: (t % T) * W + 2 * N + i * K + k; iF = lambda l, t: (t % T) * W + 2 * N + N * K + l; iX = lambda i, t: T * W + (t % T) * N + i
def system(rng):
    gb = rng.uniform(.3, 2, (N, K)); F = rng.uniform(.3, 1.5, L); hb = rng.uniform(.5, 1, N); rb = rng.uniform(.5, 1, N); E = 3 * np.maximum(eta * hb, rb / eta) * rng.uniform(1, 1.6, N); names, A, b = [], [], []
    def add(name, row, c): names.append(name); A.append(row); b.append(c)
    for t in range(T):
        for i in range(N):
            e = np.zeros(nz); e[iS(i, t)] = 1; add(('s', i, t), e, 0.); r = np.zeros(nz); r[iH(i, t)] = eta**2; r[iX(i, t)] = -eta; r[iX(i, t - 1)] = eta          # release from the storage equation
            q = np.zeros(nz); q[iH(i, t)] = 1; add(('h', i, t), q, 0.); add(('H', i, t), -q, hb[i]); add(('r', i, t), r, 0.); add(('R', i, t), -r, rb[i]); d = e + r - q
            for k in range(K): g = np.zeros(nz); g[iG(i, k, t)] = 1; add(('g', i, k, t), g, 0.); add(('G', i, k, t), -g, gb[i, k]); d = d + g
            for l, (p, o) in enumerate(LK): d[iF(l, t)] += (o == i) - (p == i)
            add(('d', i, t), d, None); x = np.zeros(nz); x[iX(i, t)] = 1; add(('x', i, t), x, 0.); add(('X', i, t), -x, E[i])
        for l in range(L): f = np.zeros(nz); f[iF(l, t)] = 1; add(('f', l, t), f, F[l]); add(('F', l, t), -f, F[l])
    return names, np.array(A), b, dict(gb=gb, F=F, hb=hb, rb=rb, E=E)
def state(S, rng):
    tiny = lambda: np.exp(rng.uniform(-16, -9)); z = np.zeros(nz)
    def pick(w, p=.45): u = rng.random(); return tiny() if u < p else w - tiny() if u < 2 * p else rng.uniform(0, w)
    for i in range(N):
        cp, cm = eta * S['hb'][i], S['rb'][i] / eta; E = S['E'][i]; x = np.zeros(T + 1); x[0] = tiny() if rng.random() < .5 else rng.uniform(0, E); up = True
        for t in range(1, T):                                                     # runs at full power, turning at the limits; the last steps lead back to the start
            back = x[0] - x[t - 1]; left = T - t; y = x[t - 1] + (cp if up else -cm) * (1 - tiny() if rng.random() < .85 else rng.random()); up = up if rng.random() < .8 else not up
            y = min(max(y, x[0] - left * cp * .98), x[0] + left * cm * .98)
            if y >= E: y = E - tiny(); up = False
            if y <= 0: y = tiny(); up = True
            x[t] = y
        x[T] = x[0]
        for t in range(1, T + 1):
            c = x[t] - x[t - 1]; lo, hi = max(0, c / eta), min(S['hb'][i], (S['rb'][i] / eta + c) / eta); z[iX(i, t)] = x[t]; z[iH(i, t)] = lo + min(max(pick(hi - lo), min(1e-7, .05 * (hi - lo))), hi - lo - min(1e-7, .05 * (hi - lo)))
        for t in range(T):
            z[iS(i, t)] = pick(.5)
            for k in range(K): z[iG(i, k, t)] = pick(S['gb'][i, k])
    for t in range(T):
        for l in range(L): z[iF(l, t)] = pick(2 * S['F'][l]) - S['F'][l]
    return z
def setup(rng):
    names, A, b, S = system(rng); z = state(S, rng); D = {n: a for a, n in enumerate(names)}; b = [(np.exp(rng.uniform(-16, -9)) if rng.random() < .6 else rng.uniform(0, .5)) - A[a] @ z if v is None else v for a, v in enumerate(b)]
    return names, D, A, np.array(b), S, z
class Fields:
    def __init__(o, names, D, A, b, S): o.names, o.D, o.A, o.b, o.S = names, D, A, b, S; o.n = [2 * 4 * S['E'][i] / min(eta * S['hb'][i], S['rb'][i] / eta) + 2 for i in range(N)]; o.g = [1 + np.log(m) / np.log(4) for m in o.n]
    def u(o, z, name): a = o.D[name]; return o.A[a] @ z + o.b[a]
    def ends(o, z, i, t, right, sg):                                              # doors for a block of levels shifted by sg (+-1) with t as its last level: [(last level, coordinate step dh, share)]; release follows from h and x
        out, left = [], 1.; S = o.S; cp, cm = eta * S['hb'][i], S['rb'][i] / eta; rises = (sg < 0) == right; tau = t + 1 if right else t
        for _ in range(T // 2):
            q = (('r', i, tau % T), min(eta * cp / 4, S['rb'][i] / 2), 0.), (('H', i, tau % T), S['hb'][i] / 2, 1 / eta) if rises else (('h', i, tau % T), min(cm / 4 / eta, S['hb'][i] / 2), -1 / eta)
            q = q if rises else (q[1], (('R', i, tau % T), S['rb'][i] / 2, 0.))
            for name, sc, dh in q:
                p = min(1., (o.u(z, name) / sc)**o.g[i]); out.append((tau - 1 if right else tau, tau, dh, left * p)) if p > 0 else None; left *= 1 - p
                if left <= 0: return out
            tau += 1 if right else -1
        raise RuntimeError('block too long')
    def block(o, z, i, t, right, sg, amount):                                     # levels from t on shifted by sg x amount: [(direction, share, levels at an end)]
        out = []
        for last, tau, dh, p in o.ends(z, i, t, right, sg):
            e = np.zeros(nz)
            for j in (range(t, last + 1) if right else range(last, t + 1)): e[iX(i, j)] += sg * amount
            e[iH(i, tau)] += dh * amount; out.append((e, p, {last % T}))
        return out
    def change(o, z, i, t, sg, amount):                                           # the change into level t moves by sg x amount: levels after it, or those before it the other way
        E = o.S['E'][i]; room = o.u(z, ('x' if sg < 0 else 'X', i, t % T)); w = min(1., max(0., 4 * (room / E - .25))); out = []
        if w > 0: out += [(e, w * p, q) for e, p, q in o.block(z, i, t, True, sg, amount)]
        if w < 1: out += [(e, (1 - w) * p, q) for e, p, q in o.block(z, i, t - 1, False, -sg, amount)]
        return out
    def supply(o, i, t, up):                                                      # limits of the node whose lowering raises (up) or lowers the supply
        q = [('G' if up else 'g', i, k, t) for k in range(K)] + ([('h', i, t), ('R', i, t)] if up else [('H', i, t), ('r', i, t)])
        for l, (p, r) in enumerate(LK): q += [('F' if (r == i) == up else 'f', l, t)] if i in (p, r) else []
        return q
    def own(o, z, name):                                                          # directions that lower this limit by 1, dump follows
        k = name[0]; one = np.zeros(nz)
        if k in 'gG': _, i, q, t = name; one[iG(i, q, t)] = -1 if k == 'g' else 1; one[iS(i, t)] = 1 if k == 'g' else 0; return [(one, 1., set())]
        if k in 'fF': _, l, t = name; a, c = LK[l]; one[iF(l, t)] = 1 if k == 'F' else -1; one[iS(a if k == 'F' else c, t)] = 1; return [(one, 1., set())]
        _, i, t = name
        if k in 'hR': one[iH(i, t)] = -1 if k == 'h' else 0; return [(e + one, p, q) for e, p, q in o.change(z, i, t, -1, eta if k == 'h' else 1 / eta)]
        if k in 'Hr': one[iH(i, t)] = 1 if k == 'H' else 0; one[iS(i, t)] = 1; return [(e + one, p, q) for e, p, q in o.change(z, i, t, 1, eta if k == 'H' else 1 / eta)]
        sg = -1 if k == 'x' else 1; out = []
        for e1, p1, q1 in o.block(z, i, t, True, sg, 1.):
            for e2, p2, q2 in o.block(z, i, t, False, sg, 1.): e = e1 + e2; e[iX(i, t)] -= sg; out.append((e, p1 * p2, q1 | q2))
        return out
    def fix(o, e):                                                                # ends of blocks where the supply falls: shedding rises by it
        e = e.copy()
        for i in range(N):
            for t in range(T):
                if e[iS(i, t)] >= 0:
                    d = o.A[o.D[('d', i, t)]] @ e
                    if d < -1e-12: e[iS(i, t)] -= d
        return e
    def dirs(o, z, name):
        if name[0] not in 'sd': return [(o.fix(e), p, q) for e, p, q in o.own(z, name)]
        k, i, t = name; Q = o.supply(i, t, k == 's'); other = ('d' if k == 's' else 's', i, t); u = [o.u(z, q) for q in Q] + [o.u(z, other)]; kap = sum(u) - o.u(z, name); n = len(u); w = [min(1., max(0., 2 * n * v / kap - 1)) for v in u]; tot = sum(w); out = []
        one = np.zeros(nz); one[iS(i, t)] = -1
        for q, v in zip(Q, w):
            if v == 0: continue
            for e, p, m in o.own(z, q):
                e = e.copy(); e[iS(i, t)] = -1 if k == 's' else 0                 # the supply that q gives replaces shedding; or what q takes away comes out of the dump
                if q[0] in 'fF': a, c = LK[q[1]]; far = c if a == i else a; e[iS(far, t)] = 1 if k == 's' else 0
                f = e.copy(); f[iS(i, t)] = -2; f = o.fix(f); f[iS(i, t)] = e[iS(i, t)]; out.append((f, v * p / tot, m))
        if w[-1] > 0: out.append((one, w[-1] / tot, set()))
        return out
    def field(o, z, name):
        a = o.D[name]; V = np.zeros(nz); low = 9.; u = o.A @ z + o.b
        for e, p, q in o.dirs(z, name):
            t = o.A @ e; assert abs(t[a] + 1) < 1e-9, (name, t[a]); R = [b for b in np.flatnonzero(t > 1e-12) if o.names[b][0] not in 'xX' or o.names[b][2] in q]; V += p * e / (1 / u[a] + (t[R]**2 / u[R]).sum()); low = min(low, 1 / max(1., t[R].sum()))
        return V, low
best, price, lam, count, ties, worst, both = 9., 0., 0., 0, 0, 0., 0; u0 = 2e-5; DE = eta**2 / 6; long_ = 0; dmin = 9.
for it in range(states):
    names, D, A, b, S, z = setup(rng); u = A @ z + b
    if u.min() <= 0: continue
    o = Fields(names, D, A, b, S); M = (A.T / u) @ A; C = np.linalg.cholesky(M); tau = np.linalg.inv(M); Z = []; near = []; tied = set()
    for a in np.flatnonzero(u <= u0):
        k = names[a]
        if k[0] in 'sd':
            Q = [o.u(z, q) for q in o.supply(k[1], k[2], k[0] == 's')] + [o.u(z, ('d' if k[0] == 's' else 's', k[1], k[2]))]; kap = sum(Q) - u[a]; n = len(Q)
            if u[a] > kap * DE / (8 * n**2): ties += 1; tied.add(k); worst = max(worst, sum(Q) / u[a] / (1 + 8 * n**2 / DE)); continue
        near.append(a)
    both += sum(('d', i, t) in tied for k, i, t in tied if k == 's')
    for a in near:
        try: V, dl = o.field(z, names[a])
        except RuntimeError: long_ += 1; continue
        dmin = min(dmin, dl); v = np.sqrt(A[a] @ tau @ A[a]) / u[a] * (C.T @ V); Z.append(v); price = max(price, v @ v)
        if rng.random() < min(.12, 60 / len(near)):
            div = 0.
            for j in np.flatnonzero(V):
                c = np.abs(A[:, j]); h = 1e-3 * (u[c > 0] / c[c > 0]).min(); y = z.copy(); y[j] += h; w = z.copy(); w[j] -= h; div += (o.field(y, names[a])[0][j] - o.field(w, names[a])[0][j]) / (2 * h)
            g = -2 * (A[a] @ V) / u[a] + div; best = min(best, g / dl)
    count += len(near)
    if Z: Z = np.array(Z); lam = max(lam, np.linalg.eigvalsh(Z @ Z.T)[-1])
print('%d near limits with a field at %d states (%d tied, %d times both at one node and step, their weights at most %.3f of the bound; %d blocks longer than half the year): gain at least %.2f delta (>= 0.25), smallest delta %.3f, price at most %.2f, largest eigenvalue %.2f' % (count, states, ties, both, worst, long_, best, dmin, price, lam))
