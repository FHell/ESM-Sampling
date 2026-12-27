"""31 §31.35, Prop. 91 (one store, every limit, any number of touches): levels 0 < x_t < E, changes below 1. For a near limit a the field V_a = sum of p f e over shifts e of a block of levels that starts at a:
1/f = 1/u_a + 1/(rooms that the shift raises: the level at the block's end to the other limit, the far side of the change where the block ends); p: at every change passed a share min(1, (2r)^g) ends the block, g = 1 + log_4(2E + 1).
Checked at paths full of touches and of changes at full power: gain 2 (-V u_a) / u_a + div V >= 1/8 (div by difference quotients), tau_aa M(V, V) / u_a^2 <= 3, largest eigenvalue of the sum over all near limits of z z', z = M^(1/2) V tau_aa^(1/2) / u_a, against 3 x 14.
Usage: check_one_store.py [seed] [paths]   (seeds side by side)"""
import sys, numpy as np
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); paths = int(sys.argv[2]) if len(sys.argv) > 2 else 60
def ends(x, i, E, g):                                                             # lower the block i..j: (j, share, sum of 1 / raised rooms, their number) for every end j to the right
    out = []; left = 1.; j = i; T = len(x)
    while True:
        if j == T - 1: out.append((j, left, 1 / (E - x[j]))); return out
        r = 1 - (x[j + 1] - x[j]); p = min(1., (2 * r)**g)
        if p > 0: out.append((j, left * p, 1 / (E - x[j]) + 1 / (2 - r)))
        left *= 1 - p
        if left == 0: return out
        j += 1
def level(x, i, E, g):                                                            # lower limit of level i: V of Prop. 91
    T = len(x); R = ends(x, i, E, g); L = [(T - 1 - j, p, s) for j, p, s in ends(x[::-1], T - 1 - i, E, g)]; V = np.zeros(T)
    for jl, pl, sl in L:
        for jr, pr, sr in R: V[jl:jr + 1] -= pl * pr / (1 / x[i] + sl + sr)
    return V
def up(x, i, E, g):                                                               # room 1 - (x_i - x_(i-1)): raise a block that starts at i, or lower one that ends at i - 1
    T = len(x); r = 1 - (x[i] - x[i - 1]); a = min(1., max(0., 2 * (E - x[i]) - .5)); V = np.zeros(T)
    if a > 0:
        for j, p, s in ends(E - x, i, E, g): V[i:j + 1] += a * p / (1 / r + s)
    if a < 1:
        for j, p, s in ends(x[::-1], T - i, E, g): V[T - 1 - j:i] -= (1 - a) * p / (1 / r + s)
    return V
def field(kind, x, i, E, g):
    if kind == 0: return level(x, i, E, g)
    if kind == 1: return -level(E - x, i, E, g)
    if kind == 2: return up(x, i, E, g)
    return -up(E - x, i, E, g)
room = lambda kind, x, i, E: (x[i], E - x[i], 1 - x[i] + x[i - 1], 1 + x[i] - x[i - 1])[kind]
def path(E, T):
    x = np.zeros(T); tiny = lambda: np.exp(rng.uniform(-14, -6.5)); x[0] = tiny() if rng.random() < .7 else rng.uniform(0, E); s = 1; left = rng.integers(1, int(E) + 2)
    for t in range(1, T):
        r = tiny() if rng.random() < .93 else rng.uniform(0, 1.5); y = x[t - 1] + s * (1 - r); left -= 1; hit = False
        if y >= E - 1e-9: y = E - tiny(); hit = True
        if y <= 1e-9: y = tiny(); hit = True
        x[t] = y
        if hit or left <= 0: s = -s; left = rng.integers(1, int(2 * E) + 2) if not hit else rng.integers(1, int(E) + 2)
    return x
low, price, lam, count, most, form = 9., 0., 0., 0, 0, 0.
for it in range(paths):
    E = float(rng.integers(2, 14)) if rng.random() < .7 else rng.uniform(2, 14); T = int(rng.integers(20, 90)); x = path(E, T)
    if min(x.min(), E - x.max(), 1 - np.abs(np.diff(x)).max()) <= 0: continue
    g = 1 + np.log(2 * E + 1) / np.log(4); u0 = 1 / (160 * g); th = lambda u: 1 / (u * (1 + u**3)); D = np.diff(np.eye(T), axis=0); c = D @ x
    M = (D.T * (th(1 - c) + th(1 + c))) @ D + np.diag(th(x) + th(E - x)); tau = np.linalg.inv(M); C = np.linalg.cholesky(M); near = [(k, i) for k in range(4) for i in range(k // 2, T) if room(k, x, i, E) <= u0]; Z = []
    for k, i in near:
        u = room(k, x, i, E); V = field(k, x, i, E, g); n = np.zeros(T); n[i] = (1, -1, -1, 1)[k]
        if k > 1: n[i - 1] = -n[i]
        t2 = (n @ tau @ n) / u**2; Z.append(np.sqrt(t2) * (C.T @ V)); price = max(price, Z[-1] @ Z[-1]); most = max(most, (V != 0).sum())
    if near: Z = np.array(Z); lam = max(lam, np.linalg.eigvalsh(Z @ Z.T)[-1]); count += len(near)
    for q in rng.permutation(len(near))[:12]:
        k, i = near[q]; u = room(k, x, i, E); V = field(k, x, i, E, g); n = np.zeros(T); n[i] = (1, -1, -1, 1)[k]
        if k > 1: n[i - 1] = -n[i]
        div = 0.
        for t in np.flatnonzero(V):
            h = 1e-3 * min(x[t], E - x[t], *(1 - abs(c[t - 1:t + 1]) if t > 0 else 1 - abs(c[:1]))); y = x.copy(); y[t] += h; z = x.copy(); z[t] -= h; div += (field(k, y, i, E, g)[t] - field(k, z, i, E, g)[t]) / (2 * h)
        low = min(low, -2 * (n @ V) / u + div)
print('%d near limits on %d paths, up to %d levels moved: smallest gain %.3f (>= 0.125), largest price %.3f (<= 3), largest eigenvalue of the sum %.2f (<= 42)' % (count, paths, most, low, price, lam))
