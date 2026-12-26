"""31 §31.28: one node with m stores that lose energy: 2^m limits u_S = y + sum_{b in S} v_b, a stiffness K_b on every v_b. How weak can the best multiplier get, over all rooms and stiffnesses?
Strength = gain / sqrt(price) with the factor alpha free: c_a / sigma_a for the simple multiplier, 1 - X_a^N for nearest first (Prop. 73), N by adding the limit changed most, explained share at most 1.5. Needed: 2 sqrt(eta), 0.85 at 1/eta = 5.5, 0.58 at 12.
Usage: check_kink.py M SECONDS      (three searches of that length; a search gives upper bounds of the weakest strength)"""
import numpy as np, itertools, sys, time
def rules(u, n, K, a, path=False):
    th = 1 / u; M = (n.T * th) @ n + np.diag(np.r_[0, K]); tau = np.linalg.inv(M); B = n @ tau @ n.T; N = []; out = []; m = len(u)
    d = np.diag(B); c = 2 * d[a] / u[a] - (B[a] * th * d / u).sum(); out.append((c / (d[a] / u[a]), 'simple', 0.0, 0))     # with alpha free
    BN = B.copy()
    for it in range(5):
        s = BN[a, a]
        if s < 1e-10 * B[a, a]: break
        dn = np.maximum(np.diag(BN), 0); o = [c for c in range(m) if c != a and c not in N]
        C2 = np.array([min(1, BN[a, c]**2 / (s * dn[c])) if dn[c] > 0 else 0 for c in o]); ch = np.array([BN[a, c] * u[a] / (s * u[c]) for c in o]); X = (th[o] * dn[o] * (1 - C2) * ch).sum()
        g = np.linalg.solve(B[np.ix_(N, N)], B[N, a]) if N else np.zeros(0); e = (abs(g) * u[N]).sum() / u[a] if N else 0.0; out.append((1 - X, 'own', e, len(N)))
        if len(o) == 0: break
        b = o[int(np.argmax(abs(ch)))]; N = N + [b]; BN = B - B[:, N] @ np.linalg.solve(B[np.ix_(N, N)], B[N])
    return out
def score(r, sets):                      # best strength among allowed rules, explained share at most 1.5
    return max(x[0] for x in r if (x[1] in sets) and x[2] <= 1.5)
def search(m, sets, T, rng):
    n = np.array([(1,) + s for s in itertools.product((0, 1), repeat=m)], float); best = (9,)
    def ev(z):
        if abs(z[m:]).max() > 9 or abs(z[:m]).max() > 9: return (9.,)
        try: return ev_(z)
        except np.linalg.LinAlgError: return (9.,)
    def ev_(z):
        v = np.sign(z[:m]) * np.exp(z[m:2 * m]); base = n[:, 1:] @ v; y = np.exp(z[2 * m]) - base.min(); u = y + base; K = np.exp(z[2 * m + 1:]); r = [score(rules(u, n, K, a), sets) for a in range(len(u))]; a = int(np.argmin(r)); return r[a], a, u, K
    t0 = time.time()
    while time.time() - t0 < T:
        z = np.r_[rng.normal(size=m), rng.uniform(-3, 3, m), rng.uniform(-3, 1), rng.uniform(-5, 6, m)]; f = ev(z); q = .7
        for _ in range(250):
            w = z + q * rng.normal(size=len(z)) * (rng.random(len(z)) < .4); g = ev(w)
            if g[0] < f[0]: z, f = w, g; q = min(1, 1.4 * q)
            else: q = max(.01, .97 * q)
        if f[0] < best[0]: best = f
    return best
if __name__ == '__main__':
    m = int(sys.argv[1]); T = float(sys.argv[2]); rng = np.random.default_rng(m)
    for sets in (('simple',), ('own',), ('simple', 'own')):
        b = search(m, sets, T, rng); print('m %d rules %-16s weakest strength %.3f, limit with room %.3g, rooms %s, K %s' % (m, '+'.join(sets), b[0], b[2][b[1]], np.sort(b[2]).round(3)[:8], b[3].round(3)), flush=True)
