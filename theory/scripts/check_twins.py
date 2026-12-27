"""31 §31.35, Prop. 91: one store, a run at full power that touches its lower limit n times (up m_i steps, down m_i steps), metric of §31.24. For a change a with k - 1 companions of the same direction between the same two touches:
V lowers its room and raises the companions in proportion. Checked: no other change and no touch moves; 2 (1 - s) + div V = 1 + (k - 2) s, s the share (difference quotients in the levels); price against 2; sum over all such a of (n_a' H v_a)^2 / price against Theta ||H||^2, Theta <= 13 (Lemma 71).
Usage: check_twins.py [seed]   (seeds side by side)"""
import sys, numpy as np
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); w = np.full(5, -np.inf); th = lambda u: 1 / (u * (1 + u**3)); done = 0
for it in range(400):
    n = int(rng.integers(2, 8)); E = rng.uniform(8, 30); eps = np.exp(rng.uniform(-9, -3)); x = [eps * rng.exponential()]; groups = []; t = 0
    for i in range(n - 1):                                                        # up and down between two touches; the last step down is chosen so that the touch is near again
        m = int(rng.integers(2, int(E / 2))); a = eps * np.exp(rng.uniform(-6, 1, m)); e1 = eps * rng.exponential(); b = rng.exponential(size=m); need = e1 + a.sum() - x[-1]
        if need <= 0: e1 += -need + eps * .1; need = e1 + a.sum() - x[-1]
        b *= need / b.sum(); groups += [(1, np.arange(t + 1, t + m + 1)), (-1, np.arange(t + m + 1, t + 2 * m + 1))]
        for r in a: x.append(x[-1] + 1 - r)
        for r in b: x.append(x[-1] - 1 + r)
        t += 2 * m
    x = np.array(x); T = len(x); D = np.diff(np.eye(T), axis=0)
    if x.min() <= 0 or x.max() >= E or abs(D @ x).max() >= 1: continue
    c = D @ x; M = (D.T * (1 / (1 - c) + 1 / (1 + c))) @ D + np.diag(th(x) + th(E - x)); L = np.linalg.cholesky(M); tau = np.linalg.inv(M); done += 1; H = rng.normal(size=(T, T)); H += H.T; tot = 0.; big = 0.
    for sg, G in groups:
        k = len(G)
        def V(x, i): c = np.diff(x)[G - 1]; r = 1 - sg * c; s = r[i] / r.sum(); d = np.zeros(T - 1); v = s * r; v[i] = -(1 - s) * r[i]; d[G - 1] = -sg * v; return np.r_[0, np.cumsum(d)], s, r
        for i in range(k):
            v, s, r = V(x, i); nu = D[G[i] - 1]; ta = nu @ tau @ nu; price = ta * (v @ M @ v) / r[i]**2; off = np.ones(T, bool); off[G[:-1]] = False
            if i < 2: h = 1e-4 * r.min(); div = sum((V(x + h * e, i)[0][j] - V(x - h * e, i)[0][j]) / (2 * h) for j, e in enumerate(np.eye(T)) if not off[j]); w[0] = max(w[0], abs(2 * (1 - s) + div - 1 - (k - 2) * s))
            z = L.T @ v; q = np.linalg.solve(L, nu); tot += (q @ H @ z)**2 / (ta * (z @ z)) if z @ z > 0 else 0; w[1:3] = np.maximum(w[1:3], [np.abs(v[off]).max() / r[i], price])
    w[3] = max(w[3], tot / np.linalg.norm(H)**2)
print('%d paths: |2(1-s) + div V - 1 - (k-2)s| %.1e, others move by %.1e of the room, price %.3f (<= 2), sum of the parts of H / ||H||^2 %.3f (<= 13)' % (done, *w[:4]))
