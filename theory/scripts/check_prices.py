"""theory/31 par. 31.28, Lemma 76: law exp(-c x) on a polytope {u_b >= 0}. The prices lambda_b = density of the room u_b at 0 give c = sum_b lambda_b grad u_b exactly,
and lambda_b u_b is stochastically at most Exp(1): P(lambda_b u_b > t) <= exp(-t), hence lambda_b mean(u_b) <= 1. Quadrature on random polygons.
python -I theory/scripts/check_prices.py        a few seconds"""
import numpy as np
rng = np.random.default_rng(1); gx, gw = np.polynomial.legendre.leggauss(60); gx = (gx + 1) / 2; gw = gw / 2
S, R = np.meshgrid(gx, gx); W = np.outer(gw, gw)
def polygon(n, g):                       # vertices of {n_b x + g_b >= 0}, in order, and for each edge its limit
    V, m = [], len(g)
    for a in range(m):
        for b in range(a):
            A = n[[a, b]]
            if abs(np.linalg.det(A)) < 1e-9: continue
            x = np.linalg.solve(A, -g[[a, b]])
            if (n @ x + g > -1e-9).all(): V.append((x, a, b))
    o = np.mean([v[0] for v in V], axis=0); V.sort(key=lambda v: np.arctan2(*(v[0] - o)[::-1])); return V, o
def integral(V, o, f):                   # triangles from the centre, Gauss points with the Duffy map
    s = 0.0
    for i in range(len(V)):
        p, q = V[i][0] - o, V[(i + 1) % len(V)][0] - o
        x = o + S[..., None] * ((1 - R)[..., None] * p + R[..., None] * q); s += (W * S * f(x)).sum() * abs(p[0] * q[1] - p[1] * q[0])
    return s
worst = dict(c=0.0, mean=-9.0, tail=-9.0); top = 0.0
for trial in range(300):
    m = rng.integers(3, 9); ang = np.sort(rng.uniform(0, 2 * np.pi, m)); n = np.c_[np.cos(ang), np.sin(ang)] * rng.lognormal(0, 1, m)[:, None]; g = rng.lognormal(0, 1, m)
    if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() > 0.95 * np.pi: continue
    c = rng.normal(size=2) * rng.choice([0.3, 1, 3]); V, o = polygon(n, g); x0 = min((v[0] for v in V), key=lambda x: c @ x)
    w = lambda x: np.exp(-(x - x0) @ c); Z = integral(V, o, w); lam = np.zeros(m)
    for i in range(len(V)):              # edge i: the limit its two ends share
        (p, *a), (q, *b) = V[i], V[(i + 1) % len(V)]; e = set(a) & set(b)
        if len(e) != 1: continue
        e = e.pop(); lam[e] += (gw * w(p + gx[:, None] * (q - p))).sum() * np.linalg.norm(q - p) / np.linalg.norm(n[e]) / Z
    worst["c"] = max(worst["c"], np.abs(lam @ n - c).max() / np.abs(c).max())
    for b in range(m):
        mean = integral(V, o, lambda x: w(x) * (x @ n[b] + g[b])) / Z; top = max(top, lam[b] * mean); worst["mean"] = max(worst["mean"], lam[b] * mean - 1)
        if lam[b] > 0:                   # tail: P(u_b > t / lam) is the integral over the polygon with the limit moved
            for t in (0.5, 1.0, 2.0, 4.0):
                g2 = g.copy(); g2[b] -= t / lam[b]; v2, o2 = polygon(n, g2)
                if len(v2) >= 3: worst["tail"] = max(worst["tail"], integral(v2, o2, w) / Z - np.exp(-t))
print("cost minus sum of price x gradient, relative: %.1e | largest price x mean room %.6f (at most 1) | largest P(price x room > t) - exp(-t): %.1e (at most 0)" % (worst["c"], top, worst["tail"]))
