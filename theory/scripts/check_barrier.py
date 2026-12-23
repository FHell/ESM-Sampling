"""Checks for theory/08_full_model.md (deterministic, small).

1. Theorem 7: the second eigenvalue of a round (r_a ~ Gamma(k, rate u_a), then x given r) is at most k/(k+b): half line,
   intervals, triangles, quadrilaterals with random costs; quadrature that crowds towards the edges (a uniform mesh is wrong there).
2. Prop. 5: volume-sampled exchanges give exactly 1/n, by enumeration.
3. Theorem 9: wall density 1/4 and variance >= 1/6 of the Hadamard section, by facets and volume (n = 2, 4).
   1b. The same with one weight b_a per limit and k_a = kappa b_a (11 §11.3): at most kappa/(1+kappa).
4. The spread inequality of Theorem 9 for random directions (n up to 64).
"""
import itertools
import sys
from multiprocessing import Pool
import numpy as np
from math import gamma as Gam
from scipy.spatial import ConvexHull, HalfspaceIntersection

rng = np.random.default_rng(1)


def round_eigs(U, w, b, c, k, step):
    """two largest eigenvalues of a round; U: (points, limits) distances, w: quadrature weights.
    r_a on a trapezoidal grid in log r (spacing `step`), which is spectrally accurate for the Gamma law"""
    pi = w * np.exp(-c) * np.prod(U**b, axis=1); pi /= pi.sum()   # b, k: numbers, or one value per limit
    ks = np.broadcast_to(k, U.shape[1])
    dens, err = [], 0
    for a, k in enumerate(ks):
        z = np.arange(np.log(1e-9**(1 / k) / U[:, a].max()), np.log((25 + 3 * k) / U[:, a].min()), step)
        y = np.log(U[:, a:a + 1]) + z
        p = np.exp(k * y - np.exp(y)) * step / Gam(k)
        err = max(err, abs(p.sum(1) - 1).max())
        dens.append(p)
    P = dens[0]                                           # p(r | x), all limits but the last two; then in slices
    S = np.zeros((len(pi), len(pi)))
    def add(P):
        pr = pi @ P; ok = pr > 1e-15
        B = np.sqrt(pi)[:, None] * P[:, ok] / np.sqrt(pr[ok]); return B @ B.T
    if len(dens) == 1: S = add(P)
    else:
        for idx in itertools.product(*[range(d.shape[1]) for d in dens[:-1]]):
            q = np.ones(len(pi))
            for a, i in enumerate(idx): q = q * dens[a][:, i]
            if pi @ q > 1e-13: S += add(q[:, None] * dens[-1])
    ev = np.linalg.eigvalsh(S)
    return ev[-2], max(err, abs(ev[-1] - 1))


def domain(m, h, seed):
    """half line, interval, triangle, quadrilateral, with points that crowd towards the edges (logistic map, spacing h)"""
    g = np.random.default_rng(seed)
    if m == 1:
        z = np.arange(-9, 3.7, h); x = np.exp(z); return x[:, None], x, x
    z = np.arange(-7, 7 + h / 2, h); s = 1 / (1 + np.exp(-z)); ws = s * (1 - s)
    if m == 2: return np.stack([s, 1 - s], 1), ws, g.uniform(-3, 3) * s
    s1, s2 = [q.ravel() for q in np.meshgrid(s, s, indexing="ij")]; w = np.outer(ws, ws).ravel()
    if m == 3:                                            # triangle: collapsed square
        V = g.normal(size=(3, 2)); lam = np.stack([1 - s1, s1 * (1 - s2), s1 * s2], 1)
        X = lam @ V; w = w * s1; U = lam * g.uniform(.3, 3, 3)
    else:                                                 # convex quadrilateral, bilinear map
        V = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) + g.uniform(-.28, .28, (4, 2))
        N = np.stack([(1 - s1) * (1 - s2), s1 * (1 - s2), s1 * s2, (1 - s1) * s2], 1); X = N @ V
        d1 = np.outer(1 - s2, V[1] - V[0]) + np.outer(s2, V[2] - V[3]); d2 = np.outer(1 - s1, V[3] - V[0]) + np.outer(s1, V[2] - V[1])
        w = w * abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        E = np.roll(V, -1, 0) - V; nor = np.stack([-E[:, 1], E[:, 0]], 1)
        U = np.stack([(X - V[a]) @ nor[a] for a in range(4)], 1); assert U.min() > 0
    return U, w, X @ g.normal(size=2) * 2


def case(t):
    m, hs, steps, b, k, seed = t
    r = []
    for h, st in zip(hs, steps):
        U, w, c = domain(m, h, seed)
        r.append(round_eigs(U, w, b, c, k, st * (1 if k == 1 else .6)))
    ok = r[1][0] <= k / (k + b) + max(1e-3, 3 * r[1][1])
    return ok, f"   limits {m}  b {b:3}  k {k}   {r[0][0]:.4f} -> {r[1][0]:.4f}  ({r[1][1]:.0e})  <=  {k / (k + b):.4f}   {'ok' if ok else 'VIOLATED'}"


cases = [(m, hs, st, b, k, seed)
         for m, hs, st, reps in ((1, (.1, .05), (.4, .3), 1), (2, (.2, .1), (.5, .4), 2), (3, (.8, .6), (.8, .6), 3), (4, (1.0, .8), (1.1, .9), 2))
         for b, k in ((0.5, 1), (1, 1), (2, 1)) + (((2, 4),) if m < 4 else ()) for seed in range(reps)]
print("1. largest eigenvalue of a round against k/(k+b): must not exceed it. coarse grid -> fine grid (quadrature error)")
order = sorted(range(len(cases)), key=lambda i: -cases[i][0])     # the expensive ones first
with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
    res = dict(zip(order, pool.map(case, [cases[i] for i in order], chunksize=1)))
for i in range(len(cases)): print(res[i][1])
print("   violations:", sum(not r[0] for r in res.values()), "of", len(cases))



def case_w(t):
    b, kap, seed, hs, steps = t
    b = np.array(b); m, r = len(b), []
    for h, st in zip(hs, steps):
        U, w, c = domain(m, h, seed)
        r.append(round_eigs(U, w, b, c, kap * b, st))
    lim = kap / (1 + kap)
    ok = r[1][0] <= lim + max(1e-3, 3 * r[1][1])
    return ok, f"   b_a {str(tuple(b.tolist())):22} kappa {kap}   {r[0][0]:.4f} -> {r[1][0]:.4f}  ({r[1][1]:.0e})  <=  {lim:.4f}   {'ok' if ok else 'VIOLATED'}"


cw = [(b, kap, seed) + (((.2, .1), (.5, .35)) if len(b) == 2 else ((.8, .6), (.8, .6)))
      for b in ((.5, 2.), (3., .5), (.5, 1., 3.), (2., .5, 2.)) for kap in (1, 2) for seed in range(2)]
print("1b. one weight per limit, k_a = kappa b_a, against kappa/(1+kappa)")
with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
    res = pool.map(case_w, cw, chunksize=1)
for q in res: print(q[1])
print("   violations:", sum(not q[0] for q in res), "of", len(cw))

print("2. volume-sampled exchanges: largest deviation of n * sum p d d'/(d'Hd) from H^-1")
worst = 0
for _ in range(40):
    n = rng.integers(2, 5); m = n + rng.integers(1, 5)
    A = rng.normal(size=(m, n)); h = np.exp(rng.normal(size=m) * 2); H = A.T @ (h[:, None] * A)
    S = np.zeros((n, n)); tot = 0
    for J in itertools.combinations(range(m), n):
        pJ = np.linalg.det(A[list(J)])**2 * np.prod(h[list(J)]) / np.linalg.det(H)
        D = np.linalg.inv(A[list(J)])                     # columns: release one coordinate of J, hold the others
        tot += pJ
        for d in D.T: S += pJ / n * np.outer(d, d) / (d @ H @ d)
    Hh = np.linalg.cholesky(H)
    worst = max(worst, abs(n * Hh.T @ S @ Hh - np.eye(n)).max(), abs(tot - 1))
print(f"   {worst:.1e}")

print("3. Hadamard section: density at a wall (1/4), variance of a coordinate (>= 1/6)")
from scipy.linalg import hadamard
for n in (2, 4):
    A = np.r_[np.eye(n), hadamard(n) / np.sqrt(n)]; A = np.r_[A, -A]
    P = HalfspaceIntersection(np.c_[A, -np.ones(len(A))], np.zeros(n)).intersections
    P = np.unique(np.round(P, 9), axis=0)
    hull = ConvexHull(P)
    cen = P.mean(0); vol = 0; second = 0; wall = 0
    for s, eq in zip(hull.simplices, hull.equations):     # simplices from the centre; exact second moments
        T = np.r_[[cen], P[s]]; v = abs(np.linalg.det(T[1:] - T[0])) / np.prod(range(1, n + 1))
        z = T[:, 0]; vol += v; second += v * (z.sum()**2 + (z**2).sum()) / ((n + 1) * (n + 2))
        if abs(eq[0] - 1) < 1e-6: wall += v * n           # distance of the facet from the centre is 1
    print(f"   n {n}:  {wall / vol:.4f}   {second / vol:.4f}")

print("4. smallest (|d|_1^2 / |d|_2^2) / (2 sqrt n) over directions of the section (>= 1; subgroup indicator: 1)")
for n in (4, 16, 64):
    H = hadamard(n) / np.sqrt(n); q = int(np.sqrt(n))
    sub = np.zeros(n); sub[:q] = 1
    cand = [sub] + [rng.normal(size=n) * (rng.random(n) < p) for p in (.05, .2, 1) for _ in range(300)]
    r = [np.abs(np.r_[s, H @ s]).sum()**2 / (2 * (s @ s)) / (2 * np.sqrt(n)) for s in cand if s @ s > 0]
    print(f"   n {n}:  subgroup {r[0]:.4f}   smallest random {min(r[1:]):.3f}")
