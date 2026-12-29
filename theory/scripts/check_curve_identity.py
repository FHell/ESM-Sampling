"""27 par. 27.14: the error identity of `curve` (Theorem 123) on small dispatch problems, and what a shortened step does from a cold start, and Corollary 124 with inexact solves.
Problem: N nodes in a ring, T hours; gas, wind, shedding, dump, one store per node, lines; min c.x - sum log u(x). One solve per step.
  python -I theory/scripts/check_curve_identity.py [N] [T] [COLD]        seconds
"""
import sys
import warnings
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
warnings.filterwarnings('ignore')      # runs that end in overflow are part of the test
N, T, cold = (int(a) for a in (sys.argv[1:] + ["6", "48", "30"][len(sys.argv) - 1:])); rng = np.random.default_rng(1)
# coordinates per node and hour: gas, wind, shed, line flow to the next node, level (cyclic); the dump is what is left at the node
K = 5; n = N * T * K; I = lambda i, t, k: ((t % T) * N + i % N) * K + k; rows, off = [], []
load = 1 + .4 * np.sin(2 * np.pi * np.arange(T) / 24 + rng.random((N, 1))) + .1 * rng.random((N, T)); wind = np.clip(.5 + .5 * np.sin(2 * np.pi * np.arange(T) / 60 + rng.random((N, 1))) + .3 * rng.standard_normal((N, T)), 0, 1); cost = np.zeros(n)
def lim(a, b): rows.append(a); off.append(b)
for t in range(T):
    for i in range(N):
        g, w, s, f, l = (I(i, t, k) for k in range(5)); l0 = I(i, t - 1, 4); f0 = I(i - 1, t, 3); cost[g] = 50 + i; cost[w] = .1; cost[s] = 3000
        lim({g: 1}, 0); lim({g: -1}, 1.1); lim({w: 1}, 0); lim({w: -1}, 1.5 * wind[i, t] + 1e-3); lim({s: 1}, 0); lim({s: -1}, load[i, t]); lim({f: 1}, .5); lim({f: -1}, .5); lim({l: 1}, 0); lim({l: -1}, 3.); lim({l: 1, l0: -1}, .5); lim({l: -1, l0: 1}, .5)
        lim({g: 1, w: 1, s: 1, f0: 1, f: -1, l: -1, l0: 1}, -load[i, t])      # dump >= 0
m = len(rows); A = sp.csr_matrix((np.concatenate([list(r.values()) for r in rows]).astype(float), (np.repeat(np.arange(m), [len(r) for r in rows]), np.concatenate([list(r.keys()) for r in rows]))), (m, n)); a0 = np.array(off, float)
def step(s, c):                      # the new x depends on s only: minimum of c.x + the quadratic of -log at s
    M = (A.T @ sp.diags(1 / s**2) @ A).tocsc(); return sl.spsolve(M, A.T @ (2 / s - a0 / s**2) - c)
def move(s, x, al=1.):
    d = al * ((A @ x + a0) / s - 1); return d, np.where(d >= 0, s * (1 + np.maximum(d, 0)), s / (1 - np.minimum(d, 0)))
def centre(c, s, al=lambda k: 1., most=400):
    for k in range(most):
        x = step(s, c); u = A @ x + a0; d, s2 = move(s, x, al(k))
        if np.abs(u / s - 1).max() < 1e-9: return s2, x, k + 1
        s = s2
        if not np.isfinite(s).all() or s.max() > 1e30: return s, x, -k - 1
    return s, x, -most
s = np.full(m, 1.); c = cost * 0
for q in np.geomspace(1e-3, 1, 13): s, x, k = centre(cost * q, s); assert k > 0, (q, k)      # warm to cold
c = cost; star, _, _ = centre(c, s); V = lambda s: (s / star + star / s - 2).sum()
print(f"{m} limits. Identity and bound, from distances off by random factors:")
for spread in (.05, .3, 1., 2.):
    s = star * np.exp(spread * rng.standard_normal(m)); x = step(s, c); z = s / star; q = np.minimum(z, 1 / z)
    for al in (1., .5):
        d, s2 = move(s, x, al); d = d / al; right = (1 - al) * V(s) + al * (d**2 * (al * np.where(d >= 0, star / s2, s2 / star) - 1)).sum(); print(f"  spread {spread:4.2f}, length {al}: V {V(s):.4e} -> {V(s2):.6e}, identity {right:.6e}" + (f", bound 4/27 sum((1-q)/q)^3 = {4 / 27 * (((1 - q) / q)**3).sum():.3e}" if al == 1 else ""))
print("Steps (negative: not arrived) from a cold start, all distances at", cold / 100, "; and from the centre with costs a tenth:")
warm = centre(cost * .1, np.full(m, 1.))[0]
for name, al in [("full", lambda k: 1.), ("0.7", lambda k: .7), ("0.5", lambda k: .5), ("0.5 for 10 steps", lambda k: .5 if k < 10 else 1.), ("0.5 for 20 steps", lambda k: .5 if k < 20 else 1.), ("0.3 for 20 steps", lambda k: .3 if k < 20 else 1.)]:
    print(f"  length {name:18s}", *(centre(c, s0, al)[2] for s0 in (np.full(m, cold / 100), warm)))
# Corollary 124: one unpreconditioned-in-space CG (diagonal of M) per step, ended at an error of eta |d| (share of the step) or eta W / |d| in the norm of M; the true error is known here
def near(M, b, exact, end):
    y, r, D = np.zeros(n), b.copy(), 1 / M.diagonal(); z = D * r; q = z.copy(); k = 0
    while True:
        e = exact - y
        if np.sqrt(e @ (M @ e)) <= end(y) or k > 20 * n: return y, k
        Mq = M @ q; a = (r @ z) / (q @ Mq); y = y + a * q; r2 = r - a * Mq; z2 = D * r2; q = z2 + (r2 @ z2) / (r @ z) * q; r, z, k = r2, z2, k + 1
def inexact(c, s, x, eta, rule, most=60):
    its, worst = 0, 0.
    for k in range(most):
        M = (A.T @ sp.diags(1 / s**2) @ A).tocsc(); b = A.T @ (2 / s - a0 / s**2) - c - M @ x; exact = sl.spsolve(M, b); u0 = A @ x + a0
        def end(y): d = np.abs((u0 + A @ y) / s - 1); g = np.sqrt((d**2).sum()); return eta * (g if rule == "step" else (d**2 / (1 + d)).sum() / g)
        y, i = near(M, b, exact, end); its += i; x = x + y; z = s / star; d, s2 = move(s, x); u = A @ x + a0; up = np.where(d >= 0, star / s2, s2 / star); W = (d**2 / (1 + np.abs(d))).sum(); g = np.sqrt((d**2).sum()); right = d * (z - 1 / z) < 0
        S = np.sqrt(((1 - 1 / z)**2)[~right | (up > 1)].sum()); added = V(s2) - (d**2 * (up - 1)).sum(); worst = max(worst, added / (eta * W * (1 + S / g))) if rule == "V" else worst; s = s2
        if np.abs(u / s - 1).max() < 1e-2 and V(s) < 1e-2 * m: return k + 1, its, worst
        if not np.isfinite(s).all() or s.max() > 1e30: return -k - 1, its, worst
    return -most, its, worst
print("Steps, iterations with inexact solves, added over its bound (Corollary 124) at most:")
for q in (.1, .01, .001):
    s0, x0, _ = centre(cost * q, np.full(m, 1.)); j = np.abs(star / s0 - 1); print(f"  from the centre with costs times {q}: limits that go over 10, 100 distances {(j > 10).sum()}, {(j > 100).sum()}")
    for rule in ("step", "V"): print(f"    end at a share of the {'step' if rule == 'step' else 'gain'}:", "; ".join("{}: {} steps, {} it, {:.2f}".format(eta, *inexact(c, s0, x0, eta, rule)) for eta in (.05, .1, .3, 1.)))
