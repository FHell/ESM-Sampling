#!/usr/bin/env python3
"""Checks of theory/10_beyond_lines.md. Deterministic up to seeded inputs, about 15 s.

1. The body of 08, Theorem 9, written with three variables per equation (fast Walsh-Hadamard transform): the same body.
2. The rank a cut of the marked variables has to carry (Prop. 7), on random and on structured splits.
3. Theorem 11 on a synthetic dispatch (grid with voltage law, stores, T steps): W'MW = 1, supports, no limit shared by two
   directions of a level, height of the elimination tree.
4. The round with a Gaussian in place of the inner law, one limit: which exponent it really samples.

  OPENBLAS_NUM_THREADS=1 nice -n 19 python -I theory/scripts/check_beyond.py
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import gammaln

rng = np.random.default_rng(1)


def hadamard(q):
    H = np.ones((1, 1))
    for _ in range(q):
        H = np.block([[H, H], [H, -H]])
    return H


def check_sparse(q=5):
    n = 2**q; E = []                                              # variables: layers 0..q of n each; equations of a butterfly
    for l in range(q):
        for i in range(n):
            j = i ^ (1 << l); row = np.zeros((q + 1) * n)
            row[(l + 1) * n + i] = -np.sqrt(2); row[l * n + min(i, j)] = 1; row[l * n + max(i, j)] = -1 if i > j else 1
            E.append(row)
    E = np.array(E); out = -np.linalg.solve(E[:, n:], E[:, :n])[-n:]
    print(f"1. n = {n}: {E.shape[0]} equations with {int((E != 0).sum(1).max())} variables each, {E.shape[1]} variables; last layer = H s / sqrt n up to",
          f"{np.abs(out - hadamard(q) / np.sqrt(n)).max():.1e}")


def check_cut(q=7):
    n = 2**q; H = hadamard(q); worst = 9.0
    for trial in range(200):
        frac = rng.uniform(1 / 3, 2 / 3); s = int(2 * n * frac)
        side = np.zeros(2 * n, bool)
        if trial % 2:
            side[rng.permutation(2 * n)[:s]] = True
        else:                                                     # intervals of the index, the low-rank blocks of H
            i = rng.integers(max(0, s - n), min(n, s) + 1); side[:i] = True; side[n:n + s - i] = True
        I, J = side[:n], side[n:]
        r1 = np.linalg.matrix_rank(H[np.ix_(J, ~I)]) if J.any() and (~I).any() else 0
        r2 = np.linalg.matrix_rank(H[np.ix_(~J, I)]) if (~J).any() and I.any() else 0
        worst = min(worst, max(r1, r2) / n)
    print(f"2. n = {n}, 200 cuts with a third to two thirds on a side: smallest needed cut {worst:.3f} n, Prop. 7 says at least {2 / 9:.3f} n")


def dissect(nx, ny, x0=0, y0=0):
    """Nested dissection order of a grid, separators last."""
    if nx * ny <= 2:
        return [(x0 + i, y0 + j) for i in range(nx) for j in range(ny)]
    if nx >= ny:
        m = nx // 2
        return dissect(m, ny, x0, y0) + (dissect(nx - m - 1, ny, x0 + m + 1, y0) if nx - m - 1 else []) + [(x0 + m, y0 + j) for j in range(ny)]
    m = ny // 2
    return dissect(nx, m, x0, y0) + (dissect(nx, ny - m - 1, x0, y0 + m + 1) if ny - m - 1 else []) + [(x0 + i, y0 + m) for i in range(nx)]


def bisect(a, b):
    if a > b:
        return []
    m = (a + b) // 2
    return bisect(a, m - 1) + bisect(m + 1, b) + [m]


def dispatch(g, T, Ns):
    """Limits (rows) in free coordinates: angles, gas, shed per node; charge per store and step; levels. Dump = the balance."""
    N = g * g; node = lambda x, y: x * g + y; stores = rng.permutation(N)[:Ns]
    col, rows = {}, []
    add = lambda k: col.setdefault(k, len(col))
    order = [node(*p) for p in dissect(g, g)]
    for t in range(T):
        for v in order:                                           # gas and shed are leaves at their node, then the angle
            add(("y", t, v)); add(("s", t, v)); add(("th", t, v))
        for s in range(Ns):
            add(("p", t, s))
    for t in bisect(1, T - 1) + [0]:
        for s in range(Ns):
            add(("e", t, s))
    lines = [(node(x, y), node(x + dx, y + dy)) for x in range(g) for y in range(g) for dx, dy in ((1, 0), (0, 1)) if x + dx < g and y + dy < g]
    for t in range(T):
        for v in range(N):
            rows += [{("y", t, v): 1.}, {("y", t, v): -1.}, {("s", t, v): 1.}, {("th", t, v): 1e-3}]     # last: the reference of the angles
        for a, b in lines:
            rows += [{("th", t, a): 1., ("th", t, b): -1.}] * 2
        for v in range(N):                                        # dump: gas + shed - net export - charge + release >= 0
            r = {("y", t, v): 1., ("s", t, v): 1.}
            for a, b in lines:
                if v in (a, b):
                    o = b if v == a else a
                    r[("th", t, v)] = r.get(("th", t, v), 0) - 1.; r[("th", t, o)] = r.get(("th", t, o), 0) + 1.
            for s in np.where(stores == v)[0]:                    # release = charge * eta - change of the level
                r[("p", t, s)] = -0.2; r[("e", (t + 1) % T, s)] = -1.; r[("e", t, s)] = r.get(("e", t, s), 0) + 1.
            rows.append(r)
        for s in range(Ns):
            rows += [{("p", t, s): 1.}, {("p", t, s): -1.}, {("e", t, s): 1.}, {("e", t, s): -1.}]
            rows += [{("p", t, s): .9, ("e", (t + 1) % T, s): -1., ("e", t, s): 1.}] * 2
    A = np.zeros((len(rows), len(col)))
    for i, r in enumerate(rows):
        for k, v in r.items():
            A[i, col[k]] += v
    return A, col


def check_tree(g, T, Ns):
    A, col = dispatch(g, T, Ns); n = A.shape[1]
    u = 10.0**rng.uniform(0, 4, A.shape[0]); M = (A / u[:, None]).T @ (A / u[:, None])       # distances between 1 and 10^4
    # symbolic elimination tree
    B = np.abs(A) > 0; P = (B.T.astype(float) @ B) > 0; parent = np.full(n, -1); st = [set(np.where(P[j + 1:, j])[0] + j + 1) for j in range(n)]
    for j in range(n):
        if st[j]:
            p = min(st[j]); parent[j] = p; st[p] |= st[j] - {p}
    depth = np.zeros(n, int); desc = np.eye(n, dtype=bool)
    for j in range(n - 1, -1, -1):
        depth[j] = 1 + (depth[parent[j]] if parent[j] >= 0 else 0)
    for j in range(n):
        if parent[j] >= 0:
            desc[:, parent[j]] |= desc[:, j]
    s = 1 / np.sqrt(np.diag(M)); L = cholesky((M * s).T * s, lower=True); W = s[:, None] * solve_triangular(L.T, np.eye(n))
    orth = np.abs((A @ W / u[:, None]).T @ (A @ W / u[:, None]) - np.eye(n)).max()
    out = np.abs(W[~desc]).max()
    touch = (B.astype(float) @ desc) > 0; h = depth.max()
    shared = max((touch[:, depth == l].sum(1)).max() for l in range(1, h + 1))
    print(f"3. grid {g} x {g}, {Ns} stores, T = {T}: n = {n}, limits {A.shape[0]}; |W'MW - 1| <= {orth:.0e}, entries outside the subtrees {out:.0e}, "
          f"directions of one level at one limit: at most {shared}; height {h} ({(h / n):.3f} n), entries of W {desc.sum() / n:.0f} per coordinate")
    return h


def check_shortcut():
    print("4. one limit, cost 1: mean distance, exact (b + 1), and with a Gaussian for the inner law, plain and with exponent + leverage")
    z = np.linspace(-9, 5, 1401); u = np.exp(z); dz = z[1] - z[0]
    for b in (1., 2., 4.):
        for k in (16, 64, 256):
            K = b + k; lr = z[:, None] * 0 + z[None, :]; r = np.exp(-lr[0] + np.log(k))           # r on the grid of k/u
            up = k * np.log(u)[:, None] + k * np.log(r)[None] - r[None] * u[:, None] - gammaln(k)
            P1 = np.exp(up) * dz; P1 /= P1.sum(1, keepdims=True); m = []
            for add in (None, 0., 1.):
                if add is None:
                    lq = (K + 1) * np.log(1 + r)[:, None] + (K + 1) * z[None] - (1 + r)[:, None] * u[None] - gammaln(K + 1)
                else:
                    mu, sd = (K + add) / (1 + r), np.sqrt(K + add) / (1 + r)
                    lq = -0.5 * ((u[None] - mu[:, None]) / sd[:, None])**2 + z[None] - np.log(sd)[:, None]
                P2 = np.exp(lq); P2 /= np.maximum(P2.sum(1, keepdims=True), 1e-300)
                Q = P1 @ P2; Q = np.linalg.matrix_power(Q, 1 << 14); p = Q[len(z) // 2]; p = p / p.sum(); m.append(p @ u)
            print(f"   b = {b:.0f}, k = {k:3d}: exact round {m[0]:.3f} (b + 1 = {b + 1:.0f}), plain Gaussian {m[1]:.3f}, corrected {m[2]:.3f}")


check_sparse(); check_cut()
h = [check_tree(4, T, 4) for T in (4, 8, 16)]
print("   height grows per doubling of T by", np.diff(h).tolist(), "(at most twice the number of stores: the year is a cycle)")
check_tree(4, 8, 8); check_tree(6, 4, 4)
check_shortcut()
