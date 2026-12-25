"""theory/31 par. 31.15, Prop. 51: small random chains on (state x, variables r), everything exact (matrices).
Plain round: r new given x, then x by a proposal from G_r and the test with weight w. Other rounds: a random non-reversible step on (x, r) that keeps the joint law.
Checks (1) the contraction of the standard deviation, 1 - p/2 gamma Z0, and (2) the version with additive errors for bounded functions (gamma and Z only up to rare exceptions).
  python -I theory/scripts/check_plain_rounds.py [cases=300]          (1 s)"""
import sys
import numpy as np

cases = int(dict(a.split("=") for a in sys.argv[1:]).get("cases", 300)); rng = np.random.default_rng(1)


def chain(nx, nr, rare):
    """G[r, x] proposals, w[r, x] weights <= 1; joint law J[r, x] ~ m[r] G w; plain round and a random step that keeps J"""
    G = rng.dirichlet(np.full(nx, 0.7), nr); w = rng.uniform(0.6, 1, (nr, nx)); m = rng.dirichlet(np.full(nr, 1.0))
    if rare: w[0] = rng.uniform(0, 1, nx) ** 6; m[0] = 10 ** rng.uniform(-6, -3); m /= m.sum()
    J = m[:, None] * G * w; J /= J.sum(); pir = J / J.sum(1, keepdims=True); Z = (G * w).sum(1); pix = J.sum(0); cond = J / pix  # cond[r, x] = P(r|x)
    K = np.empty((nr, nx, nx))
    for r in range(nr):
        K[r] = G[r][None, :] * np.minimum(1, w[r][None, :] / np.maximum(w[r][:, None], 1e-300)); K[r][np.diag_indices(nx)] += 1 - K[r].sum(1)
    n = nr * nx; P = np.zeros((n, n))  # index r * nx + x
    for x in range(nx):
        row = (cond[:, x][:, None] * K[:, x, :]).ravel()
        for r in range(nr): P[r * nx + x] = row
    j = J.ravel(); Q = np.zeros((n, n))  # random non-reversible: independence step along random cyclic orders
    for _ in range(3):
        o = rng.permutation(n); c = j[o].min(); q = np.eye(n); q[o, o] -= c / j[o]; q[o, np.roll(o, -1)] += c / j[o]; Q += q / 3
    return P, Q, j, J, pir, Z, pix


def norm(A, j):
    """largest factor for the standard deviation of a function of mean 0"""
    s = np.sqrt(j); B = s[:, None] * A / s[None, :] - np.outer(s, s); return np.linalg.norm(B, 2)


def gam(J, pir, pix, bad=()):
    """least E Var(f|r) / Var f over functions of x"""
    ok = [r for r in range(len(J)) if r not in bad]; s = np.sqrt(pix); C = np.diag(pix) - np.outer(pix, pix)
    D = sum(J[r].sum() * (np.diag(pir[r]) - np.outer(pir[r], pir[r])) for r in ok); e = np.linalg.eigh(C / np.outer(s, s)); U = e[1][:, 1:] / np.sqrt(e[0][1:])
    return np.linalg.eigvalsh(U.T @ (D / np.outer(s, s)) @ U)[0]


worst1 = 0.0; worst2 = 0.0; used = 0
for c in range(cases):
    nx, nr = rng.integers(3, 9), rng.integers(3, 12); p = rng.choice([0.02, 0.1, 0.5, 1.0])
    P, Q, j, J, pir, Z, pix = chain(nx, nr, False); assert np.allclose(j @ P, j) and np.allclose(j @ Q, j)
    g, z0 = gam(J, pir, pix), Z.min(); worst1 = max(worst1, (1 - norm((1 - p) * Q + p * P, j)) and (p / 2 * g * z0) / (1 - norm((1 - p) * Q + p * P, j)))
    # with a rare bad value of the variables: gamma' and Z0 from the others, errors e = 0 (E Var over the good ones alone is a lower bound), pb = P(bad)
    P, Q, j, J, pir, Z, pix = chain(nx, nr, True); g, z0 = gam(J, pir, pix, (0,)), Z[1:].min(); pb = J[0].sum(); floor = 8 * (0.25 + 0.5 / z0) * pb / g
    if floor > 0.05: continue
    used += 1; M = (1 - p) * Q + p * P; f = rng.uniform(-0.5, 0.5, len(j)); f[: len(pix)] = rng.choice([-0.5, 0.5], len(pix)); f -= j @ f; v = j @ f ** 2
    for _ in range(4000):
        if v <= floor: break
        f = M @ f; u = j @ f ** 2; worst2 = max(worst2, np.sqrt(u / v) / (1 - p * g * z0 / 4)); v = u
print(f"(1) {cases} cases: bound / true contraction, largest {worst1:.3f} (must be at most 1)")
print(f"(2) {used} cases with a rare bad value: factor per round / bound above the floor, largest {worst2:.5f} (must be at most 1)")
