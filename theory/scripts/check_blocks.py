"""Exact spectral gaps of the block exchange walk (theory/02_hard_walls.md, Theorem 2) on small networks.
State: a_i of K_i equal blocks on at slot i, sum a_i = D. Weight prod_i C(K_i,a_i) exp(-beta F(a)), F = least cost of routing (LP).
Walk: switch a random on-block off, then switch one block on by a heat bath over all blocks. Theorem (loss-free transport network): gap >= 1/D.
Cases: tree with line limits; mesh, transport model; grid x time with storage arcs; and outside the theorem: mesh with Kirchhoff's voltage
law, storage with losses. For each also the walk with a uniformly drawn partner (heat bath on the pair), per D steps."""
import numpy as np, itertools, sys
from math import comb, log
from scipy.optimize import linprog
from concurrent.futures import ProcessPoolExecutor

def states(K, D):
    return [a for a in itertools.product(*[range(k + 1) for k in K]) if sum(a) == D]

def value(a, d, arcs, cap, cost, kvl=None, eta=None):
    """least cost: arcs (i,j) carry g+ - g-; the time arcs may lose a share 1 - eta at the head."""
    n, m = len(d), len(arcs); A = np.zeros((n, 2 * m)); eta = np.ones(m) if eta is None else eta
    for e, (i, j) in enumerate(arcs):
        A[i, e] -= 1; A[j, e] += eta[e]; A[i, m + e] += eta[e]; A[j, m + e] -= 1
    b = np.array(d, float) - np.array(a, float); Aeq, beq = A, b
    if kvl is not None: Aeq = np.vstack([A, np.hstack([kvl, -kvl])]); beq = np.append(b, np.zeros(len(kvl)))
    if eta.min() < 1:          # surplus may be spilled at no cost, else losses make the integer balance infeasible
        r = linprog(np.r_[cost, cost], A_ub=-Aeq, b_ub=-beq, bounds=[(0, c) for c in cap] + [(0, c if s else 0) for c, s in zip(cap, eta == 1)], method="highs")
    else:
        r = linprog(np.r_[cost, cost], A_eq=Aeq, b_eq=beq, bounds=[(0, c) for c in cap] * 2, method="highs")
    return r.fun if r.status == 0 else np.inf

def gaps(K, D, F, slotcost, beta):
    S = [a for a in states(K, D) if np.isfinite(F[a])]; ix = {a: i for i, a in enumerate(S)}
    w = np.array([np.prod([comb(k, x) for k, x in zip(K, a)]) * np.exp(-beta * (F[a] + np.dot(slotcost, a))) for a in S]); w /= w.sum()
    n = len(K); P = np.zeros((len(S),) * 2); Q = np.zeros_like(P); tot = sum(K)
    for a, i in ix.items():
        for s in range(n):
            if a[s] == 0: continue
            b = list(a); b[s] -= 1; rate, to = [], []
            for r in range(n):
                if b[r] < K[r]:
                    c = b.copy(); c[r] += 1; c = tuple(c)
                    if c in ix: to.append(ix[c]); rate.append((K[r] - b[r]) * np.exp(-beta * (F[c] + np.dot(slotcost, c))))
            rate = np.array(rate) / sum(rate)
            for j, q in zip(to, rate): P[i, j] += a[s] / D * q
            for r in range(n):               # partner block uniform over the other blocks; heat bath on the two
                nb = K[r] - a[r] if r != s else 0
                if nb <= 0: continue
                c = list(a); c[s] -= 1; c[r] += 1; c = tuple(c); p = a[s] / D * nb / (tot - D)
                if c in ix:
                    x = np.exp(-beta * (F[c] - F[a] + np.dot(slotcost, c) - np.dot(slotcost, a))); Q[i, ix[c]] += p * x / (1 + x)
    np.fill_diagonal(Q, 0); np.fill_diagonal(Q, 1 - Q.sum(1))
    def gap(M):
        s = np.sqrt(w); B = s[:, None] * M / s[None, :]; e = np.linalg.eigvalsh((B + B.T) / 2); return 1 - e[-2] if len(e) > 1 else 1.
    return len(S), D * gap(P), D * gap(Q)

def case(kind, seed):
    rng = np.random.default_rng([seed, sum(map(ord, kind))]); kvl = eta = None
    if kind == "tree":  n = 7; arcs = [(int(rng.integers(0, i)), i) for i in range(1, n)]
    elif kind in ("mesh", "mesh_kvl"): n = 6; arcs = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (1, 4)]
    else:                                    # two nodes, three steps: lines within a step, storage arcs between steps at node 0
        n = 6; arcs = [(0, 1), (2, 3), (4, 5), (0, 2), (2, 4)]
    m = len(arcs); K = rng.integers(1, 4, n); D = max(2, int(round(K.sum() * rng.uniform(.35, .65))))
    d = np.bincount(rng.integers(0, n, D), minlength=n); cap = rng.integers(1, 3, m).astype(float); cost = rng.exponential(1, m) * (rng.random(m) < .5)
    if kind == "mesh_kvl":
        x = rng.uniform(.5, 2, m); kvl = np.array([[x[0], x[1], x[2], 0, 0, 0, 0, 0], [0, 0, 0, 0, x[4], x[5], x[6], 0], [0, x[1], 0, x[3], x[4], 0, 0, -x[7]]])
    if kind == "storage_loss":
        eta = np.ones(m); eta[3:] = rng.uniform(.5, .9, 2); d = np.maximum(d - (rng.random(n) < .3), 0)
    F = {a: value(a, d, arcs, cap, cost, kvl, eta) for a in states(K, D)}
    if sum(np.isfinite(list(F.values()))) < 3: return None
    sc = rng.exponential(1, n)
    return [(kind, D) + gaps(K, D, F, sc, b) for b in (0., 1., 5., 20.)]

if __name__ == "__main__":
    kinds = ["tree", "mesh", "storage", "mesh_kvl", "storage_loss"]; jobs = [(k, s) for k in kinds for s in range(24)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex: out = list(ex.map(case, *zip(*jobs)))
    print("kind          cases  states(max)   D*gap, heat bath over partners: min  median   |  uniform partner: min  median")
    for k in kinds:
        r = [x for o in out if o for x in o if x[0] == k]
        a, b = np.array([x[3] for x in r]), np.array([x[4] for x in r])
        print(f"{k:13s} {len(r):4d}  {max(x[2] for x in r):6d}   {a.min():30.3f}  {np.median(a):.3f}   | {b.min():22.4f}  {np.median(b):.3f}")
