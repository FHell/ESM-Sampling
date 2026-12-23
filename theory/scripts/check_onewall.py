"""Check of theory/06_one_critical_wall.md, Theorem 5: one draw of the coupled Gibbs chains contracts E(sum D_k^2 + D_0^2 / 2) by 1 - 1/(2n).
Units y_k in [0, K_k] with density exp(-phi_k), one partner y_0 = S - sum y_k. (i) y_0 >= 0 only, phi_k convex and nondecreasing (two slopes);
(ii) y_0 in [0, K_0], no costs, K_0 the largest box. Random pairs of states, the common quantile integrated by quadrature.
Controls outside the hypotheses: (a) decreasing phi_k, (b) K_0 not the largest, (c) both walls of y_0 with costs.   Run: env/venv/bin/python theory/scripts/check_onewall.py   (seconds)"""
import numpy as np
rng = np.random.default_rng(0); U = (np.arange(400) + .5) / 400

def quantile(u, lo, hi, r1, r2, c):                          # inverse distribution function of exp(-phi) on [lo, hi]; phi has slope r1 below c, r2 above
    def mass(a, b, r): return np.where(np.abs(r * (b - a)) < 1e-9, b - a, -np.expm1(-r * (b - a)) / np.where(r == 0, 1, r))
    def inv(m, a, r): return a + np.where(np.abs(r * m) < 1e-9, m, -np.log1p(-np.minimum(r * m, 1 - 1e-15)) / np.where(r == 0, 1, r))
    k = np.clip(c, lo, hi); m1 = mass(lo, k, r1); m2 = np.exp(-r1 * (k - lo)) * mass(k, hi, r2); m = u * (m1 + m2)
    return np.where(m <= m1, inv(m, lo, r1), inv((m - m1) * np.exp(r1 * (k - lo)), k, r2))

def worst(kind, cases=4000):
    out = []
    for _ in range(cases):
        n = rng.integers(1, 9); K = np.exp(rng.normal(0, 1.5, n)); r1 = np.exp(rng.normal(0, 2, n)) * (rng.random(n) < .8); r2 = r1 + np.exp(rng.normal(0, 2, n)) * (rng.random(n) < .5); c = K * rng.random(n)
        r1, r2 = np.minimum(r1, 60 / K), np.minimum(r2, 60 / K)          # beyond 60 widths nothing changes, and exp() overflows
        K0 = np.inf
        if kind in ("ii", "b"): r1 = r2 = 0 * r1; K0 = K.max() * (1 + rng.random()) if kind == "ii" else K.min() * rng.random()
        if kind == "a": r1, r2 = -r2, -r1
        if kind == "c": K0 = K.max() * (1 + rng.random())
        S = (K.sum() + (K0 if np.isfinite(K0) else 0)) * rng.random()
        def state():                                          # a random point of the polytope, often at its faces
            y = np.zeros(n); left = S
            for k in rng.permutation(n):
                a = max(0., left - K0 - K[[j for j in range(n) if j != k and not done[j]]].sum()); b = min(K[k], left)
                y[k] = a + (b - a) * (rng.random() if rng.random() < .7 else rng.integers(0, 2)); left -= y[k]; done[k] = True
            return y
        done = np.zeros(n, bool); x = state(); done[:] = False; y = state(); x0, y0 = S - x.sum(), S - y.sum()
        if min(x0, y0) < -1e-9 or max(x0, y0) > K0 + 1e-9: continue
        D = y - x; D0 = y0 - x0; q = (D**2).sum() + D0**2 / 2
        if q < 1e-12: continue
        new = 0
        for k in range(n):
            z = []
            for v, v0 in ((x, x0), (y, y0)):
                s = v[k] + v0; lo, hi = max(0., s - K0), min(s, K[k]); z.append(quantile(U, lo, max(hi, lo), r1[k], r2[k], c[k]))
            d = z[1] - z[0]; d0 = D[k] + D0 - d; new += q - D[k]**2 - D0**2 / 2 + (d**2 + d0**2 / 2).mean()
        out.append(new / n / q - (1 - 1 / (2 * n)))
    return np.array(out)

for kind, txt in (("i", "(i)  hypotheses hold"), ("ii", "(ii) hypotheses hold"), ("a", "control a: costs that push towards the wall"), ("b", "control b: partner not the largest unit"), ("c", "control c: costs and both walls of the partner")):
    w = worst(kind); print(f"{txt:50s} {len(w)} pairs of states: largest (factor - bound) {w.max():+.4f}, violations {(w > 1e-4).mean():.1%}")

# Proposition 3: exact gaps on a lattice (geometric laws), simplex basis against the pivoted one
import itertools
from scipy.sparse.linalg import LinearOperator, eigsh

def gap(w, keys):                                             # keys: for every move the label of the line through each point
    h = np.sqrt(w); L = [(k, np.bincount(k, w)) for k in keys]
    def ap(v): v = np.ravel(v); f = v / h; return h * sum((np.bincount(k, w * f) / t)[k] for k, t in L) / len(L) - h * (h @ v)
    return 1 - eigsh(LinearOperator((len(w),) * 2, matvec=ap, dtype=float), k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0]

label = lambda cols: np.unique(np.stack(cols, 1), axis=0, return_inverse=True)[1].ravel()
for n, M in ((1, 40), (2, 26), (3, 15)):
    Y = np.array(list(itertools.product(range(M), repeat=n))); Y = Y[Y.sum(1) < 1.5 * M]; B = np.arange(24)
    y = np.repeat(Y, len(B), 0); b = np.tile(B, len(Y)); z = y.sum(1) + b; w = np.exp(-.7 * (y.sum(1) + z)); w /= w.sum(); c = [y[:, k] for k in range(n)]
    others = lambda k: [c[j] for j in range(n) if j != k]
    print(f"Prop. 3, n = {n}: 1/gap, simplex basis {1 / gap(w, [label(others(k) + [z]) for k in range(n)] + [label(c)]):.2f}, pivoted basis {1 / gap(w, [label(others(k) + [b]) for k in range(n)] + [label(c)]):.2f}")
