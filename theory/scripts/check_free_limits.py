"""31 §31.34, Prop. 89: any polytope, flat law, M = sum n_b n_b' / u_b. Limit a with room u; w_b = max(1, (K u / u_b)^2), v the vector of least energy m = sum_{b != a} w_b (n_b.v)^2 with n_a.v = 1, V = -u v; N the number of other limits, K = 4 sqrt(m0 N).
At random states with m <= m0: div V by difference quotients against its formula, |div V + 1| <= 1/2, relative speed of every other room <= sqrt(m) / K, m must not rise along V, price tau_aa M(v,v) <= 2.
Rows: 0 random signs in few coordinates, 1 Gaussian, 2 levels and changes of a store, 3 node balances with lines (tree). Then Prop. 90: n near limits with one relation sum_+ u = sum_- u and a constant rest K: V lowers a and raises the others of its side in proportion; 2(1-s) + div V = 1 + (k-2)s with s the share, price <= 2 where u_a <= 1/kappa. Usage: check_free_limits.py [seed]   (seeds side by side)"""
import sys, numpy as np
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); W = np.full((4, 5), -np.inf); used = np.zeros(4, int); tried = np.zeros(4, int)
def rows(kind):
    d = int(rng.integers(3, 9)); I = np.eye(d)
    if kind == 0: A = rng.choice([-1., 0, 1], (3 * d, d), p=[.2, .6, .2])
    elif kind == 1: A = rng.normal(size=(2 * d, d)) / np.sqrt(d)
    elif kind == 2: D = np.diff(I, axis=0); A = np.r_[I, -I, D, -D]
    else: A = np.r_[I, -I, [I[int(rng.integers(0, j))] - I[j] for j in range(1, d)], -I.sum(0)[None]]
    return A[np.abs(A).sum(1) > 0]
def field(A, u, a, K):
    w = np.maximum(1, (K * u[a] / u)**2); o = np.arange(len(u)) != a; G = (A[o].T * w[o]) @ A[o]; s = 1 / np.sqrt(np.maximum(np.diag(G), 1e-300)); T = s[:, None] * np.linalg.pinv(s[:, None] * G * s, rcond=1e-14, hermitian=True) * s
    z = T @ A[a]; v = z / (A[a] @ z); t = A @ v; m = (w[o] * t[o]**2).sum(); To = T - np.outer(z, z) / (A[a] @ z); return v, t, m, w, To, o
for it in range(4000):
    kind = it % 4; A = rows(kind); n, d = A.shape
    if np.linalg.matrix_rank(A) < d: continue
    a = int(rng.integers(n)); m0 = float(rng.choice([3, 10, 40])); N = n - 1; K = 4 * np.sqrt(m0 * N); u = np.exp(rng.uniform(-9, 0, n)); u[a] = np.exp(rng.uniform(-7, 0)) / K
    if kind >= 2 and rng.random() < .7: u[rng.random(n) < .5] *= .02
    u[a] = min(u[a], 1 / K); o = np.arange(n) != a
    if np.linalg.matrix_rank(A[o]) < d: continue
    tried[kind] += 1; v, t, m, w, To, o = field(A, u, a, K)
    if not m <= m0 or abs(A[a] @ v - 1) > 1e-6: continue
    used[kind] += 1; near = o & (u < K * u[a]); D = 2 * u[a] * (t[near] / u[near] * w[near] * np.einsum('ij,jk,ik->i', A[near], To, A[near])).sum()
    V = lambda x: -(u + A @ x)[a] * field(A, u + A @ x, a, K)[0]; h = 1e-5 * u.min(); div = sum((V(h * e)[j] - V(-h * e)[j]) / (2 * h) for j, e in enumerate(np.eye(d))); kink = np.abs(K * u[a] / u[o] - 1).min() < 1e-3
    M = (A.T / u) @ A; q = np.sqrt(np.diag(M)); tau = np.linalg.inv(M / np.outer(q, q)) / np.outer(q, q); price = (A[a] @ tau @ A[a]) * (v @ M @ v); e = 1e-4; m2 = field(A, u - e * u[a] * t, a, K)[2]
    W[kind] = np.maximum(W[kind], [-1 if kink else abs(div + 1 + D), abs(D), (np.abs(u[a] * t[o] / u[o])).max() * K / np.sqrt(m), (m2 - m) / m / e, price])
for k, name in enumerate(('signs', 'Gaussian', 'store', 'tree')): print('%-9s %4d of %4d states free: |div - formula| %.1e, |div + 1| %.3f (<= .5), relative speed / (sqrt(m)/K) %.3f (<= 1), growth of m %.1e (<= 0), price %.3f (<= 2)' % (name, used[k], tried[k], *W[k]))
w = np.full(3, -np.inf)
for it in range(2000):                                                           # coordinates: all rooms but the last of the other side
    k, l = int(rng.integers(2, 9)), int(rng.integers(1, 9)); d = k + l - 1; A = np.r_[np.eye(d), np.r_[np.ones(k), -np.ones(l - 1)][None]]; x = np.exp(rng.uniform(-6, 0, d)); x[k:] *= .9 * x[:k].sum() / max(x[k:].sum(), 1e-9) * rng.random(); u = A @ x
    F = rng.normal(size=(d, d)) * np.exp(rng.uniform(-2, 2)); Kf = F.T @ F; kap = max((Kf[0, 0] - 2 * Kf[0, b] + Kf[b, b]) for b in range(1, k)); c = min(1, 1 / (kap * u[0])); u = u * c; x = x * c
    def V(x): a = x[0] / x[:k].sum(); v = np.zeros(d); v[1:k] = a * x[1:k]; v[0] = -v[1:k].sum(); return v
    h = 1e-6 * x.min(); div = sum((V(x + h * e)[j] - V(x - h * e)[j]) / (2 * h) for j, e in enumerate(np.eye(d))); a = x[0] / x[:k].sum(); M = Kf + (A.T / u) @ A; q = np.sqrt(np.diag(M)); tau = np.linalg.inv(M / np.outer(q, q)) / np.outer(q, q)
    w = np.maximum(w, [abs(2 * (1 - a) + div - 1 - (k - 2) * a), abs(V(x)[0] / x[0] + 1 - a), tau[0, 0] * (V(x) @ M @ V(x)) / x[0]**2])
print('one relation, 2000 states: |divergence - formula| %.1e, |speed of a - (share - 1)| %.1e, price %.3f (<= 2)' % tuple(w))
