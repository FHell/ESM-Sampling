"""Deterministic checks of Theorem 1 (theory/01_subspace_gibbs.md): for pi ~ exp(-U) with H_lo <= Hess U and phi_j' Hess U phi_j <= l_j,
   sum_j p_j KL(mu P_j | pi) <= (1 - lam) KL(mu | pi),   lam = lam_min(H_lo^1/2 (sum_j p_j phi_j phi_j'/l_j) H_lo^1/2).
A: Gaussian pi and mu (closed form), random overcomplete directions.  B: non-Gaussian pi in the plane (soft walls), quadrature.
C: the bound is the exact spectral gap for a Gaussian pi.   Run: env/venv/bin/python theory/scripts/check_theorem1.py"""
import numpy as np
rng = np.random.default_rng(1)

def sqrtm(H):
    w, V = np.linalg.eigh(H); return (V * np.sqrt(w)) @ V.T

def lam_bound(H, Phi, l, p):
    R = sqrtm(H); return np.linalg.eigvalsh(R @ (Phi * (p / l)) @ Phi.T @ R)[0]

def kl(m, S, H):                      # KL(N(m,S) | N(0,H^-1))
    return 0.5 * (np.trace(H @ S) - len(m) + m @ H @ m - np.linalg.slogdet(H)[1] - np.linalg.slogdet(S)[1])

worst, n_a = -np.inf, 0
for trial in range(4000):
    n = rng.integers(2, 7); J = rng.integers(n, 3 * n + 1)
    A = rng.normal(size=(n, n)); H = A @ A.T + 0.05 * np.eye(n)
    Phi = rng.normal(size=(n, J)) * np.exp(rng.normal(size=J)); p = rng.dirichlet(np.ones(J))
    l = np.einsum('ij,ik,kj->j', Phi, H, Phi)
    lam = lam_bound(H, Phi, l, p)
    B = rng.normal(size=(n, n)) * np.exp(rng.normal()); S = B @ B.T + 1e-3 * np.eye(n); m = rng.normal(size=n) * np.exp(rng.normal())
    k0 = kl(m, S, H); s = 0.
    for j in range(J):                # KL(mu P_j | pi) = KL of the marginals on x mod phi_j
        Q = np.linalg.svd(Phi[:, j:j+1])[0][:, 1:]
        Hm = np.linalg.inv(Q.T @ np.linalg.inv(H) @ Q)
        s += p[j] * kl(Q.T @ m, Q.T @ S @ Q, Hm)
    worst = max(worst, s / k0 - (1 - lam)); n_a += 1
print(f"A  {n_a} Gaussian cases: max of (contraction factor - bound) = {worst:.2e}  (theorem: <= 0)")

# C: exact gap of the random-scan chain on L2(pi) for Gaussian pi = lam (linear functions are extremal)
dev = 0.
for trial in range(300):
    n = 5; J = 9; A = rng.normal(size=(n, n)); H = A @ A.T + 0.1 * np.eye(n); Phi = rng.normal(size=(n, J)); p = rng.dirichlet(np.ones(J))
    l = np.einsum('ij,ik,kj->j', Phi, H, Phi); lam = lam_bound(H, Phi, l, p)
    G = np.eye(n) - (Phi * (p / l)) @ Phi.T @ H
    dev = max(dev, abs((1 - lam) - np.max(np.linalg.eigvals(G).real)))
print(f"C  gap on linear functions - lam: {dev:.1e}")

# B: planar target, U = 0.5 x'Hx + soft walls; mu a Gaussian mixture; heat bath along a line = redistribute along the line
g = np.linspace(-6, 6, 481); h = g[1] - g[0]; X, Y = np.meshgrid(g, g, indexing='ij'); worst = -np.inf
sp = lambda t: np.logaddexp(0, t)
dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]
def line_marg(F, d):                  # sums along the direction d of a grid function
    if d == (1, 0): return F.sum(0)
    if d == (0, 1): return F.sum(1)
    k = F.shape[0]; G = F if d == (1, -1) else F[:, ::-1]
    I, J_ = np.indices(F.shape); return np.bincount((I + J_).ravel(), weights=G.ravel(), minlength=2 * k - 1)
for trial in range(60):
    A = rng.normal(size=(2, 2)); H0 = 0.3 * A @ A.T + 0.15 * np.eye(2)
    walls = [(rng.normal(size=2), rng.normal(), np.exp(rng.normal())) for _ in range(3)]
    U = 0.5 * (H0[0, 0] * X * X + 2 * H0[0, 1] * X * Y + H0[1, 1] * Y * Y)
    up = H0.copy()
    for a, b, c in walls:
        U = U + c * sp(a[0] * X + a[1] * Y - b); up = up + 0.25 * c * np.outer(a, a)   # softplus'' <= 1/4
    pi = np.exp(-U); pi /= pi.sum()
    mu = sum(w * np.exp(-((X - m[0])**2 + (Y - m[1])**2) / (2 * s * s)) for w, m, s in
             [(rng.random(), 2 * rng.normal(size=2), 0.4 + rng.random()) for _ in range(3)]); mu /= mu.sum()
    Phi = np.array(dirs, float).T; p = rng.dirichlet(np.ones(4))
    l = np.einsum('ij,ik,kj->j', Phi, up, Phi); lam = lam_bound(H0, Phi, l, p)
    ent = lambda a, b: float(np.sum(np.where(a > 1e-300, a * np.log(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)), 0)))
    s = sum(pj * ent(line_marg(mu, d), line_marg(pi, d)) for pj, d in zip(p, dirs))
    worst = max(worst, s / ent(mu, pi) - (1 - lam))
print(f"B  60 planar soft-wall cases: max of (contraction factor - bound) = {worst:.2e}  (theorem: <= 0)")
