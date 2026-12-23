"""How large must the parameter k of the Gamma variables be? (theory/17_choice_of_k.md)

Prop. 16: limits u_a > 0 at a point x, Gamma_a ~ Gamma(k) independent, M = sum (Gamma_a^2/k) a a'/u_a^2 (what the directions are computed from),
A = g'M^-1 g, N = the curvature that the draws really meet, weighted by what each direction does for f = g.x.
Printed: E N / E A on 18 random systems (1 500 draws), for the single direction M^-1 g and for all directions of an elimination order, against
the bounds C1 = k^2/((k-3)(k-4)) and C2 = k^2/s(k-8); and exactly (quadrature) for one limit, q = room elsewhere over its own room.

  python -I theory/scripts/check_k.py        (20 s)
"""
import numpy as np
from scipy.special import poch
from scipy.integrate import quad
from scipy.stats import gamma
rng = np.random.default_rng(3)


def smin(kap):
    """smallest node of the two-point Gauss rule for s = Gamma^2, Gamma ~ Gamma(kap)"""
    m = [1.] + [poch(kap, 2 * i) for i in (1, 2, 3)]
    H1, H0 = np.array([[m[1], m[2]], [m[2], m[3]]]), np.array([[m[0], m[1]], [m[1], m[2]]])
    d = np.diag(1 / np.sqrt(np.diag(H0))); return np.linalg.eigvals(np.linalg.solve(d @ H0 @ d, d @ H1 @ d)).real.min()


C1 = lambda k: k * k / ((k - 3) * (k - 4)) if k > 4 else np.inf
C2 = lambda k: k * k / smin(k - 8) if k > 8 else np.inf


def ratios(L, u, g, k, S):
    """L: rows a, u: distances; returns E N / E A for the direction M^-1 g and for the conjugate directions of the given order, and E A (k+1) / g'G^-1 g"""
    n, p = L.shape; Ga = rng.gamma(k, size=(S, n)); W = Ga / np.sqrt(k) / u
    M = np.einsum("sa,ai,aj->sij", W**2, L, L); C = np.linalg.cholesky(M)
    Wd = np.linalg.solve(C, np.broadcast_to(np.eye(p), M.shape)).transpose(0, 2, 1)        # columns w_j, w_j'M w_j = 1
    gw = np.einsum("i,sij->sj", g, Wd); aw = np.einsum("ai,sij->saj", L / u[:, None], Wd)
    d = np.einsum("sij,sj->si", Wd, gw); A = (gw**2).sum(1)
    N1 = k * ((d @ (L / u[:, None]).T)**2).sum(1); N2 = k * np.einsum("sj,saj->s", gw**2, aw**2)
    G = (L / u[:, None]).T @ (L / u[:, None]); return N1.mean() / A.mean(), N2.mean() / A.mean(), A.mean() * (k + 1) / (g @ np.linalg.solve(G, g))


print("  k     C1      C2   (k+1)C1  (k+1)C2 | largest E N/E A over systems: direction of f, all directions | smallest (k+1) E A / g'G^-1 g")
sysm = []
for p in (4, 12, 30):
    for t in range(6):                                                    # random sparse limits, distances over four orders of magnitude
        L = np.vstack([np.eye(p), rng.normal(size=(2 * p, p)) * (rng.random((2 * p, p)) < 4 / p)]); L = L[np.abs(L).sum(1) > 0]
        sysm.append((L, 10**rng.uniform(-2, 2, len(L)), rng.normal(size=p) * (rng.random(p) < .5) + 1e-3))
E = lambda F, k: quad(lambda y: F(np.exp(y)) * gamma.pdf(np.exp(y), k) * np.exp(y), -25, 6, limit=400, epsabs=0, epsrel=1e-10, points=[-5, 0, 1, 2, 3, 4])[0]
R = lambda q, k: k * k * E(lambda G: (1 + q * G * G)**-2, k) / E(lambda G: G * G * (1 + q * G * G)**-2, k)      # one limit, exact
for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 40):
    r = np.array([ratios(*s, k, 1500) for s in sysm])
    print(f"{k:3d} {C1(k):7.2f} {C2(k):8.2f} {(k + 1) * C1(k):8.1f} {(k + 1) * C2(k):8.1f} | {r[:, 0].max():9.2f} {r[:, 1].max():9.2f} | {r[:, 2].min():6.3f} | one limit, q = 0.01, 1, 100, 1e4: " + " ".join(f"{R(q, k):9.2f}" for q in (.01, 1, 100, 1e4)))

