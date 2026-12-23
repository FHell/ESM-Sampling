"""The closed free energy as an optimiser (theory/16_optimiser.md): gap to the linear program, with capacities fixed or free.

One node: two gas units, wind, solar, a 6-hour battery, a long store, hourly steps, capacities at a yearly cost scaled to the horizon.
Minimise capital(K) + F_J(K), F_J(K) = (1/beta) max_pi [-pi.b - sum log z_j(r_j, u_j(K))], by Newton in (pi, K). Printed: the cost of the
mean dispatch minus the LP optimum (HiGHS), the gap the prices prove by themselves, and n/beta.

  python -I theory/scripts/check_optimiser.py DAYS STORE_HOURS        e.g. 14 100   (some seconds)
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import linprog

ND, HOURS = int(sys.argv[1]), float(sys.argv[2])
rng = np.random.default_rng(5); T = 24 * ND
h = np.arange(T); day, hod = h // 24, h % 24
w, x = np.zeros(ND), 0.
for d in range(ND):
    x = .7 * x + .7 * rng.normal(); w[d] = x
wind = np.clip(.35 + .22 * np.interp(h / 24, np.arange(ND) + .5, w) + .04 * rng.normal(size=T), .02, 1)
sun = np.maximum(np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * (.35 + .5 * rng.random(ND))[day], 1e-6)
load = 4500 + 900 * np.sin((hod - 9) / 24 * 2 * np.pi) + 500 * np.exp(-(hod - 19.)**2 / 6) + 300 * np.repeat(rng.normal(size=ND), 24)
NAMES = ["gas A", "gas B", "wind", "solar", "battery", "long store"]
CAP = np.array([45e3, 25e3, 110e3, 45e3, 60e3, 90e3]) * T / 8760                     # EUR per MW over the horizon
EH, ET, o, I = [6., HOURS], [.95, .85], np.ones(T), sp.identity(T, format="csr")
P = sp.csr_matrix((o, (h, (h + 1) % T)), (T, T))
A = sp.bmat([[I, I, I, I, I, -I, -I, I, -I, I, None, None], [None] * 6 + [-ET[0] * I, I / ET[0], None, None, P - I, None],
             [None] * 8 + [-ET[1] * I, I / ET[1], None, P - I]], format="csr")
b, c = np.r_[load, np.zeros(2 * T)], np.repeat([90., 160, .5, .4, 3000, 5, .3, .3, .3, .3, 0, 0], T)
a = {0: (0, o), 1: (1, o), 2: (2, wind), 3: (3, sun), 6: (4, o), 7: (4, o), 8: (5, o), 9: (5, o), 10: (4, EH[0] * o), 11: (5, EH[1] * o)}
U = sp.lil_matrix((12 * T, 6)); u0 = np.zeros(12 * T); u0[4 * T:6 * T] = 1e5            # u = u0 + U K: shed and dump have fixed limits
for j, (k, v) in a.items(): U[j * T:(j + 1) * T, k] = v[:, None]
U = U.tocsr(); n = 12 * T


def parts(r, u):
    """log z, mean, variance, density at u, for the density ~ exp(-r x) on [0, u]; and d mean/du, d density/du"""
    z = r * u; s = np.abs(z) < 1e-2; q = np.where(s, 1., z); e = np.exp(-np.abs(q)); aq = np.abs(q); m = 1 / aq - e / (1 - e); v = 1 / q**2 - e / (1 - e)**2
    m = np.where(s, .5 - z / 12 + z**3 / 720, np.where(q < 0, 1 - m, m)); v = np.where(s, 1 / 12 - z**2 / 240, v)
    lz = np.log(u) + np.where(s, -z / 2 + z**2 / 24, np.log(-np.expm1(-aq) / aq) + np.where(q < 0, -q, 0.))
    f = np.where(s, 1 - z / 2 + z**2 / 12, np.where(q > 0, aq * e / (1 - e), aq / (1 - e))) / u
    return lz, m * u, v * u * u, f, f * (u - m * u), -f * (r + f)


def solve(beta, pi, K, free):
    """stationary point of beta CAP.K - pi.b - sum log z (min over K, max over pi): Newton's method with step control on the residual,
    for fixed capacities on the convex function pi.b + sum log z, which cannot run away"""
    def state(pi, K):
        u, r = u0 + U @ K, beta * c + A.T @ pi; q = parts(r, u)
        g1, g2 = b - A @ q[1], beta * CAP - U.T @ q[3] if free else np.zeros(6)
        return u, r, q, g1, g2, np.linalg.norm(np.r_[g1 / 1e3, g2 * K]), pi @ b + q[0].sum()
    u, r, q, g1, g2, norm, psi = state(pi, K)
    for it in range(400):
        if norm < 1e-6: break                                      # balances to about 1 kW
        _, m, v, f, mu, fu = q; H = (A @ sp.diags(v) @ A.T).tocsc(); s = 1 / np.sqrt(H.diagonal())
        lu = sla.splu((sp.diags(s) @ H @ sp.diags(s) + 1e-14 * sp.identity(len(b))).tocsc()); inv = lambda Y: s[:, None] * lu.solve(s[:, None] * Y)
        if free:                                                   # d g1 = H dpi - B dK,  d g2 = B' dpi - U' fu U dK
            B = (A @ sp.diags(mu) @ U).toarray(); Y = inv(np.c_[B, g1]); dK = np.linalg.solve(B.T @ Y[:, :6] - (U.T @ sp.diags(fu) @ U).toarray(), B.T @ Y[:, 6] - g2)
            dpi = Y[:, :6] @ dK - Y[:, 6]; t = min(1., .9 / max(1e-300, np.max(-dK / K)))
        else: dK, dpi, t = np.zeros(6), -inv(g1[:, None])[:, 0], 1.
        while True:
            new = state(pi + t * dpi, K + t * dK)
            if (free or norm < 1e-3) and new[5] < (1 - 1e-4 * t) * norm: break
            if not free and new[6] < psi + 1e-4 * t * (g1 @ dpi): break
            if t < 1e-6: return pi, K, it, q[1], r, np.abs(g1).max()     # round-off
            t /= 2
        pi, K = pi + t * dpi, K + t * dK; u, r, q, g1, g2, norm, psi = new
    return pi, K, it, q[1], r, np.abs(g1).max()


for free in (False, True):
    K0 = np.array([2600., 1400, 5000, 5000, 900, 900]); t0 = time.time()
    if free: lp = linprog(np.r_[c, CAP], A_eq=sp.hstack([A, sp.csr_matrix((3 * T, 6))]).tocsr(), b_eq=b, A_ub=sp.hstack([sp.identity(n), -U]).tocsr(), b_ub=u0, bounds=(0, None), method="highs")
    else: lp = linprog(c, A_eq=A, b_eq=b, bounds=np.c_[np.zeros(n), u0 + U @ K0], method="highs")
    best = lp.fun; print(("capacities free" if free else "capacities fixed") + f": {n} variables, LP optimum {best / 1e6:.4f} MEUR ({time.time() - t0:.1f} s)", "K", np.round(lp.x[n:]) if free else "")
    pi, K, beta, tot = np.r_[-4e-5 * 90 * o, np.zeros(2 * T)], K0, 4e-5, 0
    for step in range(8):
        pi, K, it, m, r, err = solve(beta, pi, K, free); tot += it; u = u0 + U @ K; fixed = np.ones(n, bool)
        if free: fixed[:] = u0 > 0
        cost = c @ m + (CAP @ K if free else 0); dual = (-pi @ b + (np.minimum(r, 0) * u)[fixed].sum()) / beta
        dualfeas = (beta * CAP - U.T @ np.maximum(-r, 0)).min() if free else 0.
        print(f"  beta {beta:.1e}: cost - LP {(cost - best) / 1e6:10.5f}, LP - bound from the prices {(best - dual) / 1e6:10.5f}, sum / (n/beta) {(cost - dual) * beta / n:.4f}, n/beta {n / beta / 1e6:10.5f} MEUR; Newton {it}, balance error {err:.0e}, dual slack {dualfeas:.1e}", np.round(K) if free else "")
        pi, beta = pi * 5, beta * 5
    print(f"  Newton steps in all {tot}, {time.time() - t0:.1f} s")
