"""Zoom expansion in time (theory/reviews/04_beyond_optimisation.md): F ~ F_coarse + sum over days (F with that day fine - F_coarse).

One node: two gas units, wind, solar, a 6-hour battery, a long store; a day is fine (1 h steps) or coarse. F is the closed free energy of
reviews/03 (smoothed cost, not the flat density), one convex solve each. Printed: the value of every capacity and its error in % of the fine
model, for the coarse model and for the expansion. By the reviewer of 2026-12-24, tidied by the author of the notes.

  python -I theory/scripts/check_zoom.py DAYS STORE_HOURS scarce|ample COARSE_HOURS[,...] [BETA]     e.g. 12 120 scarce 24,6   (1 s; 96 days 9 s)
BETA per EUR: 4e-5 is the project's; the report's own table was made with 9.6e-4. Two coarse models: `variables`, the report's (a coarse step has one
variable per unit), and `prices` (every hourly variable is kept, only the prices of the balances and store equations are constant within a coarse
step: the equations hold for its sum only; F_coarse <= F_fine always).
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

ND, HOURS, CASE, COARSE = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], [int(q) for q in sys.argv[4].split(",")]
BETA, t0, rng = float(sys.argv[5]) if len(sys.argv) > 5 else 4e-5, time.time(), np.random.default_rng(5)
NAMES = ["gas A", "gas B", "wind", "solar", "battery", "long store"]
K0 = np.array({"scarce": [2200., 1200, 5000, 5000, 900, 900], "ample": [3000., 1600, 5000, 5000, 900, 900]}[CASE])
EH, ET = [6., HOURS], [.95, .85]
h = np.arange(24 * ND); day, hod = h // 24, h % 24
w, x = np.zeros(ND), 0.
for d in range(ND):
    x = .7 * x + .7 * rng.normal(); w[d] = x
wind = np.clip(.35 + .22 * np.interp(h / 24, np.arange(ND) + .5, w) + .04 * rng.normal(size=len(h)), .02, 1)
sun = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * (.35 + .5 * rng.random(ND))[day]
load = 4500 + 900 * np.sin((hod - 9) / 24 * 2 * np.pi) + 500 * np.exp(-(hod - 19.)**2 / 6) + 300 * np.repeat(rng.normal(size=ND), 24)


def moments(r, u):
    """mean and variance of the density ~ exp(-r x) on [0, u], and log of its integral"""
    z = r * u; small = np.abs(z) < 1e-3; zz = np.where(small, 1., z); a = np.abs(zz); e = np.exp(-a)
    m, v = 1 / a - e / (1 - e), 1 / a**2 - e / (1 - e)**2
    m, v = np.where(small, .5 - z / 12, np.where(zz < 0, 1 - m, m)), np.where(small, 1 / 12 - z * z / 240, v)
    tiny = np.abs(z) < 1e-6; q = np.abs(np.where(tiny, 1., z))
    lz = np.log(u) + np.where(tiny, -z / 2, np.log(-np.expm1(-q) / q) + np.where(z < 0, -z, 0.))
    return m * u, v * u * u, lz


def F(fine, hc, mode="variables"):
    """beta F and the value of every capacity (per MW, times beta) with the days `fine` in hours, the others in steps of hc hours"""
    g = [np.arange(24 * d + i, 24 * d + i + s) for d in range(ND) for s in [1 if d in fine else hc] for i in range(0, 24, s)]
    if mode == "prices": C, g = sp.csr_matrix((np.ones(24 * ND), (np.concatenate(g), np.repeat(np.arange(len(g)), [len(a) for a in g])))), [np.array([i]) for i in range(24 * ND)]
    T, H = len(g), np.array([len(a) for a in g], float); W, S, L = (np.array([y[a].mean() for a in g]) for y in (wind, sun, load))
    o, S = np.ones(T), np.maximum(S, 1e-6)
    # per step: gas A, gas B, wind, solar, shed, dump, charge and release of both stores, levels of both stores (start of step)
    du = [(0, 0, o), (1, 1, o), (2, 2, W), (3, 3, S), (6, 4, o), (7, 4, o), (8, 5, o), (9, 5, o), (10, 4, EH[0] * o), (11, 5, EH[1] * o)]
    u = np.full((12, T), 1e5)
    for j, k, a in du: u[j] = K0[k] * a
    c = np.array([90., 160, .5, .4, 3000, 5, .3, .3, .3, .3, 0, 0])[:, None] * H * BETA
    I, Hd = sp.identity(T, format="csr"), sp.diags(H); P = sp.csr_matrix((o, (np.arange(T), (np.arange(T) + 1) % T)), (T, T))
    A = sp.bmat([[I, I, I, I, I, -I, -I, I, -I, I, None, None], [None] * 6 + [-ET[0] * Hd, Hd / ET[0], None, None, P - I, None],
                 [None] * 8 + [-ET[1] * Hd, Hd / ET[1], None, P - I]], format="csr")
    b, u, r0, AT, pi = np.r_[L, np.zeros(2 * T)], u.ravel(), c.ravel(), A.T.tocsr(), np.r_[-BETA * H * 80, np.zeros(2 * T)]
    if mode == "prices":                                           # prices constant within a coarse step: sums of the equations
        C = sp.block_diag([C] * 3, format="csr"); A, b, pi = (C.T @ A).tocsr(), C.T @ b, pi[:0]; AT = A.T.tocsr(); n = A.shape[0]; pi = np.r_[-np.full(n // 3, BETA * 80), np.zeros(2 * n // 3)]
    nq = A.shape[0]
    psi = lambda p: moments(r0 + AT @ p, u)[2].sum() + p @ b
    f = psi(pi)
    for it in range(300):                                          # Newton with step control
        m, v, _ = moments(r0 + AT @ pi, u); gr = b - A @ m; Hs = (A @ sp.diags(v) @ AT).tocsc(); s = 1 / np.sqrt(Hs.diagonal() + 1e-300)
        d = -s * sla.spsolve((sp.diags(s) @ Hs @ sp.diags(s) + 1e-13 * sp.identity(nq)).tocsc(), s * gr); dec = -gr @ d
        if dec < 1e-9: break
        t = 1.
        while (fn := psi(pi + t * d)) > f - 1e-4 * t * dec and t > 1e-10: t *= .5
        pi, f = pi + t * d, fn
    r = r0 + AT @ pi; lz = moments(r, u)[2]; dens = np.exp(-r * u - lz).reshape(12, T); val = np.zeros(6)
    for j, k, a in du: val[k] += (dens[j] * a).sum()
    return -f, val, it, nq // 3


full, pct = F(range(ND), 24), lambda q: "  ".join(f"{n} {100 * (v / f - 1):.1f}" for n, v, f in zip(NAMES, q, full[1]))
print(f"fine: {full[3]} steps, {full[2]} Newton steps; value, EUR/MW:", "  ".join(f"{n} {v / BETA:.0f}" for n, v in zip(NAMES, full[1])))
for mode, hc in [(m, q) for m in ("variables", "prices") for q in COARSE]:
    F0, F1 = F([], hc, mode), [F([d], hc, mode) for d in range(ND)]; z = [F0[k] + sum(a[k] - F0[k] for a in F1) for k in (0, 1)]
    print(f"coarse {mode}, outside {hc} h, zoom model {F1[0][3]} steps: beta (F_fine - F_coarse) {full[0] - F0[0]:.0f}, beta (F_fine - F_zoom) {full[0] - z[0]:.0f}")
    print("   error of the value, %, coarse:", pct(F0[1])); print("   error of the value, %, zoom:  ", pct(z[1]))
print(f"{time.time() - t0:.1f} s")
