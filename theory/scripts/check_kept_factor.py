# theory/43 §43.5 (g), Lemma 179: the capacities' matrix C kept over several Newton steps. Small linear program (R regions, T steps, wind, gas, charge, discharge, level, lines; capacities free),
# logarithmic centres from 1 % to 0.01 % of the cost. Conjugate gradients on C x = b with an older C as preconditioner: iterations to 1e-2 and 1e-6, and the spread of the weights' change that bounds them.
#     python3 -I theory/scripts/check_kept_factor.py R T   (8 12: 5 s; 24 12: a minute);   R T response: the change of all capacities with a cost, from C^-1
import os; [os.environ.setdefault(k, "3") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import sys
import numpy as np
rng = np.random.default_rng(0); R, T = (int(a) for a in (sys.argv[1:3] or (8, 12))); tt = np.arange(T)
nv = 6; ny = nv * R * T; nK = 5 * R; n = ny + nK; iy = lambda v, r, t: v * R * T + r * T + t; iK = lambda c, r: ny + c * R + r     # wind, gas, charge, discharge, level, line r -> r+1; capacities wind, gas, power, energy, line
c = np.zeros(n); A = []; b = []; G = []; g = []                  # A x = b, G x <= g
load = 1 + 0.3 * np.sin(2 * np.pi * (tt / T - 0.4))[None] + 0.1 * rng.random((R, T)); wind = np.clip(0.4 + 0.35 * np.sin(2 * np.pi * (tt[None] / T + rng.random((R, 1)))) + 0.2 * rng.standard_normal((R, T)), 0.01, 1)
for r in range(R):
    for k, x in enumerate((8 * (1 + 0.1 * rng.random()), 3, 1.5, 0.3, 1.0)): c[iK(k, r)] = x; row = np.zeros(n); row[iK(k, r)] = -1; G.append(row); g.append(0)
    for t in range(T):
        c[iy(1, r, t)] = 1.5; a = np.zeros(n); a[iy(0, r, t)] = a[iy(1, r, t)] = a[iy(3, r, t)] = 1; a[iy(2, r, t)] = -1; a[iy(5, r, t)] -= 1; a[iy(5, (r - 1) % R, t)] += 1; A.append(a); b.append(load[r, t])
        a = np.zeros(n); a[iy(4, r, t)] += 1; a[iy(4, r, (t - 1) % T)] -= 1; a[iy(2, r, t)] = -0.95; a[iy(3, r, t)] = 1 / 0.95; A.append(a); b.append(0)
        for v, k, s in ((0, 0, wind[r, t]), (1, 1, 1), (2, 2, 1), (3, 2, 1), (4, 3, 1), (5, 4, 1)):
            row = np.zeros(n); row[iy(v, r, t)] = 1; row[iK(k, r)] = -s; G.append(row); g.append(0); row = np.zeros(n); row[iy(v, r, t)] = -1
            if v == 5: row[iK(k, r)] = -1
            G.append(row); g.append(0)
A, b, G, g = np.array(A), np.array(b), np.array(G), np.array(g); m = len(A)
def capmat(h):                                    # Schur complement on the capacities
    H = (G.T * h) @ G; K = np.block([[H[:ny, :ny], A[:, :ny].T], [A[:, :ny], np.zeros((m, m))]]); E = np.vstack([H[:ny, ny:], A[:, ny:]]); return H[ny:, ny:] - E.T @ np.linalg.solve(K, E), H
def cg(C, L, r0, tol):
    x = 0 * r0; r = r0.copy(); z = np.linalg.solve(L.T, np.linalg.solve(L, r)); p = z; rz = r @ z; r1 = rz
    for i in range(1, 500):
        q = C @ p; a = rz / (p @ q); x = x + a * p; r = r - a * q; z = np.linalg.solve(L.T, np.linalg.solve(L, r)); n_ = r @ z
        if n_ < tol ** 2 * r1: return i
        p = z + n_ / rz * p; rz = n_
    return 500
x = np.concatenate([np.full(ny, 0.5), np.full(nK, 4.0)]); x[iy(5, 0, 0):iy(5, R - 1, T - 1) + 1] = 0
x = np.linalg.lstsq(A, b - A @ x, rcond=None)[0] + x; x[ny:] = 60        # wide start; the phase without feasibility is not counted
s = g - G @ x
if s.min() <= 0:                                  # shift: raise capacities, solve for flows inside
    for _ in range(50):
        h = 1 / np.maximum(s, 0.02) ** 2; H = (G.T * h) @ G + 1e-9 * np.eye(n); K = np.block([[H, A.T], [A, np.zeros((m, m))]]); d = np.linalg.solve(K, np.concatenate([G.T @ (h * np.minimum(s - 0.05, 0) * 1.0) * 1.0, b - A @ x]))[:n]; x = x + d; s = g - G @ x
        if s.min() > 1e-3 and abs(A @ x - b).max() < 1e-9: break
assert s.min() > 0, s.min()
def centre(x, mu, track=None):
    for it in range(200):
        s = g - G @ x; h = mu / s ** 2; C, H = capmat(h); K = np.block([[H, A.T], [A, np.zeros((m, m))]]); grad = c + mu * G.T @ (1 / s); d = np.linalg.solve(K, np.concatenate([-grad, b - A @ x]))[:n]; dec = np.sqrt(max(0, d @ (H @ d)) / mu)
        if track is not None: track.append((C, h, dec))
        if dec < 1e-3: return x
        e = G @ d; st = min(1.0, 0.95 / max((e / s).max(), 1e-9)); x = x + st * d
    return x
cost = None; mu = 1.0; x = centre(x, mu)
for _ in range(12):
    cost = c @ x; goal = 0.01 * cost / len(g)
    if mu <= goal * 1.001: break
    mu = max(goal, mu / 5); x = centre(x, mu)
print(f"{n} variables, {len(g)} limits, {nK} capacities, centre at {mu * len(g) / (c @ x):.4f} of the cost")
mu1 = mu
if "response" in sys.argv[1:]:                     # dK/dxi = -C^-1 at a centre, against solving again with one capital cost raised by a share of itself
    for share in (1e-2, 1e-3, 1e-4):
        mu = share * (c @ x) / len(g); y = centre(x, mu); C, _ = capmat(mu / (g - G @ y) ** 2); Ci = np.linalg.inv(C); i = iK(0, 1); c0 = c[i]; out = []
        for up in (1e-5, 1e-3, 1e-2, 0.05):
            c[i] = c0 * (1 + up); z = centre(y, mu); c[i] = c0; d = (z - y)[ny:]; p = -Ci[:, i - ny] * c0 * up; out.append(f"{100 * up:g} %: {np.linalg.norm(d - p) / np.linalg.norm(d):.3f}")
        d = -Ci[:, i - ny]; print(f"centre at {share:g} of the cost, wind of region 1 dearer, error of the predicted change | " + ", ".join(out) + f" | its own fall {-d[1]:.2f} per unit of cost, wind elsewhere {d[:R].sum() - d[1]:+.2f}, gas {d[R:2 * R].sum():+.2f}, all lines {d[4 * R:].sum():+.2f}")
    sys.exit()
for factor in (10, 3):
    y = x.copy(); mu = mu1; C, _ = capmat(mu / (g - G @ y) ** 2); L0 = np.linalg.cholesky(C); h0 = mu / (g - G @ y) ** 2; tot = {"decade": [], "every 5th": [], "last": []}; bnd = []; fresh = 0; L5 = Ll = L0; k = 0; steps = 0
    while mu > mu1 / 100 * 1.001:
        mu /= factor; mu = max(mu, mu1 / 100); tr = []; y = centre(y, mu, tr); steps += len(tr)
        for C, h, dec in tr:
            r = rng.standard_normal(nK) * np.sqrt(np.diag(C))
            tot["decade"].append((cg(C, L0, r, 1e-2), cg(C, L0, r, 1e-6))); tot["every 5th"].append((cg(C, L5, r, 1e-2), cg(C, L5, r, 1e-6))); tot["last"].append((cg(C, Ll, r, 1e-2), cg(C, Ll, r, 1e-6))); q = h / h0; X = np.linalg.solve(L0, np.linalg.solve(L0, C).T); ev = np.linalg.eigvalsh((X + X.T) / 2); bnd.append((q.max() / q.min(), ev[-1] / ev[0]))
            k += 1; Ll = np.linalg.cholesky((C + C.T) / 2)
            if k % 5 == 0: L5 = Ll
        if mu <= mu1 / 10 * 1.001 and not fresh: L0 = Ll; h0 = h; fresh = 1
    f = lambda key, j: f"{np.mean([a[j] for a in tot[key]]):.0f} (most {max(a[j] for a in tot[key])})"
    print(f"cooling by {factor} at a time, {steps} Newton steps for two decades | factor kept for a decade: {f('decade', 0)} to 1e-2, {f('decade', 1)} to 1e-6; every 5th step: {f('every 5th', 0)}, {f('every 5th', 1)}; from the step before: {f('last', 0)}, {f('last', 1)} | condition at most {max(a[1] for a in bnd):.0f}, bound by the weights {max(a[0] for a in bnd):.0e}")
