"""NEXT_EXPERIMENTS X44: energies of a step by the forces, (gZ)'W U, U the change left after the step's answer. One step of a small grid (angles, outputs, shedding; limits of lines, units, dump), random rooms, 6 labels.
Error of that formula against the bound eps/2 (gZ)'W(gZ), and against the number U_j'WU_j - (gZ_j)'WU_j that can be had at run time. Truth: the answer refined in long double. Usage: check_force_energies.py      (1 min)"""
import numpy as np, scipy.linalg as sl
rng = np.random.default_rng(2); L = np.longdouble; eps = 2.0**-52
def step(side, spread, ref_only=True):
    N = side * side; E = [(i * side + j, i * side + j + 1) for i in range(side) for j in range(side - 1)] + [(i * side + j, (i + 1) * side + j) for i in range(side - 1) for j in range(side)]
    b = np.exp(rng.normal(size=len(E))) * 50; n = (N - 1) + 2 * N; A = []; W = []; ang = lambda v: v - 1
    room = lambda s: s * np.exp(-spread * rng.random())
    Bal = np.zeros((N, n))
    for (i, j), bb in zip(E, b):
        r = np.zeros(n)
        if i: r[ang(i)] = bb
        if j: r[ang(j)] = -bb
        Bal[i] -= r; Bal[j] += r; A += [r, -r]; W += [room(1.)**-2, room(1.)**-2]
    for v in range(N):
        for k in (0, 1): r = np.zeros(n); r[N - 1 + k * N + v] = 1; Bal[v] += r; A += [r, -r]; W += [room(1.)**-2, room(1.)**-2]
    m0 = len(A); A = np.array(A + list(Bal)); W = np.array(W + [room(1.)**-2 for _ in range(N)]); return A, W, m0, N
def one(side, spread, r):
    A, W, m0, N = step(side, spread); G = np.zeros((len(A), r)); lab = np.arange(N) % r; G[m0 + np.arange(N), lab] = np.exp(-rng.exponential(size=N))
    H = (A.T * W) @ A; c = sl.cho_factor(H); X = -sl.cho_solve(c, (A.T * W) @ G); U = G + A @ X
    # truth: refine in long double from the factor until it stands
    Al, Wl, Gl = A.astype(L), W.astype(L), G.astype(L); Xl = X.astype(L)
    for _ in range(12): R = (Al.T * Wl) @ (Gl + Al @ Xl); d = sl.cho_solve(c, R.astype(float)); Xl = Xl - d
    Ul = Gl + Al @ Xl; T = (Ul.T * Wl) @ Ul; f = (G.T * W) @ U; q = (U.T * W) @ U; g = np.einsum('aj,a,aj->j', G, W, G); s = np.sqrt(np.outer(g, g)) * eps / 2
    post = np.abs(np.diag(q) - np.diag(f)); ef, eq = np.abs(f - T).astype(float), np.abs(q - T).astype(float)
    big = np.diag(ef) > np.diag(s); rat = (np.diag(ef) / np.maximum(post, 1e-300))[big]
    return (ef / s).max(), np.diag(ef / s).max(), (eq / s).max(), np.median(rat) if len(rat) else 1.0, rat.max() if len(rat) else 1.0, (np.diag(ef) / np.diag(T).astype(float)).max(), (g / np.diag(T).astype(float)).max()
for side in (6, 12, 20):
    for spread in (0., 4., 8., 12.):
        v = np.array([one(side, spread, 6) for _ in range(12 if side < 20 else 3)]); print('grid %2d^2, rooms down to %.0e | error by forces / bound: median %.1f, largest %.0f (diagonal %.0f) | full products / bound: %.1g | error / a posteriori, diagonal, where above the bound: median %.2f, largest %.2f | error / energy %.0e | (gZ)W(gZ) / energy up to %.0e' % (side, np.exp(-spread), np.median(v[:, 0]), v[:, 0].max(), v[:, 1].max(), v[:, 2].max(), np.median(v[:, 3]), v[:, 4].max(), v[:, 5].max(), v[:, 6].max()), flush=True)
