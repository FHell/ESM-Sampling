"""28 §28.7, Prop. 83: coarse vectors of a block preconditioner from one small eigenproblem per region, without names. Toy: a ring of regions, each with stores (chain over T steps) and capacities (constant in time), units and lines as hidden
coordinates, weights of limits spread over 1e4. S = Schur complement on levels and capacities. Local pencil: (a) whole year, energy of the region's own limits with everything outside free, against S_JJ: the bound of the Prop.;
(b) cheap: the same energies summed over the steps for patterns constant in time, each pattern then with its own chain. Printed: smallest, largest eigenvalue, condition, CG iterations to 1e-6.
Usage: check_spectral_coarse.py [regions stores caps steps seed soft]      soft: weights of lines, levels and capacity bounds times 10^-soft, units as they are: exchange between regions is cheap, a net change is not"""
import numpy as np, scipy.linalg as sl, sys
R, s, c, T, seed, soft = [int(v) for v in sys.argv[1:]] or (12, 3, 4, 24, 0, 3); rng = np.random.default_rng(seed); eps = 10.**-soft
nl, nc, nx = s * T, c, 3                                                    # per region: levels, capacities, hidden per step (2 units, line to the next region)
k = nl + nc; vis = R * k; n = vis + R * nx * T; rows, own, w = [], [], []
def add(r, coef, h): v = np.zeros(n); [v.__setitem__(i, v[i] + a) for i, a in coef]; rows.append(v); own.append(r); w.append(h)
lev = lambda r, i, t: r * k + i * T + t % T; cap = lambda r, j: r * k + nl + j; hid = lambda r, i, t: vis + r * nx * T + i * T + t % T
prof = np.array([[1 + .9 * np.cos(2 * np.pi * (t / T * (1 + j % 2) + .3 * j)) for t in range(T)] for j in range(c)])      # two kinds of capacity columns by their profile in time, no names used below
for r in range(R):
    for t in range(T):
        sp = lambda: 10**rng.uniform(-2, 2)
        for i in range(s): add(r, [(lev(r, i, t), 1.)], 1e-3 * eps * sp()); add(r, [(lev(r, i, t), 1.), (lev(r, i, t + 1), -1.)], .03 * sp())
        for i in range(2): add(r, [(hid(r, i, t), 1.)], .03 * sp())
        add(r, [(hid(r, 2, t), 1.)], .01 * eps * sp())                             # line limit
        bal = [(lev(r, i, t), 1.) for i in range(s)] + [(lev(r, i, t + 1), -1.) for i in range(s)] + [(hid(r, i, t), 1.) for i in range(2)] + [(cap(r, j), prof[j, t]) for j in range(c)] + [(hid(r, 2, t), -1.), (hid((r - 1) % R, 2, t), 1.)]
        add(r, bal, 10 * sp())                                               # the node's balance (dump)
    for j in range(c): add(r, [(cap(r, j), 1.)], 1e-2 * eps)
A, own, w = np.array(rows), np.array(own), np.array(w)
def schur(M, keep, drop): X = M[np.ix_(drop, drop)]; ev, V = np.linalg.eigh(X); i = ev > 1e-11 * ev[-1]; Y = V[:, i].T @ M[np.ix_(drop, keep)]; return M[np.ix_(keep, keep)] - Y.T @ (Y / ev[i][:, None])
M = (A.T * w) @ A; allv = np.arange(vis); S = schur(M, allv, np.arange(vis, n)); S = (S + S.T) / 2; J = [np.arange(r * k, (r + 1) * k) for r in range(R)]; loc = []
for r in range(R):
    a = own == r; Mr = (A[a].T * w[a]) @ A[a]; L = schur(Mr, J[r], np.setdiff1d(np.arange(n), J[r])); loc.append((L + L.T) / 2)
print('splitting: smallest eigenvalue of S - sum of local energies %.1e (must be >= 0)' % np.linalg.eigvalsh(S - sl.block_diag(*loc))[0])
B = sl.block_diag(*[np.linalg.inv(S[np.ix_(j, j)]) for j in J]); c0 = np.linalg.eigvalsh(np.linalg.cholesky(B).T @ S @ np.linalg.cholesky(B))[-1]
def report(name, Z, bound=None):
    P = B if Z is None else B + Z @ np.linalg.solve(Z.T @ S @ Z, Z.T); L = np.linalg.cholesky((P + P.T) / 2); e = np.linalg.eigvalsh(L.T @ S @ L); b = rng.normal(size=vis); x = 0 * b; res = b.copy(); z = P @ res; p = z; g = res @ z; it = 0; g0 = g
    while g > 1e-12 * g0 and it < 999: q = S @ p; a = g / (p @ q); x = x + a * p; res = res - a * q; z = P @ res; g1 = res @ z; p = z + g1 / g * p; g = g1; it += 1
    print('%-66s vectors %4d  smallest %.4f largest %.2f condition %8.1f  iterations %d%s' % (name, 0 if Z is None else Z.shape[1], e[0], e[-1], e[-1] / e[0], it, '' if bound is None else '  | bound on the condition %.0f' % bound))
report('blocks alone', None)
for th in (.3, .1, .03):
    Z = np.zeros((vis, 0))
    for r in range(R): e, V = sl.eigh(loc[r], S[np.ix_(J[r], J[r])]); z = np.zeros((vis, (e < th).sum())); z[J[r]] = V[:, e < th]; Z = np.hstack([Z, z])
    report('(a) local pencil over the year, below %.2g' % th, Z, (c0 + 1) * (2 + (2 * c0 + 1) / th))
Q = np.zeros((k, s + c)); [Q.__setitem__((slice(i * T, (i + 1) * T), i), 1.) for i in range(s)]; Q[nl:, s:] = np.eye(c)                          # patterns constant in time
osc = np.zeros((k, s + c)); [osc.__setitem__((slice(i * T, (i + 1) * T), i), np.cos(np.pi * np.arange(T)) / 2) for i in range(s)]; osc[nl:, s:] = np.eye(c)
def expand(r, V, chains=True):
    out = []
    for v in V.T:
        if chains:
            for t in range(T): z = np.zeros(vis); z[r * k + np.arange(s) * T + t] = v[:s]; out.append(z)
        z = np.zeros(vis); z[r * k + nl:(r + 1) * k] = v[s:]; out.append(z)
    return np.array(out).T.reshape(vis, -1)
def clean(Z): U, sv, _ = np.linalg.svd(Z / np.maximum(1e-300, np.linalg.norm(Z, axis=0)), full_matrices=False); return U[:, sv > 1e-8]
for th in (.3, .1, .03):
    Z = np.hstack([expand(r, (lambda e, V: V[:, e < th])(*sl.eigh(osc.T @ loc[r] @ osc, osc.T @ S[np.ix_(J[r], J[r])] @ osc))) for r in range(R)])
    if Z.shape[1]: report('(b) small pencil of the steps summed, below %.2g, a chain each' % th, clean(Z))
one = np.zeros((s + c, 1)); one[:s] = 1; report('one label per region, levels only (as now)', clean(np.hstack([expand(r, one) for r in range(R)])))
one = np.ones((s + c, 1)); report('one label per region, levels and capacities', clean(np.hstack([expand(r, one) for r in range(R)])))
