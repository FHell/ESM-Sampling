"""28 §28.7: what is left above when one label per block is projected. Toy: one pool, J blocks of m stores, T steps (cyclic); S = sum over stores of level limits (Lam) + power limits (W) on the changes + sigma_t (net change)^2.
Stores follow a common price with own thresholds, so they stand at limits for hours and are free at different steps; weights 1/room^2. Compared at equal S: blocks alone; projected coarse spaces of different shapes; pool stiffness raised in the blocks.
caps > 0: each block also has caps capacities; each adds to the net change in the steps where its units are at their limit (common weather, own noise).
Usage: check_label_shape.py [J m T seed stiff caps]"""
import sys, numpy as np
from scipy.linalg import cholesky, solve_triangular, eigh, block_diag
a = [float(z) for z in sys.argv[1:]] + [12, 6, 48, 0, 30, 0][len(sys.argv) - 1:]; J, m, T, seed = map(int, a[:4]); stiff = a[4]; caps = int(a[5]); rng = np.random.default_rng(seed); N = J * m; n = N * T; D = np.roll(np.eye(T), 1, 1) - np.eye(T)
def path(p):                                                                    # charge below a low price, discharge above a high one, at a power that depends on the store; two rounds of the year for a cyclic level
    size = np.exp(rng.uniform(np.log(1.5), np.log(20))); lo, hi = np.quantile(p, [rng.uniform(.15, .45), rng.uniform(.55, .85)]); e = .5 * size; E = np.zeros(T)
    for r in range(3):
        for t in range(T): E[t] = e; c = (p[t] < lo) - 1. * (p[t] > hi) + .1 * rng.normal(); e = np.clip(e + np.clip(c, -1, 1) * (1 - np.exp(rng.uniform(-6, 0))), size * 1e-3, size * (1 - 1e-3))
    return E, size
p = np.sin(2 * np.pi * np.arange(T) / 24) + .5 * np.sin(2 * np.pi * np.arange(T) / T + 1) + .5 * rng.normal(size=T); Lam = np.zeros((N, T)); W = np.zeros((N, T))
for i in range(N):
    E, s = path(p); c = np.clip(np.roll(E, -1) - E, -.999, .999); cap = np.exp(rng.uniform(-1, 1)); Lam[i] = (1 / E**2 + 1 / (s - E)**2) / cap**2; W[i] = (1 / (1 - c)**2 + 1 / (1 + c)**2) / cap**2
sig = stiff * np.median(W) / N * np.exp(rng.normal(size=T)); G = np.tile(np.eye(T), (N, 1)); own = [np.diag(Lam[i]) + D.T @ (W[i][:, None] * D) for i in range(N)]; pool = D.T @ (sig[:, None] * D)
lev = N * T; n = lev + J * caps; A = np.zeros((T, n)); A[:, :lev] = np.tile(D, (1, N)); S = np.zeros((n, n)); S[:lev, :lev] = block_diag(*own)      # A: net change per step
if caps: weather = np.convolve(rng.normal(size=T + 8), np.ones(9) / 3, 'valid'); A[:, lev:] = np.maximum(0, weather[:, None] * rng.choice([1, -1], J * caps) + .7 * rng.normal(size=(T, J * caps))); S[range(lev, n), range(lev, n)] = 1e-4 * np.median(W) * T * np.exp(rng.normal(size=J * caps))
S += A.T @ (sig[:, None] * A); idx = [np.r_[j * m * T:(j + 1) * m * T, lev + j * caps:lev + (j + 1) * caps] for j in range(J)]; b = np.linalg.cholesky(S) @ rng.normal(size=n)
def blocks(g=1.):                                                               # lower factors of the blocks, pool stiffness times g
    C = np.zeros((n, n)); [C.__setitem__(np.ix_(q, q), cholesky(S[np.ix_(q, q)] + (g - 1) * A[:, q].T @ (sig[:, None] * A[:, q]), lower=True)) for q in idx]; return C
Fii = W + sig; z = 1 / (Fii + np.roll(Fii, 1, 1) + Lam); ratio = np.log(Lam).mean(1) - np.log(W).mean(1)
def labels(group): k = group.max() + 1; Z = np.zeros((n, k * T)); [Z.__setitem__((i * T + t, group[i] * T + t), z[i, t]) for i in range(N) for t in range(T)]; return Z
def by(key, parts): g = np.zeros(N, int); [g.__setitem__(j * m + np.argsort(key[j * m:(j + 1) * m]), j * parts + np.arange(m) * parts // m) for j in range(J)]; return g
def answers(h=None):                                                            # block answers to a price at one step, all of them or cut off h steps away
    Z = np.zeros((n, J * T)); far = np.abs((np.arange(T)[:, None] - np.arange(T)[None] + T // 2) % T - T // 2)
    for j, q in enumerate(idx):
        X = np.linalg.solve(S[np.ix_(q, q)], A[:, q].T); X = X if h is None else X * np.r_[np.tile(far <= h, (m, 1)), np.ones((caps, T), bool)]; Z[np.ix_(q, np.arange(j * T, (j + 1) * T))] = X
    return Z
def report(name, Z=None, g=1.):
    C = blocks(g); P = np.concatenate(idx); C = C[np.ix_(P, P)]; Y = solve_triangular(C, S[np.ix_(P, P)], lower=True); Y = solve_triangular(C, Y.T, lower=True); r = solve_triangular(C, b[P], lower=True); k = 0
    if Z is not None: U = C.T @ Z[P]; U /= np.linalg.norm(U, axis=0); U, s, _ = np.linalg.svd(U, full_matrices=False); U = U[:, s > 1e-9]; k = U.shape[1]; V = Y @ U; M = cholesky(U.T @ V, lower=True); V = solve_triangular(M, V.T, lower=True); r = r - V.T @ solve_triangular(M, U.T @ r, lower=True); Y = Y - V.T @ V
    e = np.linalg.eigvalsh(Y)[k:]; x = np.zeros(n); d = r.copy(); R = r.copy(); rr = R @ R; gain = []
    for i in range(1200):
        q = Y @ d; al = rr / (d @ q); gain.append(al * rr); R -= al * q; new = R @ R; d = R + new / rr * d; rr = new
        if gain[-1] < 1e-16 * sum(gain): break
    left = np.cumsum(gain[::-1])[::-1]; it = [int(np.argmax(np.r_[left, 0] < q**2 * left[0])) for q in (1e-2, 1e-3)]
    print('%-52s %5d vectors | %.1e to %5.2f, above 3: %4d | iterations to 1e-2 %3d, 1e-3 %3d' % (name, k, e[0], e[-1], (e > 3).sum(), *it), flush=True)
print('J=%d m=%d T=%d stiff=%g caps=%d, n=%d' % (J, m, T, stiff, caps, n)); one = np.repeat(np.arange(J), m)
def caps_too(Z): return np.c_[Z, np.eye(n)[:, lev:]]
def block_caps(Z): X = np.zeros((n, J)); [X.__setitem__((slice(lev + j * caps, lev + (j + 1) * caps), j), 1 / np.sqrt(np.diag(S)[lev + j * caps:lev + (j + 1) * caps])) for j in range(J)]; return np.c_[Z, X]
report('blocks alone'); report('one label per block', labels(one))
if caps: report('one label per block, one vector for its capacities', block_caps(labels(one))); report('one label per block, all capacities', caps_too(labels(one))); report('all capacities, no labels', np.eye(n)[:, lev:])
report('two labels per block, by place in the list', labels(by(rng.random(N), 2))); report('two labels per block, by ratio level/power limits', labels(by(ratio, 2)))
report("the block's true answer to a price", answers()); report('the same cut off after 3 steps', answers(3)); report('one label per block, pool x J', labels(one), J)
if not caps: report('three labels per block, by ratio', labels(by(ratio, 3))); [report('true answer cut off after %d steps' % h, answers(h)) for h in (1, 6)]; report('pool stiffness x J in the blocks', None, J); report('one label per block, pool x 3', labels(one), 3.)
