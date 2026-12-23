"""What the slow part of the export contrast is made of, in the proxy of certificate.py: the modes with rate < 0.02 per sweep under N whole-grid
pairs, their share of the variance of the export and their weight on gas, line and link features. Arguments as certificate.py."""
import sys; from certificate import *
rng = np.random.default_rng(0); S = np.zeros(4); V = 0
for c in range(4):
    for t in np.linspace(0, T - 1, 12).astype(int):
        wy, wf, wu = widths(c, t); keep = isgas[node_of]; Q = np.zeros((N + L + U, Kc)); Q[node_of, np.arange(Kc)] = 1 / wy[node_of]
        Q[N:N + L] = Df / wf[:, None]; Q[N + L:] = Du / wu[:, None]; B = Q[:, keep]; B = B - B.mean(1, keepdims=True)
        u, s, _ = np.linalg.svd(B, full_matrices=False); u = u[:, s > 1e-9 * s[0]]; ops, a = operators(c, t)
        w, E = np.linalg.eigh(N * ops["G"]); q = (E.T @ a)**2; X = u @ E; m = w < 0.02; V += q.sum()
        S += np.r_[q[m].sum(), [(q[m] * (X[sl][:, m]**2).sum(0)).sum() for sl in (slice(0, N), slice(N, N + L), slice(N + L, None))]]
print(f"{sys.argv[1]}: modes slower than 50 sweeps hold {S[0] / V:.2f} of the export variance; their weight on gas / lines / links: "
      + " / ".join(f"{x / S[0]:.2f}" for x in S[1:]))
