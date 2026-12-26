"""theory/18 Prop. 61: groups of stores as blocks, one coarse vector per group and price: exact when the groups meet only through these prices; one vector per price across the groups is not.
  python -I theory/scripts/check_group_vectors.py"""
import numpy as np
rng = np.random.default_rng(0); T, K, p, n = 12, 4, 2, 24; grp = np.arange(n) % K; price = rng.integers(0, p, n)
def system(eps):
    F = []; U = (price[:, None] == np.arange(p)[None]).astype(float)
    for t in range(T):
        d = 10 ** rng.uniform(-4, 1, n); B = rng.normal(size=(p, p)); A = U @ (B @ B.T + np.eye(p)) @ U.T + np.diag(d); H = rng.normal(size=(n, n)); H = eps * (H + H.T) / 2 / np.linalg.norm((H + H.T) / 2, 2); r = np.linalg.cholesky(A); F.append((A, r @ H @ r.T))
    D = np.eye(T) - np.roll(np.eye(T), 1, 1); lam = 10 ** rng.uniform(-4, 1, (T, n)); big = lambda i: sum(np.kron(np.outer(D[t], D[t]), F[t][i]) for t in range(T)); return big(0) + np.diag(lam.ravel()), big(1), U, D
def values(S, Z, M=None):
    g = np.tile(grp, T); M = np.where(g[:, None] == g[None], S, 0) if M is None else M; L = np.linalg.cholesky(M); Q, _ = np.linalg.qr(Z); N = np.linalg.svd(Q.T, full_matrices=True)[2][Q.shape[1]:].T      # r with Z'r = 0
    A = N.T @ np.linalg.solve(M, N); B = N.T @ np.linalg.solve(S, N); C = np.linalg.cholesky(B); w = np.linalg.eigvalsh(np.linalg.solve(C, np.linalg.solve(C, A).T)); return w[0], w[-1]
for eps in (0, .1):
    S1, E, U, D = system(eps); S = S1 + E; g = np.tile(grp, T); M1 = np.where(g[:, None] == g[None], S1, 0); ask = np.concatenate([np.kron(D.T, U * (grp == k)[:, None]) for k in range(K)], 1)      # what a price of step t asks of the levels of group k
    Zx = np.linalg.solve(M1, ask); Zx = Zx @ np.linalg.svd(Zx, full_matrices=False)[2][:np.linalg.matrix_rank(Zx)].T; dg = 1 / np.diag(S); loc = np.concatenate([np.kron(np.eye(T), U * (grp == k)[:, None]) for k in range(K)], 1) * dg[:, None]; zon = np.kron(np.eye(T), U) * dg[:, None]
    z0 = np.zeros((n * T, 1)); z0[0] = 1e-9
    print(f"error {eps}: groups alone %.4f %.2f | one vector per price %.4f %.2f | per group and price, 1/diagonal %.4f %.2f | per group and price, group's own answer %.4f %.2f, the same with the groups of S1 %.4f %.2f" % (*values(S, z0 + 1e-12 * rng.normal(size=z0.shape)), *values(S, zon), *values(S, loc), *values(S, Zx), *values(S, Zx, M1)))
