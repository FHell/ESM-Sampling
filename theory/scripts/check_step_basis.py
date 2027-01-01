# theory/43 §43.5 (f), Lemma 178: one step solved through a basis of its loosest flows. v = u + Phi K, A u = -A Phi K, cost sum h u^2 / 2, inflow of the levels d = C v.
# Checks Q, B and the capacities' own curvature against elimination in 60 digits, weights over 12 decades; and the bound Q >= C_N H_N^-1 C_N' / (1 + |D|^2).     python3 -I theory/scripts/check_step_basis.py   (1 s)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import decimal
import numpy as np
decimal.getcontext().prec = 60; De = decimal.Decimal
def exact(M, b):
    M = [[De(float(x)) for x in r] for r in M]; b = [[De(float(x)) for x in r] for r in b]; k = len(M)
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(M[r][c])); M[c], M[p] = M[p], M[c]; b[c], b[p] = b[p], b[c]
        for r in range(c + 1, k):
            f = M[r][c] / M[c][c]
            if f: M[r] = [x - f * y for x, y in zip(M[r], M[c])]; b[r] = [x - f * y for x, y in zip(b[r], b[c])]
    x = [None] * k
    for c in range(k - 1, -1, -1): x[c] = [(b[c][q] - sum(M[c][r] * x[r][q] for r in range(c + 1, k))) / M[c][c] for q in range(len(b[0]))]
    return np.array([[float(v) for v in r] for r in x])
m, M, nl = 8, 30, 5                               # balances, flows, levels
for seed in range(1, 5):
    rng = np.random.default_rng(seed); A = rng.choice([-1, 0, 0, 1, 0.7], (m, M)).astype(float); A[:, :m] += 2 * np.eye(m); C = rng.choice([-1, 0, 0, 1], (nl, M)).astype(float)
    h = 10 ** rng.uniform(-6, 6, M); Phi = np.diag(rng.random(M)); L = list(range(m)); swaps = 0
    while True:                                   # swap as long as a swap enlarges the volume of A_L H_L^-1/2
        N = [j for j in range(M) if j not in L]; AL = np.linalg.inv(A[:, L]); S = AL @ A[:, N]; D = np.sqrt(h[L])[:, None] * S / np.sqrt(h[N]); i, j = np.unravel_index(np.abs(D).argmax(), D.shape)
        if abs(D[i, j]) <= 1 + 1e-9: break
        L[i] = N[j]; swaps += 1
    G = AL @ A @ Phi; CN = C[:, N] - C[:, L] @ S; R = np.linalg.cholesky(np.eye(m) + D @ D.T); ZK = np.linalg.solve(R, np.sqrt(h[L])[:, None] * G); ZC = np.linalg.solve(R, D / np.sqrt(h[N]) @ CN.T)
    P = CN / h[N] @ CN.T; Q = P - ZC.T @ ZC; B = C @ Phi - C[:, L] @ G - ZC.T @ ZK; own = ZK.T @ ZK
    KKT = np.block([[np.diag(h), A.T], [A, np.zeros((m, m))]]); u = exact(KKT, np.vstack([C.T, np.zeros((m, nl))]))[:M]; w = exact(KKT, np.vstack([np.zeros((M, M)), -A @ Phi]))[:M]
    Qr = C @ u; Br = C @ Phi + C @ w; ownr = w.T @ (h[:, None] * w); q = np.sqrt(np.diag(Qr)); Lp = np.linalg.cholesky(P); nD = np.linalg.norm(D, 2) ** 2
    print(f"{swaps} swaps, largest entry of D {abs(D).max():.2f}, |D|^2 {nD:.2f} | error of Q {np.abs((Q - Qr) / np.outer(q, q)).max():.0e}, B {np.abs(B - Br).max():.0e}, own curvature {np.abs(own - ownr).max() / np.abs(ownr).max():.0e} | "
          f"smallest Q against C_N H_N^-1 C_N' {np.linalg.eigvalsh(np.linalg.solve(Lp, np.linalg.solve(Lp, Qr).T))[0]:.3f}, bound {1 / (1 + nD):.3f}")
