"""theory/20, Theorem 14: in the metric of the round's matrix M the curvature changes by at most (max|g'''|)/sqrt(k) per unit length in the FROBENIUS norm, for any number of limits.
Random polytopes; worst of many directions, optimised by a few power steps.   python -I theory/scripts/check_trajectory.py"""
import numpy as np
rng = np.random.default_rng(0)
for n, m, kind in ((5, 40, "dense"), (40, 80, "dense"), (40, 2000, "dense"), (200, 400, "chain"), (200, 1000, "copies")):
    A = rng.normal(size=(m, n)) if kind == "dense" else np.zeros((m, n)); i = np.arange(n)
    if kind == "chain": A[i, i] = 1; A[n + i, i] = 1; A[n + i, (i + 1) % n] = -1
    if kind == "copies": A[:, 0] = 1; A[i, i] = 1
    for k in (8, 32):
        v = 10**rng.uniform(-2, 2, m); W = np.sqrt(k) * A / v[:, None]; M = W.T @ W; W = np.linalg.solve(np.linalg.cholesky(M), W.T)     # columns sqrt(k) M^-1/2 a / v, W W' = 1
        P = (W.T @ W)**2; worst = 0; s = rng.uniform(.8, 1.2, m); g3 = 2 / s**3
        for _ in range(20):
            h = rng.normal(size=n)
            for _ in range(15): h /= np.linalg.norm(h); x = g3 * (W.T @ h); h = W @ (g3 * (P @ x))
            h /= np.linalg.norm(h); x = g3 * (W.T @ h); worst = max(worst, (x @ P @ x)**.5 / k**.5)
        print(f"{kind:6s} n {n:3d}, m {m:4d}, k {k:2d}: largest change {worst:.3f}, bound {g3.max() / k**.5:.3f}")
