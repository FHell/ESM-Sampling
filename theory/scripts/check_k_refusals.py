# 33 par. 33.18: which k is best when refusals turn the motion back? One slow direction x and what the limits' variables say of it, z, as a Gaussian pair with correlation c, 1 - c^2 = 1 / (1 + s J), J = 0.93 k (22 Theorem 16).
# A round: z reflected given x, then x given z, both with weight a; the second is refused with probability q, independent of the state (an assumption). Then the means obey a 2 x 2 matrix, and the integrated correlation time follows exactly.
#   python -I theory/scripts/check_k_refusals.py          (1 second)
import numpy as np
def tau(c, a, q):
    # rows: x', z' in terms of (x, z)
    zr = np.array([(1 + a) * c, -a]); acc = (1 + a) * c * zr + np.array([-a, 0.0]); M = np.array([(1 - q) * acc + q * np.array([1.0, 0.0]), zr])
    S = np.linalg.solve(np.eye(2) - M, M) @ np.array([1.0, c]); return 1 + 2 * S[0], max(abs(np.linalg.eigvals(M)))
def ref(k, A): return 1 - np.exp(-A * np.sqrt(k) * np.exp(-k / 2))
# check of tau against a simulated chain
rng = np.random.default_rng(1); a, q, c = 0.85, 0.1, np.sqrt(1 - 1 / 200); n = 400000; x = np.zeros((n, 64)); X = rng.standard_normal(64); Z = c * X + np.sqrt(1 - c * c) * rng.standard_normal(64); s = np.sqrt((1 - a * a) * (1 - c * c))
for i in range(n // 100):
    Z = (1 + a) * c * X - a * Z + s * rng.standard_normal(64); Y = (1 + a) * c * Z - a * X + s * rng.standard_normal(64); X = np.where(rng.random(64) < q, X, Y); x[i] = X
y = x[: n // 100]; b = y[1000:].mean(0); print("check: tau %.1f, from 64 simulated chains of 3000 rounds %.1f" % (tau(c, a, q)[0], 3000 * b.var()))
for name, m0, k0 in (("3 h, 95.8 million limits", 0.25 * 95.8e6, 43), ("hourly, 287 million", 0.25 * 287e6, 45)):
    print(name)
    for extra in (0.0, 0.02):
        for target in (10.0, 30.0, 100.0):            # correlation time at k0 with the refusals there
            f = lambda sJ: tau(np.sqrt(1 - 1 / (1 + sJ * 0.93 * k0)), 0.85, 1 - (1 - ref(k0, m0)) * (1 - extra))[0]
            lo, hi = 1e-4, 1e4
            for _ in range(200): mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
            row = []
            for k in (k0 - 4, k0 - 2, k0, k0 + 2, k0 + 4, k0 + 6, k0 + 9):
                r = 1 - (1 - ref(k, m0)) * (1 - extra); row.append("%d: %.3f %5.1f" % (k, r, tau(np.sqrt(1 - 1 / (1 + lo * 0.93 * k)), 0.85, r)[0]))
            print("  other refusals %.2f | k: refused, tau |  " % extra + "  ".join(row))
