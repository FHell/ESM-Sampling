# 33 par. 33.19: with few refusals, which alpha? Same model as check_k_refusals.py (one slow direction, exact 2 x 2 matrix of the means). For directions of several speeds: integrated correlation time, and rounds until the mean has relaxed by 1/e (from the largest eigenvalue).
#   python -I theory/scripts/check_alpha_refusals.py          (1 second)
import numpy as np
def tau(c, a, q):
    zr = np.array([(1 + a) * c, -a]); acc = (1 + a) * c * zr + np.array([-a, 0.0]); M = np.array([(1 - q) * acc + q * np.array([1.0, 0.0]), zr])
    S = np.linalg.solve(np.eye(2) - M, M) @ np.array([1.0, c]); return 1 + 2 * S[0], -1 / np.log(max(abs(np.linalg.eigvals(M))))
def solve(target, a, q):
    lo, hi = 1e-5, 1e5                       # s J, larger: slower
    for _ in range(200): mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if tau(np.sqrt(1 - 1 / (1 + mid)), a, q)[0] < target else (lo, mid)
    return lo
A = 0.22 * 1.0e7; ref = lambda k, extra: 1 - np.exp(-A * np.sqrt(k) * np.exp(-k / 2)) * (1 - extra); q0, q1 = ref(38, 0.025), ref(42, 0.01)
print("H93 against the model, k 38 -> 42 at 40 nodes hourly, refused %.3f -> %.3f:" % (q0, q1), "  ".join("tau %d: %.3f" % (t, tau(np.sqrt(1 - 1 / (1 + solve(t, 0.85, q0) * 42 / 38)), 0.85, q1)[0] / t) for t in (8, 15, 25, 60)))
for q in (0.02, 0.03):
    print("refused %.2f; per direction: tau, rounds to relax by 1/e" % q)
    for t in (3, 8, 15, 21, 40, 100):
        c = np.sqrt(1 - 1 / (1 + solve(t, 0.85, q))); print("  tau at 0.85 = %3d | " % t + "  ".join("%.2f: %5.1f %5.1f" % (a, *tau(c, a, q)) for a in (0.7, 0.8, 0.85, 0.9, 0.93, 0.96)))
