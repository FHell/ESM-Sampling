"""theory/31 par. 31.16: one step of a store. Pair (x, x') with density alpha(x) beta(x') exp(-c d) on |d| <= 1, d = x' - x, alpha and beta log-concave on [0, E].
Maximal correlation rho (second singular value of the joint law) against s^2 / min(sd x, sd x')^2, 1/s^2 = 1/(1 - E d)^2 + 1/(1 + E d)^2. Smallest ratio (1 - rho^2) / min(1, s^2 / sd^2) over random cases and by hill climbing; and step (a) of the proof.
  python -I theory/scripts/check_clock_step.py [seconds=35] [seed=1]"""
import sys
import time
import numpy as np

opt = dict(a.split("=") for a in sys.argv[1:]); sec = float(opt.get("seconds", 35)); rng = np.random.default_rng(int(opt.get("seed", 1)))


def concave(q, x, E):
    """log-concave function: minimum of lines, q = rows (position, slope left, slope right) of tents, plus a slope"""
    return -sum(np.where(x < p * E, a * (p * E - x), b * (x - p * E)) for p, a, b in zip(q[:3], np.abs(q[3:6]), np.abs(q[6:9]))) + q[9] * (x - E / 2)


def ratio(q, E, n=220):
    m = max(int(np.ceil(n / E)), 6); h = 1 / m; k = int(round(E / h)) + 1; x = np.arange(k) * h
    la, lb, c = concave(q[:10], x, E), concave(q[10:20], x, E), q[20]; d = x[None, :] - x[:, None]; L = la[:, None] + lb[None, :] - c * d; on = np.abs(d) <= 1 + 1e-9; L = np.where(on, L, -np.inf); L -= L.max()
    J = np.exp(L); J[np.abs(np.abs(d) - 1) < 1e-9] *= 0.5; J[[0, -1]] *= 0.5; J[:, [0, -1]] *= 0.5; J /= J.sum(); a, b = J.sum(1), J.sum(0); i, j = a > 1e-13, b > 1e-13
    B = J[np.ix_(i, j)] / np.sqrt(a[i][:, None] * b[j][None, :]); rho = np.append(np.linalg.svd(B, compute_uv=False), 0.0)[1]; dm = (J * d).sum(); s2 = 1 / (1 / (1 - dm) ** 2 + 1 / (1 + dm) ** 2)
    v = min(a @ x ** 2 - (a @ x) ** 2, b @ x ** 2 - (b @ x) ** 2); steep = max(1 / max(1 - dm, 1e-9), 1 / max(1 + dm, 1e-9)) * h
    # step (a) of the proof: mean rooms of the change given x' = y against min(s, w(y)), w = smaller tail / density
    ok = b > 1e-11; up = ((J * (1 - d)).sum(0) / np.maximum(b, 1e-300))[ok]; lo = ((J * (1 + d)).sum(0) / np.maximum(b, 1e-300))[ok]; F = np.cumsum(b) - 0.5 * b; w = (np.minimum(F, 1 - F) / np.maximum(b, 1e-300) * h)[ok]
    loc = (np.minimum(up, lo) / np.minimum(np.sqrt(s2), w))[w > 3 * h].min(initial=9.0)
    return (1 - rho ** 2) / min(1, s2 / v), rho, s2, v, steep, loc


def new(E): return np.concatenate([rng.uniform(0, 1, 3), rng.exponential(1, 6) * rng.choice([0, 0.1, 1, 5], 6), rng.normal(0, 2, 1), rng.uniform(0, 1, 3), rng.exponential(1, 6) * rng.choice([0, 0.1, 1, 5], 6), rng.normal(0, 2, 1), rng.normal(0, 3, 1)])


low = 9.0
for E in (1.0, 3.0, 8.0, 20.0):
    best = (9e9,); cnt = 0; t1 = time.time()
    while time.time() - t1 < sec / 4:
        if cnt % 60 < 20: q = new(E)
        else: q = best[1].copy(); i = rng.integers(0, 21); q[i] = np.clip(q[i] + rng.normal() * 0.2, 0, 1) if i % 10 < 3 and i < 20 else q[i] * np.exp(rng.normal() * 0.6) + rng.normal() * 0.05
        r = ratio(q, E); cnt += 1
        if r[4] < 0.35: low = min(low, r[5])
        if r[4] < 0.35 and r[0] < best[0]: best = (r[0], q, r)  # steepness resolved by the grid
    print(f"E {E:5.1f}: {cnt} cases, smallest ratio {best[0]:.3f}  (rho {best[2][1]:.4f}, s^2 {best[2][2]:.3f}, sd^2 {best[2][3]:.3f}, c {best[1][20]:.2f})", flush=True)
print(f"step (a): smallest local room of the change / min(s, w(y)) {low:.3f} (proved: at least 0.066)")
