"""One store, prices given, density without a factor at the limits (theory/21): upper bound K for the constant C in  Var f <= C E sum_a (change of u_a)^2-form.

Levels e_0..e_T in [0,E], |e_{s+1}-e_s| <= 1, density exp(-sum p_s (e_{s+1}-e_s)). A vector field V along the path with div V = f is built forwards in time
(V_{s+1} = a_s V_s + psi_{s+1}); K is the smallest number with  E V'GV <= K Var f  for ALL functions f of the whole path (dynamic programming, no sampling).
  python -I theory/scripts/check_store_bound.py E T CELLS PRICES THETA [WEIGHT] [SEED]    CELLS per unit; PRICES flat|random|day|step|rare (day cycle, one step without price); THETA their size;
                                                                            WEIGHT of the level limits of every step in G (default 0: only those of the first step)
"""
import sys, numpy as np

def problem(E, T, c, prices, theta, seed=1):
    n = int(round(E * c)); d = 1 / c; rng = np.random.default_rng(seed)
    p = {"flat": np.zeros(T), "random": theta * rng.normal(size=T), "day": theta * np.cos(np.pi * np.arange(T)), "step": theta * np.sign(np.sin(2 * np.pi * np.arange(T) / 20)), "rare": np.where(np.arange(T) == T // 8, 0, theta * np.cos(np.pi * (np.arange(T) + (np.arange(T) <= T // 8))))}[prices]
    logh = np.zeros((T + 1, n + 1)); J = np.arange(-c, c + 1)
    for s in range(T - 1, -1, -1):
        for j in range(n + 1):
            i = np.arange(max(0, j - c), min(n, j + c) + 1); w = np.full(len(i), d); w[[0, -1]] /= 2; z = -p[s] * (i - j) * d + logh[s + 1, i]; m = z.max(); logh[s, j] = m + np.log((w * np.exp(z - m)).sum())
    return n, d, p, logh

def flux(qc, q, d):
    """psi = B phi at the edges: (1/q) int_lo^x phi q = -(1/q) int_x^hi phi q for phi of mean 0; the side with less mass is used, and phi = P y / sqrt(mass), P orthonormal, mean 0"""
    m = qc * d; Q, R = np.r_[0, np.cumsum(m)], np.r_[np.cumsum(m[::-1])[::-1], 0]; k = len(m); low = np.tril(np.ones((k + 1, k)), -1); B = np.where((Q <= R)[:, None], low, low - 1.) * np.sqrt(m) / q[:, None]
    r = np.sqrt(m / m.sum()); v = r.copy(); v[0] += 1 if r[0] >= 0 else -1; P = (np.eye(k) - 2 * np.outer(v, v) / (v @ v))[:, 1:]; return Q, R, B @ P

def steps(n, d, c, p, logh, level):
    """for every s and start level j: arrays of the conditional law of the next level"""
    out = []
    for s in range(len(p)):
        row = []
        for j in range(n + 1):
            lo, hi = max(0, j - c), min(n, j + c); i = np.arange(lo, hi + 1); z = -p[s] * (i - j) * d + logh[s + 1, i]; k = np.exp(z - z.max()); kc = (k[1:] + k[:-1]) / 2; N = kc.sum() * d; q, qc = k / N, kc / N
            Q, R, B = flux(qc, q, d); dn, up = float(j - c > 0) + .5 * (j == c), float(j + c < n) + .5 * (j + c == n); a = (dn * q[0] * R + up * q[-1] * Q) / q
            u = np.minimum(i - (j - c), (j + c) - i) * d; w = q * d; w[[0, -1]] /= 2; iu2 = np.where(u > 0, 1 / np.maximum(u, 1e-9)**2, 0.);
            x = i * d; lv = np.where((x > 0) & (x < n * d), 1 / np.maximum(x, 1e-9)**2 + 1 / np.maximum(n * d - x, 1e-9)**2, 0.) * level
            row.append((lo, hi, w, a, iu2, B, lv))
        out.append(row)
    return out

def finite(K, st, n, d, logh):
    lam = np.zeros(n + 1)
    for s in range(len(st) - 1, -1, -1):
        new = np.empty(n + 1)
        for j, (lo, hi, w, a, iu2, B, lv) in enumerate(st[s]):
            L = lam[lo:hi + 1] + lv; b = 1 - a
            H = K * np.eye(B.shape[1]) - B.T @ ((w * (iu2 + L))[:, None] * B); g = B.T @ (w * (L * a - iu2 * b))
            try: c = np.linalg.cholesky(H)
            except np.linalg.LinAlgError: return False
            v = np.linalg.solve(c, g); new[j] = (w * (iu2 * b * b + L * a * a)).sum() + v @ v
        lam = new
    k = np.exp(logh[0] - logh[0].max()); kc = (k[1:] + k[:-1]) / 2; q, qc = k / (kc.sum() * d), kc / (kc.sum() * d); x = np.arange(n + 1) * d; u = np.minimum(x, n * d - x); w = q * d; w[[0, -1]] /= 2
    _, _, B = flux(qc, q, d); H = K * np.eye(n - 1) - B.T @ ((w * (np.where(u > 0, 1 / np.maximum(u, 1e-9)**2, 0) + lam))[:, None] * B)
    return np.linalg.eigvalsh(H)[0] > 0

def bound(E, T, c, prices="flat", theta=0., level=0., seed=1):
    n, d, p, logh = problem(E, T, c, prices, theta, seed); st = steps(n, d, c, p, logh, level); lo, hi = 1., 2.
    while not finite(hi, st, n, d, logh):
        lo, hi = hi, 2 * hi
        if hi > 1e6: return np.inf
    while hi / lo > 1.03:
        mid = (lo * hi)**.5
        if finite(mid, st, n, d, logh): hi = mid
        else: lo = mid
    return hi

if __name__ == "__main__":
    E, T, c, prices, theta = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]); level = float(sys.argv[6]) if len(sys.argv) > 6 else 0.; seed = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    print(f"E {E:g}, T {T}, {c} cells, prices {prices} {theta:g}{f', level limits with weight {level:g}' if level else ''}: K = {bound(E, T, c, prices, theta, level, seed):.1f}", flush=True)
