"""31 §31.33, Prop. 88: a store that leaves its limit at full power. Field V = -y sum_j sigma_j d/dx_j around a near level b (y its room): sigma = product over the changes passed of (1 - p_i), p_i = min(1, (r_i / K y)^gamma),
r_i the smaller room of a change; gamma = ln k, K = 4 e ln k, k = 2 E + 1. At random states of the set S' (all passed changes lead away from b, passed levels at least 1/4 from the other limit, y <= 1 / 2K):
divergence against its formula and against -1 -+ 1/2; what must not fall along V (slack of the other levels, 1 - sigma, the weight of Lemma 71); the price tau_bb M(v,v) against 2. Usage: check_full_power.py [seed]   (5 s; seeds side by side)"""
import sys, numpy as np
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); th = lambda u: 1 / (u * (1 + u**3)); W = np.full(7, -np.inf); used = 0; longest = 0
def sigma(x, b, K, g):
    T = len(x); y = x[b]; s = np.zeros(T); s[b] = 1.; dv = 0.
    for d in (1, -1):
        q = 1.; j = b
        while 0 <= j + d < T and q > 0:
            c = x[j + d] - x[j]; r = 1 - abs(c); rho = r / (K * y); p = min(1., rho**g); dv += q * (g * rho**(g - 1) if rho < 1 else 0.) / K * (-1 if c > 0 else 1) * 1.; q *= 1 - p; j += d; s[j] = q      # c rises by y p q when the levels between fall
    return s, dv
for it in range(1500):
    E = np.exp(rng.uniform(np.log(4), np.log(60))); k = 2 * E + 1; g = np.log(k); K = 4 * np.e * g; y = np.exp(rng.uniform(-9, 0)) / (2 * K); mode = rng.integers(3)
    def side():
        n = int(rng.integers(0, int(E) + 1)); c = []; h = y
        top = np.exp(rng.uniform(-2, .0))
        for i in range(n + 3):
            r = {0: rng.uniform(0, 1) * K * y * top, 1: K * y * np.exp(-1 / g * rng.uniform(0, 2 * np.log(k))), 2: K * y * k**(-1 / g) * top * (1 + .01 * rng.normal())}[int(mode)] if i < n else rng.uniform(.3, 1)
            step = 1 - min(abs(r), 1.); step = step if i < n or h + step < E - .3 else -step
            if not 1e-3 < h + step < E - 1e-3: break
            h += step; c.append(h)
        return c
    L, R = side(), side(); x = np.array(L[::-1] + [y] + R); b = len(L); T = len(x); s, dv = sigma(x, b, K, g); passed = (s > 0) & (np.arange(T) != b)
    if (passed & ((x < y + np.abs(np.arange(T) - b) / 2) | (E - x < .25))).any() or passed.all(): continue
    used += 1; longest = max(longest, passed.sum())
    def V(x): return -x[b] * sigma(x, b, K, g)[0]
    h = 1e-7 * y; div = sum((V(x + h * e)[j] - V(x - h * e)[j]) / (2 * h) for j, e in enumerate(np.eye(T)) if s[j] > 0 or (j > 0 and s[j - 1] > 0) or (j < T - 1 and s[j + 1] > 0)); v = V(x); t = 1e-6; x2 = x + t * v; s2 = sigma(x2, b, K, g)[0]
    D = np.diff(np.eye(T), axis=0); c = D @ x; M = (D.T * (1 / (1 - c) + 1 / (1 + c))) @ D + np.diag(th(x) + th(E - x)); price = np.linalg.inv(M)[b, b] * (s @ M @ s)
    into = lambda x: min(1., ((1 - abs(x[b] - x[b - 1])) / x[b])**2) if b > 0 else 1.
    W = np.maximum(W, [abs(div - (-1 + dv)), abs(dv), price, (s2 - s).max() / t, -(v - v[b])[passed].min() / y if passed.any() else -1, -(into(x2) - into(x)) / t, -(1 - abs(np.diff(x2))).min()])
print('%d states, up to %d levels passed: |div V - formula| %.1e | its deviation from -1: %.3f (<= 0.5) | price %.3f (<= 2)' % (used, longest, *W[:3])); print('along V: sigma rises by at most %.1e, slack of other levels falls by at most %.1e, weight falls by %.1e (all must be <= 0)' % tuple(W[3:6]))
