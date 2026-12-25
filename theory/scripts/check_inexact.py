"""theory/31 par. 31.14: Gaussian step with an inexact solve (theory/22, Prop. 19), no limits (w = 1): acceptance against erfc(eps / (2 sqrt(1 + alpha))), eps^2 = mean square error of the solve in the energy norm.
Matrix: chain of n unknowns with random stiffnesses over three decades plus a small random diagonal (a store's levels), Jacobi preconditioner. Solvers: Chebyshev with a fixed number of steps; conjugate gradients with a fixed number.
  python -I theory/scripts/check_inexact.py        20 s"""
import numpy as np
from math import erfc
rng = np.random.default_rng(3)
def cheb(mul, D, b, lo, hi, m):                                      # fixed polynomial: affine in b
    th, de = (hi + lo) / 2, (hi - lo) / 2; s = th / de; x = np.zeros_like(b); r = b.copy(); rho = 1 / s; d = r / D / th
    for _ in range(m): x += d; r = r - mul(d); rn = 1 / (2 * s - rho); d = rn * rho * d + 2 * rn / de * (r / D); rho = rn
    return x
def cg(mul, D, b, m):
    x = np.zeros_like(b); r = b.copy(); z = r / D; p = z.copy(); g = (r * z).sum(0)
    for _ in range(m): q = mul(p); a = g / (p * q).sum(0); x += a * p; r -= a * q; z = r / D; h = (r * z).sum(0); p = z + h / g * p; g = h
    return x
for n in (100, 600, 3000):
    k = 10**rng.uniform(-1.5, 1.5, n - 1); dg = 10**rng.uniform(-2, 0, n); D = dg.copy(); D[:-1] += k; D[1:] += k
    def mul(x): y = D[:, None] * x; y[:-1] -= k[:, None] * x[1:]; y[1:] -= k[:, None] * x[:-1]; return y
    def solve(b):                                                    # tridiagonal, exact
        c = np.zeros(n); g = b.copy(); w = D[0]; g[0] /= w
        for i in range(1, n): c[i - 1] = -k[i - 1] / w; w = D[i] + k[i - 1] * c[i - 1]; g[i] = (g[i] + k[i - 1] * g[i - 1]) / w
        for i in range(n - 2, -1, -1): g[i] -= c[i] * g[i + 1]
        return g
    s = 1 / np.sqrt(D); T = np.diag(np.ones(n)) - np.diag(k * s[1:] * s[:-1], 1) - np.diag(k * s[1:] * s[:-1], -1); ev = np.linalg.eigvalsh(T); lo, hi = ev[0], ev[-1]; C = 1200 if n < 3000 else 500; xh = rng.standard_normal(n) * 2; h = mul(xh[:, None])
    noise = lambda: np.sqrt(dg)[:, None] * rng.standard_normal((n, C)) + (lambda e: np.r_[np.zeros((1, C)), e] - np.r_[e, np.zeros((1, C))])(np.sqrt(k)[:, None] * rng.standard_normal((n - 1, C)))       # covariance M
    for al in (0., .85):
        ka = (1 + al) / (1 - al); out = {"poly": [], "cg": []}
        x = xh[:, None] + solve(noise()); v = mul(x) + np.sqrt(ka) * noise(); b = 2 / (1 + 1 / ka) * (h + v / ka); fs = solve(b)
        for name in out:
            m, seen = 1, 0
            while seen < 6 and m < 4000:
                f = cheb(mul, D[:, None], b, lo, hi, m) if name == "poly" else cg(mul, D[:, None], b, m); e = f - fs; eps = np.sqrt((e * mul(e)).sum(0).mean())
                if eps < 2.5: r = (1 + 1 / ka) * mul(f) - 2 * (h + v / ka); y = f - x; L = .5 * ((x - y) * r).sum(0); acc = np.minimum(1, np.exp(L)).mean(); out[name].append((m, eps, acc, erfc(eps / 2 / np.sqrt(1 + al)))); seen += 1
                if eps < .03: break
                m = max(m + 1, int(m * (1.12 if eps < 6 else 1.35)))
        for name, q in out.items(): print(f"n {n}, alpha {al}, {name:4s} (condition {hi / lo:.0f}): " + "; ".join(f"{m} steps eps {e:.2f}: {a:.3f} / {p:.3f}" for m, e, a, p in q) + f" | largest difference {max(abs(a - p) for _, _, a, p in q):.3f}", flush=True)
