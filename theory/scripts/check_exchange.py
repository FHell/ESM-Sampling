# Forty capacities whose exchange is free and whose sum stands at a one-sided wall (theory/27 par. 27.10), sizes from the gas units of H57 (GW): density
#   prod kappa_i^0.365 x exp(-lam sum kappa_i) x (sum - x0)^2.5 x exp(-(x0 - 114)^2 / (2 2.6^2) + lam x0),  0 < kappa_i < 12,  lam = 1.76 (x0: demand left over by everything else).
# Long steps (27 par. 27.1) in log kappa or in the mixed coordinate kappa = w log(1 + exp(z / w)), w = 1 / lam; one width per capacity (SIG: a number, or "learn" = (spread / spread of force)^1/2, or "full" = one width
# for the exchange and the width of the force for the sum); friction GAMMA; force noise. Prints the time a capacity needs to forget (integrated correlation, 300 chains started from the law), its law and the squared velocity.
#   python -I check_exchange.py COORD(log|mixed) SIG EPS GAMMA [N]      N capacities instead of 40, the same mean
import sys, numpy as np
co, si, eps, gam = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(3); n = int(sys.argv[5]) if len(sys.argv) > 5 else 40; mu, b, hi, a, lam, c, M, nz = 2.85 * n, 2.6, 12., .365, 1.76, 2.5, 200, .1; w = 1 / lam
K = (lambda z: np.exp(z)) if co == "log" else (lambda z: w * np.logaddexp(0, z / w)); Zinv = (lambda k: np.log(k)) if co == "log" else (lambda k: k + w * np.log1p(-np.exp(-k / w)))
def F(z, x0, noise=nz):
    k = K(z); g = k if co == "log" else -np.expm1(-k / w); m = np.maximum(k.sum(1) - x0, 1e-3); f = a / k + (c / m - lam)[:, None] + (noise * rng.normal(size=k.shape) if noise else 0); return g * f + (1. if co == "log" else (1 - g) / w), -c / m + lam - (x0 - mu) / b**2, m
k = np.minimum(rng.gamma(1 + a, size=(M, n)) * 3 / (1 + a), 11.); x0 = k.sum(1) - 1.4; r = np.arange(M)
def lw(m): return np.where(m > 0, c * np.log(np.maximum(m, 1e-300)), -1e300)
for t in range(20000):      # exact law: exchanges of pairs, single moves, moves of x0
    i, j = rng.integers(n, size=M), rng.integers(n, size=M); s = k[r, i] + k[r, j]; l, h = np.maximum(0, s - hi), np.minimum(s, hi); y = l + (h - l) * rng.random(M); q = (i != j) & (y > 0) & (y < s); q &= np.log(rng.random(M)) < a * (np.log(np.maximum(y * (s - y), 1e-300)) - np.log(k[r, i] * k[r, j])); k[r[q], j[q]] = (s - y)[q]; k[r[q], i[q]] = y[q]
    i = rng.integers(n, size=M); d = rng.normal(size=M) * .8; y = k[r, i] + d; m = k.sum(1) - x0; ok = (y > 0) & (y < hi); q = ok & (np.log(rng.random(M)) < a * np.log(np.where(ok, y, 1.) / k[r, i]) - lam * d + lw(m + d) - lw(m)); k[r[q], i[q]] = y[q]
    d = rng.normal(size=M) * 1.; m = k.sum(1) - x0; q = np.log(rng.random(M)) < lam * d + lw(m - d) - lw(m) - ((x0 + d - mu)**2 - (x0 - mu)**2) / (2 * b * b); x0[q] += d[q]
m0, v0, S0 = k.mean(), k.var(), k.sum(1).std(); z = Zinv(k); f, f0, m = F(z, x0, 0); u = np.ones(n) / n**.5; cf = (c / m - lam)
print(f"n {n}, law: one capacity {m0:.2f} +- {v0**.5:.2f} GW, sum {k.sum(1).mean():.1f} +- {S0:.2f}, common force {cf.mean():.2f} +- {cf.std():.2f} per GW, correlation with the sum {np.corrcoef(cf, k.sum(1))[0,1]:.2f}; one capacity: spread of the coordinate {z.std():.2f}, of its force {f.std():.2f}")
if si == "full": s1 = z.std(); fu = (f @ u).std(); P = np.outer(u, u); H = s1 * (np.eye(n) - P) + (.5 * (k @ u).std() / fu)**.5 * P if co == "mixed" else sys.exit("full: mixed only"); L = lambda x: x @ H
else: sg = (z.std() / f.std())**.5 if si == "learn" else float(si); L = lambda x: sg * x
sx = .5; v = rng.normal(size=z.shape); v0_ = rng.normal(size=M); o = np.exp(-gam * eps); q = (1 - o * o)**.5; X = []; V2 = []; top, bot = Zinv(np.array(hi)), Zinv(np.array(1e-4)); steps = 8000; f, f0, m = F(z, x0)
for t in range(steps):
    v += eps / 2 * L(np.clip(f, -60, 60)); v0_ += eps / 2 * sx * np.clip(f0, -60, 60); z = z + eps / 2 * L(v); x0 = x0 + eps / 2 * sx * v0_; v = o * v + q * rng.normal(size=v.shape); v0_ = o * v0_ + q * rng.normal(size=M); z = z + eps / 2 * L(v); x0 = x0 + eps / 2 * sx * v0_
    e = z > top; z = np.where(e, 2 * top - z, z); v = np.where(e, -v, v); e = z < bot; z = np.where(e, 2 * bot - z, z); v = np.where(e, -v, v)
    f, f0, m = F(z, x0); v += eps / 2 * L(np.clip(f, -60, 60)); v0_ += eps / 2 * sx * np.clip(f0, -60, 60); V2.append(np.mean(v * v))
    if t % 4 == 0: X.append(K(z)[:, ::4].copy())
X = np.array(X)[100:]; X = X.reshape(len(X), -1); Y = X - m0; mm = 2 * len(Y); C = np.fft.irfft((np.abs(np.fft.rfft(Y, mm, axis=0))**2).mean(1), mm)[:len(Y) // 2] / np.arange(len(Y), len(Y) - len(Y) // 2, -1); C /= C[0]; T = 4 * (1 + 2 * np.cumsum(C[1:])); cut = np.argmax(np.abs(C) < .03) or len(C) - 1; hit = 4 * np.argmax(C < .37)
print(f"  {co:5s} {si:5s} eps {eps:4.2f} gamma {gam:4.2f}: correlation below 0.37 after {hit:5d} steps, integrated {T[min(int(1.5*cut), len(T)-1)]:6.0f}, largest |corr| later than 400 steps {np.abs(C[100:400]).max():.2f}; mean {X.mean():.2f} ({m0:.2f}), spread {X.std():.2f} ({v0**.5:.2f}); v2 {np.mean(V2[500:]):.3f}", flush=True)
