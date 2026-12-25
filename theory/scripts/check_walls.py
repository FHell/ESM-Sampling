"""One store in a closed year, Gaussian rounds (theory/22), a variable for every level wall or only for those that the variables drawn so far do not imply (theory/26). Level 0..E in steps of
full power, change per step |d| <= 1, density exp(-sum p_t d_t), p = +- force in blocks of 6 steps; mean and mean square of the level against quadrature (transfer matrix, if T <= 64).
  python -I theory/scripts/check_walls.py E T k kw z ALPHA ROUNDS all|skip FORCE CHAINS [shift] [refuse]        seconds to 3 minutes
refuse: every 20th round Z(rho) = probability that a draw from the Gaussian given these rho is accepted (300 draws, exact weight): quantiles and the share below 1/2 (theory/31 par. 31.12)
"""
import sys, time
import numpy as np
from scipy.special import ndtr, ndtri

E, T, k, kw, z, al, R = [float(v) for v in sys.argv[1:8]]; T, R = int(T), int(R); skip = sys.argv[8] == "skip"; force = float(sys.argv[9]); C = int(sys.argv[10]); shift = "shift" in sys.argv; refuse = "refuse" in sys.argv; Zs = []; rng = np.random.default_rng(1); t0 = time.time(); I = np.arange(T); I1 = (I + 1) % T
def table(k):                                                                       # t against its normal score
    t = np.linspace(1e-6, 1 + 12 / k**.5, 40001); g = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t) / t; c = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2)]; return t, np.clip(c / c[-1], 1e-15, 1 - 1e-12)
def moments(k):                                                                     # of 1/t; and of the estimate of a step made from its two power limits, as functions of the step
    q = np.linspace(.15, 1 + 9 / k**.5, 1000); w = np.exp(-k * (1 - q)**2 / 2) * -np.expm1(-2 * k * q) / q; w /= w.sum(); i1 = w @ (1 / q); A, B = np.meshgrid(q, q, indexing="ij"); W = np.outer(w, w); d = np.linspace(-.999, .999, 41); m, sd = [], []
    for v in d: a, b = A / (1 - v), B / (1 + v); s = (a**2 * (1 - 1 / a) + b**2 * (1 / b - 1)) / (a**2 + b**2); m.append((W * s).sum()); sd.append((W * (s - m[-1])**2).sum()**.5)
    return i1, (w @ (1 / q - i1)**2)**.5 / i1, d, np.array(m), np.array(sd) / np.gradient(np.array(m), d)
tp, cp = table(k); tw, cw = table(kw); i1, rel = moments(kw)[:2]; dg, mg, sg = moments(k)[2:]; to_t = lambda s: np.concatenate([np.interp(ndtr(s[:2]), cp, tp), np.interp(ndtr(s[2:]), cw, tw)]); to_s = lambda t: np.concatenate([ndtri(np.interp(t[:2], tp, cp)), ndtri(np.interp(t[2:], tw, cw))])
p = np.where(I % 12 < 6, force, -force); cost = np.roll(p, 1) - p; K = np.array([k, k, kw, kw])[:, None, None]
order = [0]; h = 2**int(np.ceil(np.log2(T)))
while h > 1: order += list(range(h // 2, T, h)); h //= 2
def limits(x): d = np.roll(x, -1, 1) - x; return np.stack([1 - d, 1 + d, x, E - x])
def needed(r):                                                                      # from rho only: walls one after another, coarse to fine; skipped if some earlier one implies it by z standard deviations
    s = np.interp((r[0]**2 * (1 - 1 / r[0]) + r[1]**2 * (1 / r[1] - 1)) / (r[0]**2 + r[1]**2), mg, dg); D = np.c_[np.zeros(C), np.cumsum(s, 1)]; V = np.c_[np.zeros(C), np.cumsum(np.interp(s, dg, sg)**2, 1)]; m = np.zeros((2, C, T), bool)
    guess = np.array([1 / r[2] / i1, E - 1 / r[3] / i1]); var = (rel / i1 / r[2:])**2; off = rng.integers(T)
    for o in order:
        t = (o + off) % T; a = D[:, t:t + 1] - D[:, :T]; b = np.abs(V[:, t:t + 1] - V[:, :T]); a2 = a + np.where(I <= t, -1, 1) * D[:, -1:]; b2 = V[:, -1:] - b
        for f in (0, 1): m[f, :, t] = ~np.any([(m & ((guess + g if f == 0 else E - guess - g) > z * np.sqrt(var + v))).any((0, 2)) for g, v in ((a, b), (a2, b2))], 0)
    return m
x = np.full((C, T), E / 2); s = rng.standard_normal((4, C, T)); obs, acc, used = [], 0., 0.
for n in range(R):
    U = limits(x); s = -al * s + (1 - al**2)**.5 * rng.standard_normal(s.shape); tt = to_t(s); r = tt / U; on = np.ones((4, C, T), bool)
    if skip: on[2:] = needed(r)
    used += on[2:].mean(); r = np.where(on, r, 0); W = K * r**2; M = np.zeros((C, T, T)); dd = W[0] + W[1]; M[:, I, I] = dd + np.roll(dd, 1, 1) + W[2] + W[3]; M[:, I, I1] -= dd; M[:, I1, I] -= dd
    q = K * r * (1 - r * U); gd = q[1] - q[0]; G = np.roll(gd, 1, 1) - gd + q[2] - q[3] - cost; dis = np.sqrt(W) * rng.standard_normal(U.shape); gd = dis[1] - dis[0]; nu = np.roll(gd, 1, 1) - gd + dis[2] - dis[3]
    if refuse and n % 20 == 10:                                                         # weight 1 inside, prod (1 - exp(-2 k rho u)) over the limits with a variable
        mean = x + np.linalg.solve(M, G[..., None])[..., 0]; Lc = np.linalg.cholesky(M); xi = np.linalg.solve(np.swapaxes(Lc, 1, 2), rng.standard_normal((C, T, 300)))
        for c in range(C): yy = mean[c] + xi[c].T; Uy = limits(yy); ok = (Uy > 0).all((0, 2)); Zs.append(np.mean(ok * np.exp(np.where(on[:, c][:, None], np.log(-np.expm1(-2 * K[:, 0] [:, None] * r[:, c][:, None] * np.maximum(Uy, 1e-9) - 1e-300)), 0).sum((0, 2)))))
    try: y = x + np.linalg.solve(M, ((1 + al) * G + (1 - al**2)**.5 * nu)[..., None])[..., 0]
    except np.linalg.LinAlgError: y = x - 2 * E                                          # depends on rho only, so a refusal is exact
    Y = limits(y); good = (Y > 0).all((0, 2)); lw = np.where(on, np.log(-np.expm1(-2 * K * r * np.where(good[None, :, None], Y, U) - 1e-300)) - np.log(-np.expm1(-2 * K * r * U - 1e-300)), 0).sum((0, 2)); a = good & (np.log(rng.random(C)) < lw); acc += a.mean(); x = np.where(a[:, None], y, x)
    s = to_s(np.where(on, r * limits(x), tt))
    if shift: lo, hi = x.min(1), E - x.max(1); x = x + (rng.random(C) * (lo + hi) - lo)[:, None]; x = np.clip(x, 1e-12, E - 1e-12)     # t is kept: independent of x
    obs.append([x.mean(1), x[:, 0], x[:, :T // 2].mean(1) - x[:, T // 2:].mean(1), (x**2).mean(1)])
o = np.array(obs)[R // 10:]
def tau(v): n = len(v); v = v - v.mean(); f = np.fft.rfft(v, 2 * n, axis=0); c = np.fft.irfft((abs(f)**2).mean(1))[:n]; S = 2 * np.cumsum(c / c[0]) - 1; w = np.nonzero(np.arange(n) > 5 * S)[0]; return S[w[0]] if len(w) else S[-1]
se = lambda v: v.mean(0).std() / C**.5
print(" ".join(sys.argv[1:]) + f": accepted {acc / R:.3f}, walls with a variable {used / R:.3f}, {1e3 * (time.time() - t0) / R:.0f} ms; tau: mean level {tau(o[:, 0]):.0f}, one level {tau(o[:, 1]):.0f}, half years {tau(o[:, 2]):.0f}; mean {o[:, 0].mean():.4f} +- {se(o[:, 0]):.4f}, square {o[:, 3].mean():.3f} +- {se(o[:, 3]):.3f}")
if refuse: q = np.array(Zs[len(Zs) // 10:]); print(f"   Z(rho), {len(q)} rounds: mean {q.mean():.3f}, 10 % {np.quantile(q, .1):.3f}, 1 % {np.quantile(q, .01):.3f}, least {q.min():.3f}; share below 1/2: {np.mean(q < .5):.4f}, below 0.9: {np.mean(q < .9):.4f}")
if T <= 64:
    n = 300; e = (np.arange(n) + .5) * E / n; d = e[None] - e[:, None]; w = np.clip((1 + E / n / 2 - abs(d)) * n / E, 0, 1); F = [np.eye(n)]; B = [np.eye(n)]
    for t in range(T): a = F[-1] @ (w * np.exp(-p[t] * d)); F.append(a / a.max()); a = (w * np.exp(-p[T - 1 - t] * d)) @ B[-1]; B.append(a / a.max())
    P = [np.einsum("ij,ji->j", F[t], B[T - t]) for t in range(T)]; print(f"   exact: mean {np.mean([q @ e / q.sum() for q in P]):.4f}, square {np.mean([q @ e**2 / q.sum() for q in P]):.3f}")
