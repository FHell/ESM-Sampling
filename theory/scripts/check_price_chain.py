"""Prices from the solve of a Gaussian round as the score of the capacities (theory/23), two exact comparisons.

  python -I theory/scripts/check_price_chain.py exact            one node, one step (gas, dump, shed): mean price of the gas limit against d log Z / dG by quadrature; 10 s
  python -I theory/scripts/check_price_chain.py chain WAY J [T] [R] [K]   T steps without stores: a base unit of capacity k before gas. The capacity has its own temperature, ratio R (default 1e-3), law
                                                                 exp(-R (a k - log Z(k))) known by quadrature. One round of the dispatch per capacity step, with following along the response of the solve; where that would cross a limit, 0.3 of the old distance is kept.
                                                                 WAY langevin or momentum; J: mean square capacity step per round in units of the curvature of log Z (the jump of the dispatch); 10 s
"""
import sys
import numpy as np
from scipy.special import ndtr, ndtri

rng = np.random.default_rng(1)
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
def tau(X, B=16): n = len(X) // B; X = X[:n * B]; return n * X.reshape(B, n, -1).mean(1).var(0, ddof=1) / X.var(0)

if sys.argv[1] == "exact":
    A = np.array([[1., 0], [-1, 0], [0, 1], [-1, 1]])                         # g >= 0, G - g >= 0, w >= 0, shed = L - g + w >= 0
    for G, L, cg, cw, cs in ((3., 6., 1., .5, 4.), (3., 3., 1., .5, 4.), (3., 1., 1., .5, 4.), (1., 1.2, .3, .1, 2.)):
        c = np.array([cg - cs, cw + cs]); a0 = np.array([0, G, 0, L])         # cost cg g + cw w + cs shed
        def logZ(G):                                                          # w from max(0, g - L) to infinity
            z, w = np.polynomial.legendre.leggauss(200); out = 0
            for lo, hi in ((0, min(G, L)), (min(G, L), G)): g = lo + (hi - lo) * (z + 1) / 2; out += ((hi - lo) / 2 * w * np.exp(-c[0] * g - c[1] * np.maximum(0, g - L)) / c[1]).sum()
            return np.log(out)
        true = (logZ(G + 1e-4) - logZ(G - 1e-4)) / 2e-4
        for k, a in ((4, 0.), (8, 0.), (16, 0.), (24, 0.), (24, .8)):
            score, draw = noise(k); C, R = 2000, 1500; x = np.tile([min(G, L) / 2, .5], (C, 1)); u = x @ A.T + a0; t = draw(rng.normal(size=u.shape)); S = []
            for it in range(R):
                t = draw(-a * score(t) + (1 - a * a)**.5 * rng.normal(size=t.shape)); rho = t / u; W = k * rho**2; M = np.einsum("ca,ai,aj->cij", W, A, A); f = (k * rho * (1 - rho * a0)) @ A - c
                xh = np.linalg.solve(M, f[..., None])[..., 0]; nu = np.linalg.solve(M, ((W**.5 * rng.normal(size=u.shape)) @ A)[..., None])[..., 0]; y = xh - a * (x - xh) + (1 - a * a)**.5 * nu; v = y @ A.T + a0; S.append((k * rho * (1 - rho * (xh @ A.T + a0)))[:, 1])
                ok = v.min(1) > 0; ok[ok] = np.log(rng.random(ok.sum())) < (np.log(-np.expm1(-2 * k * rho[ok] * v[ok])) - np.log(-np.expm1(-2 * k * rho[ok] * u[ok]))).sum(1); x = np.where(ok[:, None], y, x); u = np.where(ok[:, None], v, u); t = rho * u
            S = np.array(S)[200:]; m = S.mean(0); print(f"G {G:g}, load {L:g}: d log Z / dG = {true:.4f}; k {k:2d}, alpha {a:g}: mean price {m.mean():.4f} +- {m.std() / C**.5:.4f}, scatter of one round {S.std():.3f}, tau {tau(S).mean():.2f}")
else:
    way, J0 = sys.argv[2], float(sys.argv[3]); T = int(sys.argv[4]) if len(sys.argv) > 4 else 365; R = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3; k = float(sys.argv[6]) if len(sys.argv) > 6 else 20.
    al = .8; score, draw = noise(k); mu = 24 * 4e-5 * 50; D = 5000 + 1e4 * (np.arange(T) + .5) / T; D = rng.permutation(D); cost = mu * T / 2; H = mu * T / 1e4                      # gain per MW and step; capacity paid by half of the steps
    K = np.linspace(100, 16000, 20001); lz = sum((lambda z: mu * z + np.log(-np.expm1(-mu * z)))(np.minimum(K, d)) for d in D); p = -R * (cost * K - lz); p = np.exp(p - p.max()); p /= p.sum(); mean = (p * K).sum(); sd = (p * (K - mean)**2).sum()**.5
    C, n = 32, 12000; cap = np.full(C, mean + 2 * sd); x = np.minimum(cap[:, None], D) - np.minimum(rng.exponential(1 / mu, (C, T)), 4000); w = J0 * R; om = w**.5; gam = 2 * om; vel = rng.normal(size=C) * om / (R * H)**.5; t = draw(rng.normal(size=(C, T, 3))); out, sc, acc, bad = [], [], [], 0
    U = lambda x, cap: np.stack([x, cap[:, None] - x, D - x], -1)                 # the start has every distance on its right scale; otherwise no draw is accepted
    for it in range(n):
        t = draw(-al * score(t) + (1 - al * al)**.5 * rng.normal(size=t.shape)); u = U(x, cap); rho = t / u; W = k * rho**2; m = W.sum(-1); q = k * rho * (1 - rho * u); gx = mu + q[..., 0] - q[..., 1] - q[..., 2]; dx = gx / m
        s = np.clip(k * rho[..., 1] * (1 - rho[..., 1] * (u[..., 1] - dx)), -20 * mu, 20 * mu).sum(1)     # price of the capacity limit, summed over the steps; clipped, as its tail is heavy (two walls close together)
        y = x + (1 + al) * dx + (1 - al * al)**.5 * rng.normal(size=x.shape) / m**.5; v = U(y, cap); ok = v.min((1, 2)) > 0; lw = lambda u, r: np.log(-np.expm1(-2 * k * r * u)).sum((1, 2)); ok[ok] = np.log(rng.random(ok.sum())) < lw(v[ok], rho[ok]) - lw(u[ok], rho[ok]); acc.append(ok.mean()); x = np.where(ok[:, None], y, x)
        force = R * (s - cost)                                                  # capacity step, then the dispatch follows along the response at fixed rho
        if way == "langevin": step = w / 2 / (R * H) * force + (w / (R * H))**.5 * rng.normal(size=C)
        else: vel = np.exp(-gam) * (vel + om**2 / (R * H) * force) + ((1 - np.exp(-2 * gam)) * om**2 / (R * H))**.5 * rng.normal(size=C); step = vel
        y = x + W[..., 1] / m * step[:, None]; new = np.minimum(cap[:, None] + step[:, None], D); y = np.minimum(y, new - .3 * (np.minimum(cap[:, None], D) - x)); good = U(y, cap + step).min((1, 2)) > 0; bad += (~good).mean(); x = np.where(good[:, None], y, x); cap = np.where(good, cap + step, cap); vel = np.where(good, vel, -vel); t = np.maximum(rho * U(x, cap), 1e-9); out.append(cap.copy()); sc.append(s - mu * (D > cap[:, None]).sum(1))
    X = np.array(out); m0 = X.mean(1); arrive = int(np.argmax(np.abs(m0 - mean) < .5 * sd)); X = X[n // 5:]; ta = tau(X).mean(); err = X.mean(0).std() / C**.5
    print(f"{way}, jump {J0:g} per round, T {T}, ratio {R:g}, k {k:g}: capacity {X.mean():.0f} +- {err:.0f} (exact {mean:.0f}), spread {X.std():.0f} (exact {sd:.0f}); tau {ta:.0f} rounds, from +2 to +0.5 standard deviations in {arrive} rounds; draws accepted {np.mean(acc):.2f}, capacity steps refused {bad / n:.3f}; score: scatter of one round {np.std(sc) / cost:.3f} capital costs, tau {tau(np.array(sc)[n // 5:]).mean():.2f}")
