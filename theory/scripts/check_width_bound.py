"""Width of a capacity that sits at a bound (X17): law exp(-x) on [0, 100], spread 1, force constant; step of 27 par. 27.1 (BAOAB, velocity turned round at the bounds) with widths sigma from one spread to a third of the range.
Beside it the harmonic law (spread 1, no bound in reach). Exact: mean 1, spread 1 (exponential); mean 0, spread 1 (harmonic). 20 000 chains, 400 steps after 400 of arrival. Seconds."""
import numpy as np
rng = np.random.default_rng(1); C = 20000
def run(sig, eps, law):
    lo, hi = (0., 100.) if law == "bound" else (-1e9, 1e9); f = (lambda x: -np.ones_like(x)) if law == "bound" else (lambda x: -x)
    x = rng.exponential(size=C) if law == "bound" else rng.normal(size=C); p = rng.normal(size=C); g = f(x); o = np.exp(-eps); M = []; V = []; X0 = None; AC = []
    for s in range(800):
        p = p + eps / 2 * sig * g; n = x + eps / 2 * sig * p; p = o * p + (1 - o * o)**.5 * rng.normal(size=C); n = n + eps / 2 * sig * p
        for _ in range(5):
            a = n < lo; b = n > hi; n = np.where(a, 2 * lo - n, np.where(b, 2 * hi - n, n)); p = np.where(a | b, -p, p)
        n = np.clip(n, lo, hi); x = n; g = f(x); p = p + eps / 2 * sig * g
        if s == 400: X0 = x.copy()
        if s >= 400: M.append((x.mean(), (x**2).mean())); V.append((p**2).mean()); AC.append(np.mean((x - x.mean()) * (X0 - X0.mean())) / X0.var())
    m, q = np.mean(M, 0); cut = next((i for i, a in enumerate(AC) if a < .05), len(AC)); return m, (q - m * m)**.5, np.mean(V), 1 + 2 * sum(AC[1:cut])
for law, sg in (("bound", (1, 2, 3, 10, 33)), ("harmonic", (1, 2, 3))):
    for eps in (.1, .2):
        for s in sg: m, sd, v, t = run(s, eps, law); print(f"{law:9s} eps {eps:.1f} width {s:3d} spreads: mean {m:7.3f}  spread {sd:6.3f}  squared velocity {v:7.3f}  tau {t:5.0f} steps")
