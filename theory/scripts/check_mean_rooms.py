"""31 §31.38, Lemma 95: mean rooms are bounded below by local data.

(1) The random shift: from state x go to x + tau e_l with probability omega_l(x) (block of levels that ends at the
    door l). The law after the shift has at most the density sum_l omega_l(x' - tau e_l) mu(x' - tau e_l); the sum over
    l must stay near 1 whatever the rooms are. Rooms of the doors: random over 12 decades, equal, or just below their
    scale; hill climbing for the worst.
(2) One node, exact by quadrature: unit g in [0, gb], shedding s, dump d = g + s - load, law exp(-beta (c g + p s)).
    Mean rooms against the bounds of the lemma.
usage: check_mean_rooms.py [seed]
"""
import sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)


def phi(r, g):
    q = 4.0 ** (-g)
    return np.clip((np.minimum(np.maximum(r, 0), 1.0) ** g - q) / (1 - q), 0.0, 1.0)


def total(r, zeta, g):
    """sum_l omega_l(r with r_l raised by zeta): before the shift the own door had more room"""
    P = phi(r, g)
    Q = phi(r + zeta, g)
    left = np.concatenate([[1.0], np.cumprod(1 - P)[:-1]])
    return (left * Q).sum()


print("(1) doors | worst sum over one side, squared for two sides (bound exp(12 gamma zeta))")
for nd in (6, 20, 60, 200):
    g = 1 + np.log(nd) / np.log(4)
    zeta = 1 / (240 * g)                                       # speed 1/eta^2 times u_* over the smallest scale
    worst = 0
    for trial in range(400):
        k = trial % 3
        r = 10 ** rng.uniform(-12, 0.3, nd) if k == 0 else np.full(nd, rng.uniform(0.2, 1)) if k == 1 else rng.uniform(0.2, 1.0, nd)
        r[-1] = 1.0
        f = total(r, zeta, g)
        for _ in range(60):
            q = r.copy()
            q[rng.integers(nd - 1)] = rng.uniform(0, 1.05)
            h = total(q, zeta, g)
            if h > f:
                r, f = q, h
        worst = max(worst, f)
    print(f"    {nd:4d} | {worst:.4f}  {worst**2:.4f}  ({np.exp(12 * g * zeta):.4f})")

print("(2) gb  load beta*c beta*p | mean g, gb-g, s, d | lower bounds: 0.2 min(gb, u*), 1/(beta p) | upper for s, d")
for gb, load, c, p in ((1, 0.5, 0.0, 3.0), (1, 1.0, 1.0, 30.0), (1, 1.0, -20.0, 100.0), (1, 0.01, 50.0, 100.0), (1e-3, 1.0, 5.0, 100.0), (1, 3.0, 40.0, 50.0)):
    x = (np.arange(200000) + 0.5) / 200000 * gb
    smin = np.maximum(load - x, 0)                             # s >= smin, then exponential with rate p
    lw = -c * x - p * smin
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mg, ms = (w * x).sum(), (w * (smin + 1 / p)).sum()
    md = (w * (x + smin + 1 / p - load)).sum()
    us = 1 / (6 * 96 * max(p, abs(c)))
    lo = 0.2 * min(gb, us)
    ok = min(mg, gb - mg) >= lo and min(ms, md) >= 1 / p * (1 - 1e-9) and max(ms, md) <= 1 / p + gb + load
    print(f"    {gb:5g} {load:5g} {c:6g} {p:6g} | {mg:.2e} {gb-mg:.2e} {ms:.2e} {md:.2e} | {lo:.1e} {1/p:.2e} | {1/p+gb+load:.2f} {'ok' if ok else 'FAIL'}")
