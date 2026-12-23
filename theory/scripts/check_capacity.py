#!/usr/bin/env python3
"""Checks of theory/10_beyond_lines.md §10.6 (capacities and weather with the factor at the limits), by quadrature, about 1 s.

1. d log Z / d log k of one box coordinate 0 <= p <= k, free and pressed, for three normalisations of the factor.
2. The score identity: d log Z / dk = E[b / (k - p)] + d log(norm) / dk, without a boundary term.
3. Shed and dump integrated to one residual r: the potential psi(r) is convex, finite for every r, with the slopes of the prices.

  nice -n 19 python -I theory/scripts/check_capacity.py
"""
import numpy as np

X, G = np.polynomial.legendre.leggauss(400)


def nodes(k):                                                     # on (0, k), crowded at both ends
    z = 40 * X; s = 1 / (1 + np.exp(-z)); return k * s, k * s * (1 - s) * 40 * G, k / (1 + np.exp(z))


def logZ(k, b, slope, power):
    p, w, q = nodes(k)
    e = b * np.log(p) + b * np.log(q) - slope * p
    return np.log((w * np.exp(e - e.max())).sum()) + e.max() - power * b * np.log(k)


print("1. power of k in Z (today, b = 0: free 1, pressed 0)")
for name, power in (("u^b", 0), ("k^-b per box", 1), ("(u/k)^b, both limits", 2)):
    out = []
    for b in (1., 2.):
        for slope in (0., 1.):                                    # k = 1000 thermal widths in the pressed case
            k = 1000.; d = 1e-4
            out.append((logZ(k * (1 + d), b, slope, power) - logZ(k * (1 - d), b, slope, power)) / (2 * d))
    print(f"   {name:22s} b = 1: free {out[0]:6.3f} pressed {out[1]:6.3f}   b = 2: free {out[2]:6.3f} pressed {out[3]:6.3f}")

worst = 0.
for b in (1.5, 2., 3.):
    for slope in (-2., 0., 0.03, 1.):
        k = 50.; p, w, q = nodes(k); e = b * np.log(p) + b * np.log(q) - slope * p; W = w * np.exp(e - e.max())
        worst = max(worst, abs((W * b / q).sum() / W.sum() - (logZ(k + 1e-3, b, slope, 0) - logZ(k - 1e-3, b, slope, 0)) / 2e-3))
print(f"2. score identity, 12 cases: largest deviation {worst:.1e}")

beta = 2e-4 * 24; b = 2.; r = np.linspace(-3000, 300, 3301); psi = np.zeros_like(r)
for i, x in enumerate(r):                                         # s = max(r, 0) + y, dump = s - r
    y = np.logspace(-6, 3.5, 4000)
    s, d = max(x, 0) + y, max(-x, 0) + y
    e = b * np.log(s) + b * np.log(d) - beta * (3000 * s + 5 * d); m = e.max(); f = np.exp(e - m)
    psi[i] = -(np.log((0.5 * (f[1:] + f[:-1]) * np.diff(y)).sum()) + m)
dd = np.diff(psi, 2); g = np.gradient(psi, r) / beta
print(f"3. psi: smallest second difference {dd.min():.1e} (convex if >= 0); slope in EUR/MWh at r = -3000, -100, 0, 100, 300 MW:", [round(float(np.interp(x, r, g)), 1) for x in (-2990, -100, 0, 100, 290)])
