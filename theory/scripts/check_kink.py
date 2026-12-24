"""A log-convex kink exp(a|d|) inside the Gaussian rounds (theory/22 par. 22.8): exp(a|d| - b0 d) = 1 + int_0^inf r e^{rs} [d beyond s] ds, r = a -+ b0. One coordinate d in [-1, 1].

Given d: v = U exp(a|d| - b0 d); v < 1: no wall; else the wall |d| >= s = log(v) / r on the side of d, one more limit with its own rho. Compared with quadrature.
  python -I theory/scripts/check_kink.py A B0 K [ALPHA]
"""
import sys
import numpy as np
from scipy.special import ndtr, ndtri
a, b0, k = map(float, sys.argv[1:4]); al = float(sys.argv[4]) if len(sys.argv) > 4 else 0.; rng = np.random.default_rng(1); n = 4000
y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c /= c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
draw = lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])); lw = lambda t: np.log(-np.expm1(-2 * k * np.maximum(t, 1e-300)))
z1, z2 = rng.normal(size=(2, n)); x = rng.uniform(-1, 1, n); out = []; free = []; acc = []
for it in range(3000):
    sg = np.where(x > 0, 1., -1.); r = a - b0 * sg; v = np.log(rng.random(n)) + r * np.abs(x); wall = v > 0; s = np.where(wall, v / np.maximum(r, 1e-12), 0.)
    # reflections keep the normal scores of the two fixed limits; after a move of x the scores belong to t = rho u
    r1, r2, r3 = draw(z1) / (1 + x), draw(z2) / (1 - x), np.where(wall, draw(rng.normal(size=n)) / np.maximum(np.abs(x) - s, 1e-300), 0.)
    # u1 = 1 + x, u2 = 1 - x, u3 = sg x - s; tilt: density exp(b0 x) times walls
    M = k * (r1**2 + r2**2 + r3**2); m = (b0 + k * (r1 * (1 - r1) - r2 * (1 - r2) + sg * r3 * (1 + r3 * s))) / M; q = m - al * (x - m) + (1 - al**2)**.5 * rng.normal(size=n) / M**.5
    ok = (np.abs(q) < 1) & (~wall | (sg * q > s)); lr = lw(r1 * (1 + q)) + lw(r2 * (1 - q)) - lw(r1 * (1 + x)) - lw(r2 * (1 - x)) + np.where(wall, lw(r3 * (sg * q - s)) - lw(r3 * (sg * x - s)), 0.); ok &= np.log(rng.random(n)) < np.where(ok, lr, 0)
    x = np.where(ok, q, x); sc = lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15)); z1 = -al * sc(r1 * (1 + x)) + (1 - al**2)**.5 * rng.normal(size=n); z2 = -al * sc(r2 * (1 - x)) + (1 - al**2)**.5 * rng.normal(size=n)
    if it >= 300: out.append(x.copy()); free.append(~wall); acc.append(ok)
X = np.array(out); g = np.linspace(-1, 1, 400001); p = np.exp(a * np.abs(g)); p /= p.sum(); fs = {"d^2": lambda v: v**2, "|d|<0.1": lambda v: np.abs(v) < .1, "|d|>0.9": lambda v: np.abs(v) > .9, "d": lambda v: v}; q = len(X) // 16
tau = lambda f: q * f[:16 * q].reshape(16, q, -1).mean(1).var(0).mean() / f.var()
print(f"a {a:g}, b0 {b0:g}, k {k:g}, alpha {al:g}: accepted {np.mean(acc):.3f}, no extra wall {np.mean(free):.2f}; " + "; ".join(f"{nm} {f(X).mean():.4f} +- {f(X).mean(0).std() / n**.5:.4f} (exact {(f(g) * p).sum():.4f}), tau {tau(f(X).astype(float)):.0f}" for nm, f in fs.items()))
