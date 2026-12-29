# 33 §33.22: one limit alone whose distance u in the start is too large for its force s (su in place of about 1): its rounds with a kept score and with fresh ones.
# As barrier/gpu/src/round.jl: score z <- sqrt(1 - alpha^2) n - alpha z, t = r u from it, density of t ~ exp(-k (t - 1)^2 / 2) (1 - exp(-2 k t)) / t; mean of the draw m = u (1/t - su / (k t^2)), y = m - alpha (u - m) + sqrt((1 - alpha^2) / k) u / t n;
# refused if y <= 0 or by the ratio of (1 - exp(-2 k t)); accepted: the score becomes that of t y / u. The law of u is Exp(s): checked in the last line.
#   python -I check_two_cycle.py [k=49]
import sys, numpy as np
from math import erfc, sqrt, log
a = dict(x.split("=") for x in sys.argv[1:]); k = float(a.get("k", 49)); t_ = np.linspace(1e-3, 3, 60001)
p = np.exp(-k * (t_ - 1)**2 / 2) * -np.expm1(-2 * k * t_) / t_; p /= p.sum(); zz = np.linspace(0, 12, 2401); lz = np.array([log(0.5 * erfc(z / sqrt(2))) for z in zz])
lo, hi = np.log(np.cumsum(p)), np.log(np.maximum(np.cumsum(p[::-1])[::-1], 1e-300)); s_ = np.where(lo < log(0.5), -np.interp(-lo, -lz, zz), np.interp(-hi, -lz, zz))
T = lambda z: np.interp(z, s_, t_); Z = lambda t: np.interp(t, t_, s_); lw = lambda t: np.log(-np.expm1(-2 * k * np.maximum(t, 1e-12)))
def run(al, first, n, su, runs, seed=1):                      # all runs at once; al: alpha; the first rounds with 0
    g = np.random.default_rng(seed); u = np.full(runs, float(su)) if np.isscalar(su) else su.copy(); z = g.normal(size=runs); ok_, t_all, u_all = [], [], []
    for i in range(n):
        b = 0.0 if i < first else al; z = sqrt(1 - b * b) * g.normal(size=runs) - b * z; t = T(z); m = 1 / t - u / (k * t * t); y = m - b * (1 - m) + sqrt((1 - b * b) / k) / t * g.normal(size=runs)
        ok = (y > 0) & (np.log(g.random(runs)) < lw(t * y) - lw(t)); ok_.append(ok); t_all.append(t); z = np.where(ok, Z(t * np.maximum(y, 1e-9)), z); u = np.where(ok, u * y, u); u_all.append(u)
    return np.array(ok_), np.array(t_all), np.array(u_all)
print("t = 1.604, 1.835, 0.4236 have the scores", np.round(Z(np.array([1.604, 1.835, 0.4236])), 2), "(the card: 4.34, 5.95, -3.81)")
for su in (5, 10, 15, 20, 24, 30):
    for al, first in ((0.93, 0), (0.85, 0), (0.93, 15)):
        ok, t, u = run(al, first, 60, su, 4000); turn = np.mean([(~ok[i] & ok[i + 1] & ~ok[i + 2]) for i in range(1, 28)])
        print(f"su {su:2d}, alpha {al}{' after 15 rounds with 0' if first else '':25s}: refused in rounds 1-15 {1 - ok[:15].mean():.3f}, 16-30 {1 - ok[15:30].mean():.3f}, in turn {turn:.3f}; su after 5, 15, 30 rounds {np.median(u[4]):.1f} {np.median(u[14]):.1f} {np.median(u[29]):.1f}; worst run " + "".join("A" if x else "1" for x in ok[:30, np.argmin(ok[:30].sum(0))]))
g = np.random.default_rng(5); ok, t, u = run(0.93, 0, 200, g.exponential(size=100000), 100000); print(f"law kept: mean of su {u[-1].mean():.3f}, of (su)^2 / 2 {(u[-1]**2).mean() / 2:.3f}; refused {1 - ok.mean():.2e}")
