"""theory/31 par. 31.11, Theorem 45, exactly on grids: x in [0,1] with density exp(-p x), limits u1 = x, u2 = 1 - x and L copies of the level u = x + h_j. A rule names limit 1 first, then the others one by one only
if the variables so far do not imply them (mean of x from rho, z standard deviations). Compares the slowest relaxation of the exact two-step round, 1 / min E Var(f|V,rho) / Var f, with the bound 1 + J c_p,
c_p the best constant in Var f <= c_p E f'^2 / sum_a p_a(x) / u_a^2, both from matrices. Three limits at most, one rho each on a grid of 60 points.   python -I check_adaptive_rule.py [cells=240]        seconds"""
import numpy as np
import sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 240; hs = 13 / n; sg = -6.5 + (np.arange(n) + .5) * hs; x = 1 / (1 + np.exp(-sg)); jac = x * (1 - x)          # fine near both walls: neighbours differ by a share hs of their room
def law(k, m=70):
    y = np.linspace(-2.6, .9, m) if k < 12 else np.linspace(-1.2, .6, m); t = np.exp(y); q = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); return t, q / q.sum()
def J(k):
    t = np.exp(np.linspace(-9, 2, 200001)); lg = -k * (1 - t)**2 / 2 + np.log(-np.expm1(-2 * k * t)) - np.log(t); w = np.exp(lg) * t; w /= w.sum(); s = 1 + t * np.gradient(lg, t); return (w * s**2).sum() - (w * s).sum()**2
def kernel(u, k, grid):                                             # probability of log rho in the cells of a grid, given x (rows)
    c = np.log(grid[1] / grid[0]); r = grid[None] * u[:, None]; q = np.exp(-k * (1 - r)**2 / 2) * -np.expm1(-2 * k * r); return q / q.sum(1, keepdims=True)
def cp(w, G):                                                       # best constant of Var f <= c int f'^2 / G, f on cell centres, f' = df/ds / jac
    q = w / G / jac**2; a = (q[1:] + q[:-1]) / 2 / hs**2; L = np.diag(np.r_[a, 0] + np.r_[0, a]) - np.diag(a, 1) - np.diag(a, -1); s = np.sqrt(w); B = L / s[:, None] / s[None]; e = np.linalg.eigvalsh(B); return 1 / e[1]
for k in (8, 30):
    for p, h2, z in ((0, .3, 2.), (0, .05, 1.), (8, .3, 2.), (8, .02, 1.), (30, .1, 2.), (0, 9., 0.)):
        w = np.exp(-p * x) * jac; w /= w.sum(); us = [x, 1 - x, x + h2]; g = np.exp(np.arange(-3., 9.5, .07 if k > 12 else .12)); K = [kernel(u, k, g) for u in us]; Q = np.zeros((n, n)); pa = [np.ones(n), np.zeros(n), np.zeros(n)]      # Q: sum over outcomes of P(o|x) P(o|x') / P(o)
        def add(O):
            m = w @ O; ok = m > 1e-300; Y = O[:, ok] / np.sqrt(m[ok]); return Y @ Y.T
        est = 1 / g; implied3 = est + h2 > z * est / np.sqrt(k) * (1 + 0 * g) + (0 if z else 1e9)                # limit 3 implied by limit 1? (its room is h2 + x)
        implied2 = (1 - est) > z * est / np.sqrt(k) * 2
        for j in range(len(g)):                                   # outcome of limit 1
            O = K[0][:, j:j + 1]; names = [a for a, i in ((1, implied2[j]), (2, implied3[j])) if not i]
            for a in names: pa[a] += O[:, 0]
            for a in names: O = (O[:, :, None] * K[a][:, None, :]).reshape(n, -1); O = O[:, w @ O > 1e-14]
            Q += add(O)
        s = np.sqrt(w); e = np.linalg.eigvalsh(s[:, None] * Q * s[None]); gap = 1 - e[-2]; G = sum(q / u**2 for q, u in zip(pa, us)); c = cp(w, G); full = cp(w, sum(1 / u**2 for u in us)); print(f"k {k}: slope {p}, third limit x + {h2}, z {z}: named on average {[round(float(w @ q), 2) for q in pa]}; rounds {1 / gap:.1f}, bound 1 + J c_p {1 + J(k) * c:.1f} (c_p {c:.2f}, all limits {full:.2f}, J {J(k):.1f}; Lemma 46: c_p <= {8.33 * max(sum(pa)):.0f})")
