"""theory/31 par. 31.18: the recursion of Prop. 56 for a store with losses in the form without burning: factor e^{a |d|} per step, not log-concave; tau may leave [0, 1]. a in units of 1 / half the range of the change.   python -W ignore check_store_kink.py   (2 s)"""
import sys, time, numpy as np; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); import check_store_martingale as M
from multiprocessing import Pool
def setup(E, prices, n, a):
    N = round(E * n); h = 1 / n; x = (np.arange(N) + 0.5) * h; X = x[:, None]; J = np.arange(N)[:, None] + np.arange(-n, n + 1)[None]; ok = (J >= 0) & (J < N); J = np.clip(J, 0, N - 1); d = x[J] - X
    half = np.abs(np.abs(d) - 1) < 1e-9; y = np.where(half, x[J] - np.sign(d) * h / 4, x[J]); wt = np.where(half, 0.5, 1.0) * ok * h; d = y - X; ep, em = 1 - d, 1 + d; e2 = 1 / ep**2 + 1 / em**2; e = np.minimum(ep, em)
    lb = np.zeros(N); steps = []; tmin = 1; tmax = 0
    for c in prices[::-1]:
        la = -c * x + lb; f = lambda q: np.interp(q, x, la); L = f(y) + a * np.abs(d); top = np.where(ok, L, -np.inf).max(1, keepdims=True); m = np.exp(L - top) * wt; Z = m.sum(1, keepdims=True); m = m / Z; F = np.cumsum(m, 1) - m / 2; G = np.cumsum(m[:, ::-1], 1)[:, ::-1] - m / 2; dens = np.exp(L - top) / Z
        # density k(d) alpha(y) / Z(x), k = e^{a|d|}: d/dx log k = -a sign(d); flux: tau f = [G f_lo + F f_hi] - (F S - S(y)), S(y) = int_lo^y (d/dx log k) f, S = total
        s = np.cumsum(-a * np.sign(d) * m, 1) + a * np.sign(d) * m / 2; St = (-a * np.sign(d) * m).sum(1, keepdims=True)
        fl = np.exp(f(np.maximum(X - 1, 0)) + a - top) / Z * (X > 1); fh = np.exp(f(np.minimum(X + 1, E)) + a - top) / Z * (X < E - 1); tau = (G * fl + F * fh + F * St - s) / np.maximum(dens, 1e-300); live = ok & (np.minimum(F, G) > 1e-6); tmin = min(tmin, tau[live].min()); tmax = max(tmax, tau[live].max())
        steps.append((m, tau, np.minimum(F, G), dens)); lb = c * x + (top + np.log(Z))[:, 0]; lb -= lb.max()
    return (x, h, lb, steps[::-1], (J, ok, y, wt, e2, e)), tmin, tmax
def run(j):
    E, T, k, s, a, n = j; S, lo_, hi_ = setup(E, M.prices(k, T, s, np.random.default_rng(1)), n, a); lo, hi = 0.5, 1.0
    while not M.finite(hi, S, E, "own")[0]:
        lo = hi; hi *= 2
        if hi > 1e6: return np.inf, lo_, hi_
    while hi / lo > 1.03: m = (lo * hi)**0.5; lo, hi = (lo, m) if M.finite(m, S, E, "own")[0] else (m, hi)
    return hi, lo_, hi_
if __name__ == "__main__":
    t0 = time.time(); jobs = [(E, T, k, s, a, 20) for k, s in (("flat", 0.), ("noise", 3.), ("walk", 5.)) for a in (0., .5, 1., 2., 4.) for E, T in ((3, 100), (10, 100), (10, 400))]
    with Pool(12) as P: out = P.map(run, jobs, chunksize=1)
    for j, o in zip(jobs, out): print("E %3g T %4d %-6s %3g kink %.1f: C = %.1f, tau %.2f to %.2f" % (*j[:5], *o))
    print("%.0f s" % (time.time() - t0))
