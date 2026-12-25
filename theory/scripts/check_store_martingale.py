"""theory/31 par. 31.18: one store, linear costs, power 1, levels in [0, E]: the constant C in  Var h <= 8 C E grad h' G_p(x)^-1 grad h,  G_p(v) = sum (v_t+1 - v_t)^2 (1/e+^2 + 1/e-^2) + sum p_t(x) v_t^2 / u_t^2 (both walls).
Martingale along the year: v' = tau v + c sqrt(om), tau = d x'/d x at fixed quantile of x' given x. The value function of max E G_p(v) - C E sum c^2 over adapted c is W_t(x) v^2 (backward recursion). One step: Var phi <= 8 E om phi'^2 with
1/om = 1/w^2 + 2 (e2 + P) / C, w = min(F, 1 - F) / f, e2 = 1/e+^2 + 1/e-^2, P = p'/u'^2 + W', if min(F, 1 - F) x integral from the median of (e2 + P) / f <= C / 2 (Muckenhoupt). C by bisection.
rule: weight p of a level limit: 0, 1, or ownL = min(1, L e^2 / u^2), L = 1 if left out, near = 1 for rooms below 1/4 of a step, else 0, or one per cell of scale a (set=cells, see finite_cell), e the smaller room of the change into the level.
   python -I check_store_martingale.py [n=20 cells per unit] [seed=1] [set=size|price|often|cells|near]      (about a minute)"""
import sys, time, numpy as np
from multiprocessing import Pool
def setup(E, prices, n):
    "per step: cells x' of the window of x, law of x' given x, tau, w, e2, rooms; all from logarithms, window by window"
    N = round(E * n); h = 1 / n; x = (np.arange(N) + 0.5) * h; X = x[:, None]; J = np.arange(N)[:, None] + np.arange(-n, n + 1)[None]; ok = (J >= 0) & (J < N); J = np.clip(J, 0, N - 1); d = x[J] - X
    half = np.abs(np.abs(d) - 1) < 1e-9; y = np.where(half, x[J] - np.sign(d) * h / 4, x[J]); wt = np.where(half, 0.5, 1.0) * ok * h; d = y - X; ep, em = 1 - d, 1 + d; e2 = 1 / ep**2 + 1 / em**2; e = np.minimum(ep, em)
    lb = np.zeros(N); steps = []
    for c in prices[::-1]:
        la = -c * x + lb; f = lambda q: np.interp(q, x, la); L = f(y); top = np.where(ok, L, -np.inf).max(1, keepdims=True); m = np.exp(L - top) * wt; Z = m.sum(1, keepdims=True); m = m / Z; F = np.cumsum(m, 1) - m / 2; G = np.cumsum(m[:, ::-1], 1)[:, ::-1] - m / 2      # both tails, no differences
        dens = np.exp(L - top) / Z; tau = np.clip(G * np.exp(f(np.maximum(X - 1, 0)) - L) * (X > 1) + F * np.exp(f(np.minimum(X + 1, E)) - L) * (X < E - 1), 0, 1); tail = np.minimum(F, G)
        steps.append((m, tau, tail, dens)); lb = c * x + (top + np.log(Z))[:, 0]; lb -= lb.max()
    return x, h, lb, steps[::-1], (J, ok, y, wt, e2, e)
def inner(q, F, wt, dens, live):
    "min(F, 1 - F)(x) times the integral of q / f from the median to x"
    r = np.where(live, q * wt / np.maximum(dens, 1e-300), 0.0); left = F < 0.5; R = np.cumsum(np.where(left, 0, r), -1); Lq = np.cumsum(np.where(left, r, 0)[..., ::-1], -1)[..., ::-1]; return np.where(left, Lq, R)
def finite(C, S, E, rule):
    x, h, lb, steps, (J, ok, y, wt, e2, e) = S; W = np.zeros(len(x)); top = 0.0; g = 0.0
    for u in (y, E - y): g = g + (float(rule) if rule in "01" else (u < 0.25) * 1.0 if rule == "near" else np.minimum(1, float(rule[3:] or 1) * e**2 / u**2)) / u**2
    for m, tau, tail, dens in steps[::-1]:
        P = g + W[J]; live = ok & (tail > 1e-13); F = np.cumsum(m, 1) - m / 2; w = tail / np.maximum(dens, 1e-300)
        if np.any((inner(e2 + P, F, wt, dens, live) * tail)[live] > C / 2): return False, top
        den = C / np.maximum(w, 1e-300)**2 + e2 + P; W = np.sum(np.where(live, m * (e2 * (1 - tau)**2 + P * tau**2 + (P * tau - e2 * (1 - tau))**2 / den), 0), 1)
        if not np.all(np.isfinite(W)) or W.max() > 1e9: return False, top
        top = max(top, W.max())
    b = np.exp(lb - lb.max()); b /= b.sum(); F = np.cumsum(b) - b / 2; G = np.cumsum(b[::-1])[::-1] - b / 2; t = np.minimum(F, G); live = t > 1e-13; g0 = (1 / x**2 + 1 / (E - x)**2) * (rule != "0")
    return not np.any((inner(W + g0, F, h, b / h, live) * t)[live] > C / 2), top
def finite_cell(C, S, E, a, both=False):
    "one variable per cell of scale a: a flag comes up with the chance min(1, e^2 / a^2) per step; the next level with room in [a, 2a) (lowest scale: below 2a) then counts 1 / a^2 and takes the flag down. W per flag"
    x, h, lb, steps, (J, ok, y, wt, e2, e) = S; W = np.zeros((2, len(x))); a, low = a; q = np.minimum(1, e**2 / a**2); hit = (y < 2 * a) & ((y >= a) | low)
    for m, tau, tail, dens in steps[::-1]:
        P1 = np.where(hit, 1 / a**2 + W[0][J], W[1][J]); live = ok & (tail > 1e-13); F = np.cumsum(m, 1) - m / 2; w = tail / np.maximum(dens, 1e-300); New = np.empty_like(W)
        for fl, P in ((1, P1), (0, q * P1 + (1 - q) * W[0][J])):
            if np.any((inner(e2 + P, F, wt, dens, live) * tail)[live] > C / 2): return False, 0
            den = C / np.maximum(w, 1e-300)**2 + e2 + P; New[fl] = np.sum(np.where(live, m * (e2 * (1 - tau)**2 + P * tau**2 + (P * tau - e2 * (1 - tau))**2 / den), 0), 1)
        W = New
        if not np.all(np.isfinite(W)) or W.max() > 1e9: return False, 0
    b = np.exp(lb - lb.max()); b /= b.sum(); F = np.cumsum(b) - b / 2; G = np.cumsum(b[::-1])[::-1] - b / 2; t = np.minimum(F, G); live = t > 1e-13; P = np.where((x < 2 * a) & ((x >= a) | low), 1 / a**2 + W[0], W[1])
    return not np.any((inner(P, F, h, b / h, live) * t)[live] > C / 2), 0
def constant(E, prices, rule, n):
    S = setup(E, prices, n); lo, hi = 0.5, 1.0
    if isinstance(rule, tuple): test = lambda C: finite_cell(C, S, E, rule)
    else: test = lambda C: finite(C, S, E, rule)
    while not test(hi)[0]:
        lo = hi; hi *= 2
        if hi > 1e6: return np.inf
    while hi / lo > 1.03: m = (lo * hi)**0.5; lo, hi = (lo, m) if test(m)[0] else (m, hi)
    return hi
def prices(kind, T, a, rng):
    t = np.arange(T); return a * {"flat": lambda: 0.0 * t, "noise": lambda: rng.standard_normal(T), "waves": lambda: np.sin(2 * np.pi * t / 24), "season": lambda: np.sin(2 * np.pi * t / T), "blocks": lambda: rng.standard_normal(T // 20 + 1)[t // 20], "walk": lambda: np.cumsum(rng.standard_normal(T)) / T**0.5}[kind]()
def run(j): E, T, k, a, r, n, s = j; return constant(E, prices(k, T, a, np.random.default_rng(s)), r, n)
if __name__ == "__main__":
    arg = dict(a.split("=") for a in sys.argv[1:] if "=" in a); n0 = int(arg.get("n", 20)); s0 = int(arg.get("seed", 1)); t0 = time.time(); kinds = ("noise", "waves", "season", "blocks", "walk")
    if arg.get("set", "size") == "size": rows = [((E, T, "flat", 0.0, r), [n0]) for E, T in ((3, 100), (3, 400), (10, 100), (10, 400), (30, 400)) for r in ("0", "own", "1")] + [((E, 200, k, a, "own"), [n0]) for k in kinds for a in (1.0, 5.0) for E in (3, 10)]
    elif arg["set"] == "often": rows = [((E, 200, k, a, r), [n0]) for E in (10, 30) for k, a in (("flat", 0.0), ("noise", 3.0)) for r in ("own", "own3", "own10", "own30", "own100", "1")]
    elif arg["set"] == "near": rows = [((E, T, k, a, "near"), [n0, 2 * n0, 4 * n0]) for E, T in ((3, 200), (10, 200), (10, 800)) for k, a in (("flat", 0.0), ("noise", 1.0), ("noise", 5.0), ("waves", 5.0), ("waves", 20.0), ("season", 5.0), ("blocks", 5.0), ("walk", 5.0))]
    elif arg["set"] == "cells":
        cs = [(E, T, k, a) for E, T in ((3, 200), (10, 200), (10, 800), (30, 800)) for k, a in (("flat", 0.0), ("noise", 1.0), ("noise", 5.0), ("waves", 1.0), ("waves", 5.0), ("waves", 20.0), ("season", 5.0), ("blocks", 5.0), ("walk", 5.0))]
        sc = [(2.0**j, j == -3) for j in range(-3, 5)]; jobs = [(*c, r, n0, s0) for c in cs for r in sc if 2 * r[0] <= c[0]]
        with Pool(14) as P: out = dict(zip(jobs, P.map(run, jobs, chunksize=1)))
        for c in cs: print("E %3g T %4d %-7s strength %3g one per cell, a = 1/8, 1/4, ...: C = %s" % (*c, "  ".join("%.1f" % out[(*c, r, n0, s0)] for r in sc if 2 * r[0] <= c[0])))
        print("%.0f s" % (time.time() - t0)); sys.exit()
    else: rows = [((E, 100, k, a, "own"), [10, 20, 40, 80]) for E in (3,) for k, a in (("flat", 0.0), ("noise", 1.0), ("noise", 5.0), ("waves", 5.0), ("blocks", 5.0), ("walk", 5.0))]
    jobs = [(*c, n, s0) for c, ns in rows for n in ns]
    with Pool(12) as P: out = iter(P.map(run, jobs, chunksize=1))
    for c, ns in rows: print("E %3g T %4d %-7s strength %3g rule %-6s n = %s: C = %s" % (*c, ns, "  ".join("%.1f" % next(out) for _ in ns)))
    print("%.0f s" % (time.time() - t0))
