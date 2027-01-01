# theory/43 §43.5 (j): can every draw of hidden costs start from one and the same centre? (On this toy it gains nothing.) Linear program of check_kept_factor.py (R regions, T steps, wind, gas, storage, lines; capacities free), the solver of
# sectors/src/centre.jl in small: predictor and corrector of Mehrotra, one matrix a step. Counted: matrices until the centre at n/beta = 0.015 % of the cost (distance of distance x price from 1/beta below 0.01), after 1.5 and 0.15 %.
#   nothing: Mehrotra's start;  mean: centre without hidden costs, prices of the floors corrected by xi, at least a hundredth of what they were;  floor: centre at the lowest costs that can be drawn, every draw a surcharge on it
#     python3 -I theory/scripts/check_next_draw.py R T   (4 8: 7 s; 8 12: a minute)
import os; [os.environ.setdefault(k, "3") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import sys
import numpy as np
rng = np.random.default_rng(0); R, T = (int(a) for a in (sys.argv[1:3] or (8, 12))); tt = np.arange(T)
nv = 6; ny = nv * R * T; nK = 5 * R; n = ny + nK; iy = lambda v, r, t: v * R * T + r * T + t; iK = lambda c, r: ny + c * R + r
c = np.zeros(n); A = []; b = []; G = []; floor = np.zeros(nK, int)                  # A x = b, G x >= 0
load = 1 + 0.3 * np.sin(2 * np.pi * (tt / T - 0.4))[None] + 0.1 * rng.random((R, T)); wind = np.clip(0.4 + 0.35 * np.sin(2 * np.pi * (tt[None] / T + rng.random((R, 1)))) + 0.2 * rng.standard_normal((R, T)), 0.01, 1)
def limit(*entries): row = np.zeros(n); [row.__setitem__(i, v) for i, v in entries]; G.append(row)
for r in range(R):
    for k, x in enumerate((8 * (1 + 0.1 * rng.random()), 3, 1.5, 0.3, 1.0)): c[iK(k, r)] = x; floor[k * R + r] = len(G); limit((iK(k, r), 1))
    for t in range(T):
        c[iy(1, r, t)] = 1.5; a = np.zeros(n); a[iy(0, r, t)] = a[iy(1, r, t)] = a[iy(3, r, t)] = 1; a[iy(2, r, t)] = -1; a[iy(5, r, t)] -= 1; a[iy(5, (r - 1) % R, t)] += 1; A.append(a); b.append(load[r, t])
        a = np.zeros(n); a[iy(4, r, t)] += 1; a[iy(4, r, (t - 1) % T)] -= 1; a[iy(2, r, t)] = -0.95; a[iy(3, r, t)] = 1 / 0.95; A.append(a); b.append(0)
        for v, k, s in ((0, 0, wind[r, t]), (1, 1, 1), (2, 2, 1), (3, 2, 1), (4, 3, 1), (5, 4, 1)): limit((iK(k, r), s), (iy(v, r, t), -1)); limit((iy(v, r, t), 1), *([(iK(k, r), 1)] if v == 5 else []))
A, b, G = np.array(A), np.array(b), np.array(G); m, ne = len(G), len(A)
def kkt(D): return np.block([[(G.T * D) @ G + 1e-12 * np.eye(n), A.T], [A, np.zeros((ne, ne))]])
def nothing(c):
    M = kkt(np.ones(m)); x = np.linalg.solve(M, np.concatenate([np.zeros(n), b]))[:n]; d = np.linalg.solve(M, np.concatenate([c, np.zeros(ne)])); s, z = G @ x, G @ d[:n]
    return x, d[n:], np.maximum(abs(s), max(abs(s).mean(), 1)), np.maximum(abs(z), max(abs(z).mean(), 1e-3))
def run(c, start, mus):
    x, y, s, z = (a.copy() for a in start); out = []; its = 0
    for mu in mus:
        for _ in range(200):
            rd, rp, rg = c - A.T @ y - G.T @ z, b - A @ x, s - G @ x; comp = s @ z / m
            if max(abs(rd).max(), abs(rp).max(), abs(rg).max()) < 1e-7 and np.linalg.norm(s * z / mu - 1) < 1e-2: break
            M = kkt(z / s); Mi = np.linalg.inv(M); its += 1
            def step(t, corr):
                w = (t - corr - s * z) / s + z / s * rg; q = np.concatenate([G.T @ w - rd, rp]); d = Mi @ q; d += Mi @ (q - M @ d); d += Mi @ (q - M @ d); ds = G @ d[:n] - rg; return d[:n], -d[n:], ds, (t - corr - s * z - z * ds) / s
            most = lambda a, da: min(1.0, float(np.min(np.where(da < 0, -a / np.where(da < 0, da, -1), np.inf)))); d = step(0.0 if comp > 1.5 * mu else mu, 0.0)
            if comp > 1.5 * mu: ap, ad = most(s, d[2]), most(z, d[3]); aff = (s + ap * d[2]) @ (z + ad * d[3]) / m; d = step(max(mu, comp * np.clip((aff / comp) ** 3, 1e-3, 1)), d[2] * d[3])
            ap, ad = min(1, 0.995 * most(s, d[2])), min(1, 0.995 * most(z, d[3])); x += ap * d[0]; s += ap * d[2]; y += ad * d[1]; z += ad * d[3]
        else: return out + ["no end"], None
        out.append(its); its = 0
    return out, (x, y, s, z)
def centres(c, start, shares): cost = BEST; return run(c, start, [q * cost / m for q in shares])
out, last = run(c, nothing(c), [1e-6]); BEST = c @ last[0]; cold = (0.015, 0.0015, 0.00015); cap = c[ny:].copy()
base, B0 = centres(c, nothing(c), cold[:1]); _, B1 = centres(c, B0, cold[1:2]); print(f"{n} variables, {m} limits, {nK} capacities; capital {cap @ last[0][ny:] / BEST:.0%} of the cost; without hidden costs, from nothing: {centres(c, nothing(c), cold)[0]} matrices")
for sigma in (0.1, 0.2):
    xi = [sigma * cap * np.clip(rng.standard_normal(nK), -2.5, 2.5) for _ in range(6)]; low = c.copy(); low[ny:] = cap * (1 - 2.5 * sigma); _, L0 = centres(low, nothing(low), cold[:1]); _, L1 = centres(low, L0, cold[1:2]); tab = {}
    def note(name, res, out): tab.setdefault(name, []).append(res[0]); assert res[1] is None or abs(c_ @ res[1][0] / ref - 1) < 1e-4, name
    for e in xi:
        c_ = c.copy(); c_[ny:] += e; r_ = centres(c_, nothing(c_), cold); ref = c_ @ r_[1][0]; note("nothing", r_, 0); note("nothing, straight to the end", centres(c_, nothing(c_), cold[2:]), 0)
        for name, S, old in (("mean, 1.5 %", B0, c), ("mean, 0.15 %", B1, c), ("floor, 1.5 %", L0, low), ("floor, 0.15 %", L1, low)):
            x, y, s, z = (a.copy() for a in S); z[floor] = np.maximum(z[floor] + (c_ - old)[ny:], z[floor] / 100); i = int("0.15" in name); note(name + ", then as before", centres(c_, (x, y, s, z), cold[i:]), 0); note(name + ", straight to the end", centres(c_, (x, y, s, z), cold[2:]), 0)
    print(f"hidden costs of {sigma:.0%}; matrices per draw, mean of 6 (most)"); [print(f"   {k:36s} {np.mean([sum(v) for v in t]):5.1f} ({max(sum(v) for v in t)})   {t[0]}") for k, t in tab.items()]
