"""The memory of every quantity from pairs of chains with the same random numbers (theory/25 par. 25.6): corr_f(t) = E[D_0 D_t] / E[D_0^2] <= rms D_t / rms D_0, D_t = f(X_t) - f(Y_t), X_0 and Y_0 independent states in equilibrium.
Network and rounds of check_gauss_network.py. One long chain gives the correlations directly and the starting states; then PAIRS pairs of LEN rounds.
  python -I theory/scripts/check_memory_bound.py M T E K LONG A PAIRS LEN [shift] [scarce] [cold=Q] [thin=Z kw=K]      1 to 10 min
"""
import os, sys
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_gauss_network.py")).read()
for a, b in (("    X.append(obs @ x)", "    X.append(obs @ x); XX.append(x.copy())"), ("quiet = 0; warm = 0; xs = x;", "quiet = 0 if START is None else 9; warm = 0; x = x if START is None else START; xs = x;")): assert src.count(a) == 1; src = src.replace(a, b)
pos = sys.argv[1:9]; rest = sys.argv[9:]; M_, T_, E_, K_, LONG, A_, PAIRS, LEN = pos; PAIRS, LEN = int(PAIRS), int(LEN)
def run(rounds, seed, start): sys.argv = ["x", M_, T_, E_, K_, str(rounds), A_, "shift", str(seed)] + rest; g = dict(__name__="part", XX=[], START=start, print=lambda *a, **k: None); exec(compile(src, "check_gauss_network.py", "exec"), g); return np.array(g["XX"]), g["obs"], g["names"], np.array(g["acc"])
X, obs, names, acc = run(int(LONG), 1, None); X = X[len(X) // 8:]; sd = X.std(0) + 1e-12; F = np.c_[X @ obs.T, X]; F = (F - F.mean(0)) / (F.std(0) + 1e-12); L = np.arange(LEN + 1)
C = np.array([(F[:len(F) - t] * F[t:]).mean(0) for t in L]); q = len(names)
pick = np.linspace(0, len(X) - 1, 2 * PAIRS).astype(int); D = []; one = 0
for i in range(PAIRS):
    a, b = X[pick[i]], X[pick[i + PAIRS]]; (P, _, _, u), (Q, _, _, v) = run(LEN, 100 + i, a.copy()), run(LEN, 100 + i, b.copy()); one += (u != v).sum(); d = np.r_[(a - b)[None], P - Q]; D.append(np.c_[d @ obs.T, d])
D = np.array(D); rms = (D**2).mean(0)**.5; sf = np.r_[(X @ obs.T).std(0), sd]; up = rms / (2**.5 * sf); ident = (D[:, :1] * D).mean(0) / (2 * sf**2)          # normalised with the known spread: less scatter than rms of few starts
show = [v for v in (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if v <= LEN]; row = lambda nm, y: print(f"   {nm:34s}" + " ".join(f"{y[v]:7.3f}" for v in show))
print(f"{' '.join(pos + rest)}: {X.shape[1]} coordinates, long chain accepted {acc.mean():.3f}, {PAIRS} pairs, only one of the two draws accepted {one} times in {PAIRS * LEN} rounds"); print("   round" + " " * 29 + " ".join(f"{v:7d}" for v in show))
for i, nm in enumerate(names): row(nm + ", correlation", C[:, i]); row("   from the pairs, identity", ident[:, i]); row("   from the pairs, bound", up[:, i])
row("all coordinates, mean |correlation|", np.abs(C[:, q:]).mean(1)); row("   rms of the correlations", (C[:, q:]**2).mean(1)**.5); row("   mean from the identity", ident[:, q:].mean(1)); row("   bound, rms over coordinates", (up[:, q:]**2).mean(1)**.5); row("   mean correlation", C[:, q:].mean(1))
tau = lambda c: 1 + 2 * c[1:].sum(0); w = C.copy(); print("   integrated time, measured by batches / bound 1 + 2 sum over the window:", ", ".join(f"{nm} {(lambda x: len(x) // 16 * x[:len(x) // 16 * 16].reshape(16, -1).mean(1).var() / x.var())(F[:, i]):.0f} / {tau(up[:, i]):.0f}" for i, nm in enumerate(names)), f"; coordinates, median and 99 % of the bound {np.median(tau(up[:, q:])):.0f}, {np.quantile(tau(up[:, q:]), .99):.0f}")
# how much does one pair say? mean over all coordinates, or over one kind, of the integrated time, pair by pair
sc = 2 * sd**2; per = (D[:, :1, q:] * D[:, :, q:] / sc).mean(2); own = per / per[:, :1]; t1 = 1 + 2 * own[:, 1:].sum(1); rm = ((D[:, :, q:]**2 / sc).mean(2))**.5; e1 = [int(np.argmax(r < r[0] / np.e)) for r in rm]
ti = 1 + 2 * (D[:, :1, q:] * D[:, 1:, q:] / sc).mean(0).sum(0)
print(f"   mean integrated time of all coordinates: {t1.mean():.1f}, one pair scatters by {t1.std():.1f}; the distance falls by e in {np.mean(e1):.0f} rounds, one pair scatters by {np.std(e1):.1f}; by coordinate, median {np.median(ti):.0f}, slowest hundredth {np.quantile(ti, .99):.0f}")
