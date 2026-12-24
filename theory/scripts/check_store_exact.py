"""Independent of check_store_bound.py: the constant C itself, for all functions, for paths of 3 or 4 levels, as an eigenvalue on a grid (theory/21).

Var f <= C E[ u_e0^2 (shift f)^2 + sum_s u_s^2 (d/dd_s f)^2 ];  levels on cell centres in [0,E], |step| <= 1, d/dd_s moves all levels after s.
  python -I theory/scripts/check_store_exact.py E STEPS CELLS THETA
"""
import sys, itertools, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
E, T, c, th = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); n = int(round(E * c)); d = 1 / c; p = th * np.random.default_rng(3).normal(size=T)
G = np.stack(np.meshgrid(*[np.arange(n)] * (T + 1), indexing="ij"), -1).reshape(-1, T + 1); D = np.diff(G, axis=1); G = G[(np.abs(D) < c).all(1)]; D = np.diff(G, axis=1)
w = np.exp(-(D * p).sum(1) * d); w /= w.sum(); key = {tuple(g): i for i, g in enumerate(G)}; N = len(G); I, J, W = [], [], []
for s in range(-1, T):                                                       # s = -1: all levels up by one cell; s >= 0: the levels after s
    up = G.copy(); up[:, s + 1:] += 1; to = np.array([key.get(tuple(g), -1) for g in up]); i = np.where(to >= 0)[0]; j = to[i]
    x = (G[i, 0] + 1.) * d if s < 0 else (D[i, s] + .5 + c) * d; u = np.minimum(x, (E if s < 0 else 2.) - x)
    g = np.sqrt(w[i] * w[j]); I.append(i); J.append(j); W.append(g / g.sum() * np.maximum(u, 0)**2 / d**2)   # g.sum() < 1: moves lost at the walls of the grid
I, J, W = map(np.concatenate, (I, J, W)); L = sp.coo_matrix((np.r_[W, W, -W, -W], (np.r_[I, J, I, J], np.r_[I, J, J, I])), (N, N)).tocsc(); r = 1 / np.sqrt(w); A = sp.diags(r) @ L @ sp.diags(r)
# without the walls' correction a coarse grid overstates C by about (1 - 1/(E CELLS))^-STEPS
mu = np.sort(sla.eigsh(A.tocsc(), k=3, sigma=-1e-3, which="LM", return_eigenvectors=False)); print(f"E {E:g}, {T} steps, {c} cells, prices {th:g}: {N} points, C = {1 / mu[1]:.2f} (zero eigenvalue {mu[0]:.1e})")
