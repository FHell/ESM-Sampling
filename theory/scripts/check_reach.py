"""Far followers without far work (theory/18_reach.md). Uses the states and energies of barrier/scripts/local_dirs.py (experiment E53).

  python -I theory/scripts/check_reach.py common STATE [STEPS]   K_t when a store has its own followers within h hops and shares q common responses,
                                                                 the same for all stores of a region, for the rest of the grid
  python -I theory/scripts/check_reach.py solve STATE            conjugate gradients for the year: steps exact, then one chain per store node in the
                                                                 Schur complement of the levels (followers anywhere, two solves of the steps per iteration)
STATE: n40:H32, n76:H32, n256:H31. Half a minute to two minutes.
"""
import os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT + "/barrier/scripts"); os.chdir(ROOT)
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
import local_dirs as ld

T = ld.T; mode, state = sys.argv[1:3]; t0 = time.time(); c = ld.Case(state); nodes = np.unique(c.sn); blocks = ld.by_node(c)
stat = lambda K: " / ".join(f"{v:6.3g}" for v in ld.stat(K))


def full(t):
    """inside energy, energy F of the level changes with followers anywhere, and the response Y (one column per store node, unit injection)"""
    H = c.XX(t); d = 1 / np.sqrt(np.diag(H)); C = c.Cd[nodes] * c.wr[nodes, t][:, None]
    Y = -d[:, None] * sl.cho_solve(sl.cho_factor(H * d[:, None] * d), d[:, None] * C.T); E = np.diag(c.wr[nodes, t]) + C @ Y
    j = np.searchsorted(nodes, c.sn); g = c.sl[:, t]; F = E[np.ix_(j, j)] * g[:, None] * g; F = (F + F.T) / 2; F[np.arange(c.nq), np.arange(c.nq)] += c.ws[:, t]
    return H, F, Y, C


def top(F, B):
    d = 1 / np.sqrt(np.diag(F)); Li = sl.solve_triangular(np.linalg.cholesky(F * d[:, None] * d), np.eye(len(F)), lower=True)
    M = Li @ (B * d[:, None] * d) @ Li.T; return sl.eigh((M + M.T) / 2, eigvals_only=True, subset_by_index=[len(F) - 1, len(F) - 1])[0]


if mode == "common":
    steps = np.linspace(0, T - 1, int(sys.argv[3]) if len(sys.argv) > 3 else 40).astype(int); near = {h: [c.region((b[0],), h) for b in blocks] for h in (1, 2)}
    Z = linkage(squareform(np.where(np.eye(len(nodes)), 0, c.hop[np.ix_(nodes, nodes)] + 0.)), "average"); parts = {m: cut_tree(Z, max(1, round(len(nodes) / m)))[:, 0] for m in (8, 16, 32)}
    wide = {}                                                                # followers: the whole region of the store and everything within 2 hops of it
    for m, lab in parts.items(): u = {a: c.region(sum((blocks[i] for i in np.where(lab == a)[0]), ()), 2) for a in np.unique(lab)}; wide[m] = [u[a] for a in lab]
    K = {}
    for t in steps:
        H, F, Y, C = full(t); g = c.sl[:, t]; EY = Y.T @ H @ Y
        def energy(h, phi, lab):
            B = np.zeros_like(F)
            for i, b in enumerate(blocks):
                b = np.array(b); X = near[h][i] if h in near else wide[h[1]][i]; HX = H[np.ix_(X, X)]
                if phi is None: A, r = HX, C[i, X]
                else: f = phi[lab[i]]; A = np.block([[HX, H[X] @ f], [f.T @ H[:, X], f.T @ H @ f]]); r = np.r_[C[i, X], C[i] @ f]
                s = 1 / np.sqrt(np.diag(A)); e = c.wr[nodes[i], t] - (s * r) @ np.linalg.lstsq(A * s[:, None] * s, s * r, rcond=1e-13)[0]
                q = e * np.outer(g[b], g[b]); q[np.arange(len(b)), np.arange(len(b))] += c.ws[b, t]; B[np.ix_(b, b)] = q
            return top(F, B)
        B = np.zeros_like(F)
        for b in blocks: B[np.ix_(b, b)] = F[np.ix_(b, b)]
        K.setdefault("followers anywhere", []).append(top(F, B)); K.setdefault("followers within 2 hops only", []).append(energy(2, None, None))
        for m, lab in parts.items():
            for q in (1, 2, 4):
                phi = {}
                for a in np.unique(lab):                                    # the q leading responses of the region, in the energy of the step
                    i = np.where(lab == a)[0]; s = 1 / np.sqrt(np.diag(EY)[i]); w, v = np.linalg.eigh(EY[np.ix_(i, i)] * s[:, None] * s); f = Y[:, i] @ (s[:, None] * v[:, ::-1][:, :q]); phi[a] = f / np.sqrt((f * (H @ f)).sum(0))
                for h in (2, ("region", m)):
                    if m == 16 or h != 2: K.setdefault(f"{'own followers within 2 hops' if h == 2 else f'followers in the region + 2 hops ({np.mean([len(x) for x in wide[m]]):.0f})'} + {q} common, {len(phi):3d} regions of at most {np.bincount(lab).max():3d} store nodes", []).append(energy(h, phi, lab))
            K.setdefault(f"followers in the region + 2 hops ({np.mean([len(x) for x in wide[m]]):.0f} coordinates) only, {len(phi):3d} regions", []).append(energy(("region", m), None, lab))
    print(f"{state}: N {c.N}, {c.nq} stores at {len(nodes)} nodes, {len(steps)} steps; K_t median / 90 % / largest")
    for k, v in K.items(): print(f"  {k:78s} {stat(v)}")
else:
    Y = ld.Year(c, blocks, 0); nX = Y.nX; q = [[] for _ in range(T)]; ext = np.array([i for b in blocks for i in b])
    Kt, pt = [], []
    for t in range(T):
        F = full(t)[1]; q[t] = sp.block_diag([sp.csr_matrix(F[np.ix_(b, b)]) for b in blocks])
        if t % (1 if c.N < 200 else 6) == 0: B = q[t].toarray(); B = B[np.ix_(np.argsort(ext), np.argsort(ext))]; Kt.append(top(F, B)); pt.append(top(B, F))
    S = Y.De.T @ sp.block_diag(q) @ Y.De + sp.diags(Y.E @ Y.lev); s = 1 / np.sqrt(S.diagonal()); fs = Y.factor(sp.diags(s) @ S @ sp.diags(s)); print(f"set-up {time.time() - t0:.0f} s; {len(Kt)} steps, median / 90 % / largest: K_t {stat(Kt)}, p_t {stat(pt)}; bound on the condition number {max(Kt) * max(pt):.0f}")
    def P(f):
        """inverse of G with the Schur complement of the levels replaced by its blocks per store node"""
        x = Y.steps(f[:nX]); e = Y.E.T @ (s * fs.solve(s * (Y.E @ (f[nX:] - Y.D.T @ (Y.XDt @ x))))); return np.r_[x - Y.steps(Y.XD @ (Y.D @ e)), e]
    Y.P = P; print(f"{state}: N {c.N}, unknowns {Y.n}; iterations to 1e-2, 1e-4, 1e-6, 1e-10 (error in the energy norm)")
    for name, b in Y.rhs().items():
        t1 = time.time(); x, err, res = Y.cg(b, most=300); print(f"  {name:10s}", [int(np.argmax(err <= z)) if (err <= z).any() else -1 for z in (1e-2, 1e-4, 1e-6, 1e-10)], f"  {(time.time() - t1) / len(res):.2f} s per iteration; |b - Gx| / |b| scaled {np.sqrt(((b - Y.G(x))**2 / Y.diag()).sum() / (b**2 / Y.diag()).sum()):.1e}")
print(f"{time.time() - t0:.0f} s")
