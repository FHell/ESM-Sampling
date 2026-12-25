"""Zones of the grid as a coarse space on top of the groups of stores in the preconditioner of the rounds (theory/18 par. 18.7), on level systems S = D'FD + lam of single states.
Groups of stores by coupling (check_regions.py, here fast enough for 4 000 stores); per zone and step one vector: 1 / (F_ii(t) + F_ii(t-1) + lam_i(t)) on the stores of the zone, 0 elsewhere. The coarse matrix is a chain
in time with r x r blocks, solved exactly, and used as deflation (P = (1 - QS) M^-1, start Q b). Iterations by the rule of the prototype (last three together below 0.1).
  (add `large`: only the last lines)
  python -I theory/scripts/check_coarse.py year DIR                          DIR of extract_levels.jl (365 steps; 256 nodes: 3 minutes, 8 threads)
  python -I theory/scripts/check_coarse.py window DIR SERIES.h5 [STEPS 250:298]   DIR of the other session's store_modes.jl (F_<t>.f32, 1 730 nodes: 1 minute, 8 GB), closed to a ring
Last lines: all reservoirs and pumped stores in one group, whatever their coupling, the others by coupling."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_regions as cr
class Year:
    def __init__(s, d): S = cr.Sys(d); s.F = S.F.astype(np.float32); s.lam, s.rhs, s.T, s.n, s.node, s.hop, s.car, s.p = S.lam, S.rhs, S.T, S.n, S.node, S.hop, S.car, S.p; s.d = np.einsum('tii->ti', S.F); s.built = [np.nonzero(S.reg4 == r)[0] for r in range(S.reg4.max() + 1)]
    def D(s, e): return e - np.roll(e, -1, 0)
    def Dt(s, f): return f - np.roll(f, 1, 0)
    def mul(s, e): return s.Dt(np.matmul(s.F, s.D(e)[..., None].astype(np.float32))[..., 0].astype(float)) + s.lam * e
class Window(Year):
    def __init__(s, d, h5, steps):
        import h5py; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import shortest_path
        tab = [l.split() for l in open(d + "/stores.txt")][1:]; s.node = np.array([int(r[0]) - 1 for r in tab]); s.car = np.array([r[1] for r in tab]); s.p = np.array([float(r[2]) for r in tab]); blk = np.array([int(r[4]) for r in tab]); s.built = [np.nonzero(blk == i)[0] for i in np.unique(blk)]
        s.n, s.T = len(tab), len(steps); s.F = np.stack([np.fromfile(f"{d}/F_{t}.f32", np.float32).reshape(s.n, s.n) for t in steps]); e = np.arange(s.n); s.F[:, e, e] += np.fromfile(d + "/walls.f64").reshape(-1, s.n)[:s.T].astype(np.float32); s.lam = np.fromfile(d + "/limits.f64").reshape(-1, s.n)[:s.T]
        for t in range(s.T): s.F[t] = (s.F[t] + s.F[t].T) / 2
        s.d = np.einsum('tii->ti', s.F).astype(float); f = h5py.File(h5); a, b = f['network/line_bus0'][:].astype(int), f['network/line_bus1'][:].astype(int); N = len(f['network/x']); s.hop = np.minimum(shortest_path(coo_matrix((np.ones(len(a)), (a, b)), shape=(N, N)), directed=False, unweighted=True), 200).astype(int)
        rng = np.random.default_rng(1); xi = rng.normal(size=(s.T, s.n)); y = np.empty_like(xi)      # right-hand side as a round has it: the noise of S
        for t in range(s.T): q = 1 / np.sqrt(s.d[t]); y[t] = np.linalg.cholesky(s.F[t].astype(float) * q * q[:, None] + 1e-6 * np.eye(s.n)) @ xi[t] / q
        s.rhs = s.Dt(y) + np.sqrt(s.lam) * rng.normal(size=xi.shape)
def group(A, cap, least):
    """as cr.group, with the best partner of every group kept"""
    K = len(A); M = A.astype(np.float32).copy(); np.fill_diagonal(M, 0); size = np.ones(K, np.float32); lab = [[i] for i in range(K)]; on = np.ones(K, bool); Q = M.copy(); np.fill_diagonal(Q, -1); rm = Q.argmax(1); rv = Q[np.arange(K), rm]
    while True:
        i = int(rv.argmax())
        if rv[i] <= least: return [np.array(sorted(lab[i])) for i in np.nonzero(on)[0]]
        j = int(rm[i]); lab[i] += lab[j]; M[i] += M[j]; M[:, i] = M[i]; M[j] = 0; M[:, j] = 0; size[i] += size[j]; on[j] = False; M[i, i] = 0
        row = np.where(on & (size + size[i] <= cap), M[i] / np.sqrt(size * size[i]), -1); row[i] = -1; Q[i] = row; Q[:, i] = row; Q[j] = -1; Q[:, j] = -1; rv[j] = -1; rm[i] = row.argmax(); rv[i] = row[rm[i]]
        up = on & (row > rv); up[i] = False; rm[up] = i; rv[up] = row[up]
        for b in np.nonzero(on & ((rm == j) | ((rm == i) & (row < rv))))[0]:
            if b != i: rm[b] = Q[b].argmax(); rv[b] = Q[b, rm[b]]
class Groups:      # chains over the year, by size of the groups
    def __init__(s, S, p):
        s.c = []; lo = 0
        for hi in (1, 4, 16, 64, 999):
            q = [x for x in p if lo < len(x) <= hi]; lo = hi; q and s.c.append(cr.Chains(S, q))
    def __call__(s, r): return sum(c(r) for c in s.c)
def zones(S, r):
    Nd = np.unique(S.node); H = S.hop[np.ix_(Nd, Nd)].astype(float); w = np.array([(S.node == a).sum() for a in Nd]); s = [int(H.max(1).argmin())]
    while len(s) < min(r, len(Nd)): s.append(int(H[s].min(0).argmax()))
    for _ in range(5):
        lab = H[s].argmin(0); s = [int(np.nonzero(lab == j)[0][(H[np.ix_(lab == j, lab == j)] * w[lab == j]).sum(1).argmin()]) for j in range(len(s)) if (lab == j).any()]
    lab = H[s].argmin(0)[np.searchsorted(Nd, S.node)]; I = (lab[:, None] == np.unique(lab)[None]).astype(float); m = S.d + np.roll(S.d, 1, 0) + S.lam; Z = (1 / m)[..., None] * I; return Z / Z.max(1, keepdims=True)
class Coarse:
    def __init__(s, S, Z):      # Z: (T, n, r)
        s.S, s.Z, s.r = S, Z, Z.shape[2]; Zf = Z.astype(np.float32); FZ = np.matmul(S.F, Zf).astype(float); FZn = np.matmul(S.F, np.roll(Zf, -1, 0)).astype(float); Zt = Z.transpose(0, 2, 1); e = np.arange(s.r)
        dg = Zt @ FZ + np.roll(np.roll(Z, -1, 0).transpose(0, 2, 1) @ FZn, 1, 0) + Zt @ (S.lam[..., None] * Z); off = -(Zt @ FZn); dg[:, e, e] *= 1 + 1e-7; s.q = q = 1 / np.sqrt(dg[:, e, e]); dg *= q[:, :, None] * q[:, None, :]; off *= q[:, :, None] * np.roll(q, -1, 0)[:, None, :]; s.C = cr.CycTri(dg[:, None], off[:, None])
    def Q(s, r): c = s.C.solve(((s.Z.transpose(0, 2, 1) @ r[..., None])[..., 0] * s.q)[:, None, :, None])[:, 0, :, 0] * s.q; return (s.Z @ c[..., None])[..., 0]
def run(S, M, K, nm, most=500):
    t0 = time.time(); P = M if K is None else (lambda r: (lambda z: z - K.Q(S.mul(z)))(M(r))); r = S.rhs.copy() if K is None else S.rhs - S.mul(K.Q(S.rhs)); p, rz, al, be, g = 0, 1, [], [], []
    for i in range(most):
        z = P(r); new = (z * r).sum(); bt = new / rz if i else 0.; p = z + bt * p; rz = new; q = S.mul(p); a = rz / (p * q).sum(); r -= a * q; al.append(a); be.append(bt); g.append(a * rz)
        if i >= 3 and sum(g[-3:]) < .01: break
    n = len(al); T = np.diag([1 / al[i] + (be[i] / al[i - 1] if i else 0) for i in range(n)]); o = [be[i + 1]**.5 / al[i] for i in range(n - 1)]; w = np.linalg.eigvalsh(T + np.diag(o, 1) + np.diag(o, -1)); w = w[w > 1e-7]
    print(f"  {nm:62s} iterations {n:3d}; Ritz {np.round(w[:2], 3)} ... {np.round(w[-2:], 1)}; below 1/3: {(w < 1/3).sum()}, above 3: {(w > 3).sum()} ({time.time() - t0:.0f} s)", flush=True)
if __name__ == "__main__":
    S = Year(sys.argv[2]) if sys.argv[1] == "year" else Window(sys.argv[2], sys.argv[3], range(*map(int, (sys.argv[4] if len(sys.argv) > 4 and ":" in sys.argv[4] else "250:298").split(":")))); print(f"{S.n} stores, {S.T} steps", flush=True)
    G = {"as built": S.built}; every = [m for m in (24, S.T) if m <= S.T]
    for m in every:
        g = cr.coupling(S, steps=np.unique(np.linspace(0, S.T - 1, m).astype(int)))
        for cap, le in ((16, .02), (32, .002), (64, .002)): G[f"at most {cap}, {le}, chosen on {m} steps"] = group(g, cap, le)
    old = np.isin(S.car, ["hydro", "PHS"]); r = np.nonzero(~old)[0]; g = cr.coupling(S, steps=np.unique(np.linspace(0, S.T - 1, 24).astype(int)))
    for cap in (1, 16, 64): G[f"all {old.sum()} hydro, PHS together, others {cap}, 24 steps"] = [np.nonzero(old)[0]] + [r[q] for q in group(g[np.ix_(r, r)], cap, .002)]
    if "large" in sys.argv: G = {k: v for k, v in G.items() if "together" in k}
    Ks = [None] + [Coarse(S, zones(S, r)) for r in (8, 16, 32)]
    for nm, p in G.items(): M = Groups(S, p); [run(S, M, K, f"{nm} ({len(p)} blocks)" + (f" + {K.r} zones" if K else "")) for K in Ks]
