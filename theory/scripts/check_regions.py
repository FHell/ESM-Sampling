"""Regions for the preconditioner of the rounds (theory/18 par. 18.5, X26), on the level systems written by extract_levels.jl: S = D'FD + lam, F_t the energy of the level changes of all stores in step t.
Preconditioner: chains over the year, one joint block per region. Regions as built (hops), or stores joined by their coupling in the worst step, chosen on one system and used on another.
Iterations of conjugate gradients to a true error of 0.1 in the energy norm, and by the prototype's stopping rule (last three together below 0.1).
  python -I theory/scripts/check_regions.py DIR [CHOSEN_ON_DIR] [bound] [soft] [few]     few: how few steps the choice needs, evenly spaced or picked by the solver's own soft directions, up to 10 minutes at 256 nodes; soft: what the softest directions are; bound: Prop. 32 step by step; 10 s to 3 minutes
"""
import sys, os, time
import numpy as np
class Sys:
    def __init__(s, d):
        s.lam = np.fromfile(d + "/lam.f64").reshape(-1, len(open(d + "/stores.txt").readlines())); s.T, s.n = s.lam.shape; s.rhs = np.fromfile(d + "/rhs.f64").reshape(s.T, s.n); s.F = np.fromfile(d + "/F.f64").reshape(s.T, s.n, s.n)
        s.F = (s.F + s.F.transpose(0, 2, 1)) / 2
        tab = [l.split() for l in open(d + "/stores.txt")]; s.node = np.array([int(r[0]) - 1 for r in tab]); s.car = np.array([r[1] for r in tab]); s.p = np.array([float(r[2]) for r in tab]); s.h = np.array([float(r[3]) for r in tab]); s.reg4 = np.array([int(r[4]) - 1 for r in tab])
        N = int(np.fromfile(d + "/hop.i64", np.int64).size**.5); s.hop = np.fromfile(d + "/hop.i64", np.int64).reshape(N, N)
    def D(s, e): return e - np.roll(e, -1, 0)                      # d_t = e_t - e_{t+1}
    def Dt(s, f): return f - np.roll(f, 1, 0)
def mul_fast(s, e): return s.Dt(np.matmul(s.F, s.D(e)[..., None])[..., 0]) + s.lam * e
class CycTri:
    """batch of cyclic block tridiagonal SPD systems: diag (T,R,b,b), off (T,R,b,b) = block (t, t+1)"""
    def __init__(s, dg, off):
        T = len(dg); s.T = T; b = dg.shape[-1]; s.Li = np.empty_like(dg[:-1]); s.G = np.empty_like(dg[:-1]); s.off = off; X = np.zeros((T - 1,) + dg.shape[1:]); X[T - 2] += off[T - 2]; X[0] += off[T - 1].swapaxes(-1, -2)      # columns: coupling to the last block
        C = dg[0]
        for t in range(T - 1):
            if t: C = dg[t] - off[t - 1].swapaxes(-1, -2) @ s.G[t - 1]
            s.Li[t] = np.linalg.inv((C + C.swapaxes(-1, -2)) / 2); s.G[t] = s.Li[t] @ off[t]
        s.X0 = X; s.B = s._tri(X); C = dg[T - 1] - np.einsum('trji,trjk->rik', X, s.B); s.Ce = np.linalg.inv((C + C.swapaxes(-1, -2)) / 2)
    def _tri(s, r):
        y = r.copy(); T = s.T
        for t in range(1, T - 1): y[t] = r[t] - s.G[t - 1].swapaxes(-1, -2) @ y[t - 1]
        y[T - 2] = s.Li[T - 2] @ y[T - 2]
        for t in range(T - 3, -1, -1): y[t] = s.Li[t] @ y[t] - s.G[t] @ y[t + 1]
        return y
    def solve(s, r):
        y = s._tri(r[:-1]); z = s.Ce @ (r[-1] - np.einsum('trji,trjk->rik', s.X0, y)); return np.concatenate([y - s.B @ z, z[None]])
class Chains:
    def __init__(s, S, parts, F=None, lam=None):
        F = S.F if F is None else F; lam = S.lam if lam is None else lam; b = max(map(len, parts)); R = len(parts); T = S.T if hasattr(S, 'T') else len(F); s.idx = np.full((R, b), -1)
        for r, p in enumerate(parts): s.idx[r, :len(p)] = p
        s.ok = s.idx >= 0; i = np.where(s.ok, s.idx, 0); m = (s.ok[:, :, None] & s.ok[:, None, :]); B = (F[:, i[:, :, None], i[:, None, :]] * m).astype(float)
        dg = B + np.roll(B, 1, 0); e = np.arange(b); dg[:, :, e, e] += np.where(s.ok, lam[:, i], 1.); s.i = i; s.C = CycTri(dg, -B); s.n = lam.shape[1]
    def __call__(s, r):
        y = s.C.solve((r[:, s.i] * s.ok)[..., None])[..., 0]; z = np.zeros((len(r), s.n)); z[:, s.idx[s.ok]] = y[:, s.ok]; return z
def pcg(S, P, b, most=600, ref=None, tol=.1, lag=3, keep=False):
    x = np.zeros_like(b); r = b.copy(); p = 0; rz = 1; al, be = [], []; Z = []; hit = None; stop = None; g = []
    for i in range(most):
        z = P(r); new = (z * r).sum(); keep and Z.append((z / new**.5).ravel().astype(np.float32)); bt = new / rz if i else 0.; p = z + bt * p; rz = new; q = mul_fast(S, p); a = rz / (p * q).sum(); x += a * p; r -= a * q; al.append(a); be.append(bt); g.append(a * rz)
        if stop is None and i >= lag and sum(g[-lag:]) < tol**2: stop = i + 1
        if ref is not None:
            e = x - ref; en = (e * mul_fast(S, e)).sum()
            if hit is None and en < tol**2: hit = i + 1
            if hit and stop: break
        elif sum(g[-10:]) < 1e-12 and i > 10: break
    n = len(al); T = np.diag([1 / al[i] + (be[i] / al[i - 1] if i else 0) for i in range(n)]); o = [be[i + 1]**.5 / al[i] for i in range(n - 1)]; T += np.diag(o, 1) + np.diag(o, -1)
    return x, hit, stop, np.linalg.eigh(T), Z
def coupling(S, how="worst", every=1, steps=None):
    g = np.zeros((S.n, S.n), np.float32); m = 0
    for t in range(0, S.T, every) if steps is None else steps:
        q = 1 / np.sqrt(np.diag(S.F[t]) + S.lam[t]); c = (S.F[t] * q * q[:, None]).astype(np.float32); a = -.5 * np.log(np.maximum(1 - c * c, 1e-8)); g = np.maximum(g, a) if how == "worst" else g + a; m += 1
    np.fill_diagonal(g, 0); return g if how == "worst" else g / m
def group(A, cap, least=.02):
    K = len(A); M = A.astype(np.float64).copy(); np.fill_diagonal(M, 0); size = np.ones(K); lab = [[i] for i in range(K)]; on = np.ones(K, bool)
    while True:
        Q = M / np.sqrt(np.outer(size, size)); Q[size[:, None] + size[None] > cap] = -1; np.fill_diagonal(Q, -1); i, j = divmod(int(Q.argmax()), K)
        if Q[i, j] <= least: break
        lab[i] += lab[j]; M[i] += M[j]; M[:, i] = M[i]; M[j] = 0; M[:, j] = 0; size[i] += size[j]; size[j] = 1e9; on[j] = False
    return [np.array(sorted(lab[i])) for i in np.nonzero(on)[0]]
def show(S, x, nm, p):
    t1 = time.time(); P = Chains(S, p); _, hit, stop, (w, V), _ = pcg(S, P, S.rhs, ref=x); b = np.array([len(q) for q in p])
    print(f"{nm:58s} {len(p):3d} blocks, largest {b.max():3d}, sum b^2 {(b**2).sum():6d}, sum b^3 {(b**3).sum():7d}: true 0.1 {hit}, rule {stop}; Ritz {np.round(w[:4],3)} ... {w[-1]:.1f}", flush=True)

def soft(S, par, m=8):
    _, _, _, (w, V), Z = pcg(S, Chains(S, par), S.rhs, keep=True); Z = np.array(Z) * np.array([(-1)**i for i in range(len(Z))])[:, None]; print(f"eigenvalues of the regions as built: {np.round(w[:m], 4)}; below 0.1: {(w < .1).sum()}")
    for j in range(m):
        v = (V[:, j] @ Z).reshape(S.T, S.n).astype(float); q = S.D(v); e = np.zeros((S.T, S.n))
        for p in par: e[:, p] = q[:, p] * np.matmul(S.F[:, p][:, :, p], q[:, p][..., None])[..., 0]
        t, r = e.sum(1) / e.sum(), np.array([e[:, p].sum() for p in par]) / e.sum(); few = lambda z: int((np.cumsum(np.sort(z)[::-1]) < .9).sum()) + 1
        print(f"  {w[j]:.4f}: 90 % of its energy in {few(t)} steps, {few(r)} regions {np.argsort(-r)[:few(r)]}; " + ", ".join(f"{c} {e[:, S.car == c].sum() / e.sum():.2f}" for c in np.unique(S.car)))
def place(S, p, m=12):
    """the m steps where the soft directions of the groups p sit: Ritz values below 0.5, energy of single stores by step, weight 1 / value"""
    _, _, _, (w, V), Z = pcg(S, Chains(S, p), S.rhs, most=90, keep=True); Z = np.array(Z) * np.array([(-1)**i for i in range(len(Z))])[:, None]; e = np.zeros(S.T)
    for j in np.nonzero(w < .5)[0]: d = S.D((V[:, j] @ Z).reshape(S.T, S.n).astype(float)); b = np.einsum('ti,tii,ti->t', d, S.F, d); e += b / b.sum() / max(w[j], 1e-3)
    return np.argsort(-e)[:m]
def few(S, x):
    for m in (92, 46, 23): show(S, x, f"{m} steps evenly spaced", group(coupling(S, steps=np.linspace(0, S.T - 1, m).astype(int)), 16))
    t = np.zeros(0, int); p = [np.array([i]) for i in range(S.n)]
    for z in (1, 2, 3): t = np.union1d(t, place(S, p)); p = group(coupling(S, steps=t), 16); show(S, x, f"steps picked by the solver, pass {z}: {len(t)}", p)
def bound(S, p, nm, every=5):
    lo, hi, rho = [], [], []
    for t in range(0, S.T, every):
        W = np.zeros((S.n, S.n))
        for q in p: L = np.linalg.cholesky(S.F[t][np.ix_(q, q)] + np.diag(S.lam[t, q])); W[np.ix_(q, q)] = np.linalg.inv(L).T
        G = W.T @ (S.F[t] + np.diag(S.lam[t])) @ W; e = np.linalg.eigvalsh(G); s = np.array([[0 if a == b else np.linalg.norm(G[np.ix_(u, v)], 2) for b, v in enumerate(p)] for a, u in enumerate(p)]) if len(p) < 80 else None
        lo.append(e[0]); hi.append(e[-1]); s is None or rho.append(np.linalg.eigvalsh(s)[-1])
    print(f"  {nm}: single steps, smallest eigenvalue median {np.median(lo):.3f}, least {min(lo):.4f}; largest {max(hi):.2f}" + (f"; rho median {np.median(rho):.2f}, largest {max(rho):.2f}; Prop. 32 violated in {sum((l < 1 - r - 1e-6) or (h > 1 + r + 1e-6) for l, h, r in zip(lo, hi, rho))} steps" if rho else ""))
if __name__ == "__main__":
    a = [z for z in sys.argv[1:] if z not in ("bound", "soft", "few")]; S = Sys(a[0]); O = S if len(a) < 2 or a[1] == a[0] else Sys(a[1]); built = [np.nonzero(S.reg4 == r)[0] for r in range(S.reg4.max() + 1)]; x = pcg(S, Chains(S, built), S.rhs)[0]
    print(f"{S.n} stores, {S.T} steps; regions chosen on {'the same state' if O is S else a[1]}"); show(S, x, "as built (4 store nodes, hops)", built); A = coupling(O)
    for cap in (1, 8, 16, 32): show(S, x, f"stores by coupling, at most {cap}", group(A, cap))
    Nd = np.unique(S.node); I = (S.node[:, None] == Nd[None]).astype(float); An = I.T @ A @ I; np.fill_diagonal(An, 0); show(S, x, "whole nodes by coupling, at most 8 nodes", [np.nonzero(np.isin(S.node, Nd[q]))[0] for q in group(An / 4, 8)])
    if "soft" in sys.argv: soft(S, built)
    if "few" in sys.argv: few(S, x)
    if "bound" in sys.argv: bound(S, built, "as built"); bound(S, group(A, 16), "by coupling, at most 16")
