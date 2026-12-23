"""Localised response cells in the quadratic proxy (theory/03_certificate.md): for each tree cell with halves A, B the direction of least proxy
energy that moves 1 unit from B to A, among those whose angle change vanishes outside the cell and a halo (injections, flows then local).
halo 1: one line hop; halo h/2: half the cell's side. Work: sum over cells of (domain nodes) per step and node, against log2 N.
   env/venv/bin/python theory/scripts/proxy_local.py"""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from proxy_scaling import grid, cells, slow

def run(args):
    s, share = args; N, P = grid(s, share); H = np.eye(N) + P.T @ P; ix = np.arange(N); r, c = ix // s, ix % s
    lap = lambda W: np.diag(W.sum(1)) - W; d = np.diag(H); l = d[:, None] + d[None] - 2 * H; np.fill_diagonal(l, 1)
    cl = cells(s); pN = np.zeros((N, N)); nrm = np.zeros(N)
    for A, B in cl: q = np.r_[A, B]; nrm[q] += 1 / len(q)
    for A, B in cl: q = np.r_[A, B]; pN[np.ix_(q, q)] += 1 / len(q) / nrm[q][:, None] / (len(q) - 1) / N
    np.fill_diagonal(pN, 0); BN = N * lap((pN + pN.T) / l)
    adj = (np.abs(r[:, None] - r[None]) + np.abs(c[:, None] - c[None])) == 1; Lap = np.diag(adj.sum(1)).astype(float) - adj
    a = np.where(ix < N // 2, 1., 0.); out = {}
    for name in ("halo1", "halo/2", "uniform1"):
        D = np.zeros((N, len(cl))); work = 0
        for j, (A, B) in enumerate(cl):
            q = np.r_[A, B]; r0, r1, c0, c1 = r[q].min(), r[q].max(), c[q].min(), c[q].max()
            h = 1 if name != "halo/2" else max(1, (max(r1 - r0, c1 - c0) + 1) // 2)
            dom = np.where((r >= r0 - h) & (r <= r1 + h) & (c >= c0 - h) & (c <= c1 + h))[0]; work += len(dom)
            m = np.zeros(N); m[A] = 1 / len(A); m[B] = -1 / len(B)
            if name == "uniform1":                        # today's local cell: uniform shift, Dirichlet solve, the leak at the ring
                th = np.zeros(N); f = dom if len(dom) < N else dom[1:]; th[f] = np.linalg.solve(Lap[np.ix_(f, f)], m[f]); D[:, j] = Lap @ th; continue
            f = dom if len(dom) < N else dom[1:]          # y = Lap theta, theta supported on the domain
            Y = Lap[:, f]; E = Y.T @ H @ Y; g = Y.T @ m; D[:, j] = Y @ np.linalg.solve(E, g)
        BH = (D / np.einsum('ij,ij->j', D, H @ D)) @ D.T
        out[name] = (slow(BH, H, a), slow(BH + BN, H, a), work / N)
    return N, share, out
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: R = list(ex.map(run, [(s, b) for b in (0., .2, .5) for s in (4, 8, 16, 24)][::-1]))[::-1]
    ks = list(R[0][2]); print("sweeps for the slowest mode: cells alone / with N near pairs (domain nodes per step and node)")
    print(" share    N " + "".join(f"{k:>24s}" for k in ks))
    for N, b, o in R: print(f"{b:6.2f} {N:4d} " + "".join(f"{o[k][0][0]:9.1f}/{o[k][1][0]:6.1f} ({o[k][2]:4.1f})" for k in ks))
