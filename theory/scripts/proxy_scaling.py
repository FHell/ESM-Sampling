"""Sweeps to relax the slowest mode in the quadratic proxy (Theorem 1, exact there), deterministic eigenvalues. theory/03_certificate.md.
Space: s x s grid, one step, gas at every node (width 1), a share b of the lines at the limit (width 0.3), the others free.
 G uniform pairs, N near pairs (cell with prob ~ 1/size), C cells (uniform shift of each half), H cells along the proxy's response.
Time: one storage unit, T steps, release width 1, energy box of width E: uniform pairs of steps, and pairs at dyadic distances.
   env/venv/bin/python theory/scripts/proxy_scaling.py space|time"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor

def slow(B, H, a=None):
    """1/lam_min(B H) on the sum-zero space (draws), and the relaxation of the functional a: 1/(1 - rho_1)"""
    n = len(H); Z = np.linalg.qr(np.c_[np.ones(n), np.eye(n)[:, 1:]])[0][:, 1:]; Hz = Z.T @ H @ Z; Lc = np.linalg.cholesky(Hz)
    M = Lc.T @ (Z.T @ B @ Z) @ Lc; w, E = np.linalg.eigh((M + M.T) / 2)
    q = (E.T @ np.linalg.solve(Lc, Z.T @ a))**2
    return 1 / w[0], q.sum() / (q @ w)

def grid(s, share, seed=0):
    N = s * s; id_ = np.arange(N).reshape(s, s)
    e = np.r_[np.c_[id_[:, :-1].ravel(), id_[:, 1:].ravel()], np.c_[id_[:-1].ravel(), id_[1:].ravel()]]
    A = np.zeros((len(e), N)); A[np.arange(len(e)), e[:, 0]] = 1; A[np.arange(len(e)), e[:, 1]] = -1
    P = A @ np.linalg.pinv(A.T @ A, hermitian=True)
    tight = np.random.default_rng(seed).permutation(len(e))[:int(round(share * len(e)))]
    return N, P[tight] / 0.3

def cells(s):                                             # binary tree of the grid: halves in turn
    out, todo = [], [(0, s, 0, s)]
    while todo:
        a, b, c, d = todo.pop()
        if (b - a) * (d - c) == 1: continue
        ch = ((a, (a + b) // 2, c, d), ((a + b) // 2, b, c, d)) if b - a >= d - c else ((a, b, c, (c + d) // 2), (a, b, (c + d) // 2, d))
        out.append(ch); todo += ch
    ix = lambda r: (np.arange(r[0], r[1])[:, None] * s + np.arange(r[2], r[3])[None]).ravel()
    return [(ix(x), ix(y)) for x, y in out]

def space(args):
    s, share = args; N, P = grid(s, share); H = np.eye(N) + P.T @ P; cl = cells(s)
    d = np.diag(H); l = d[:, None] + d[None] - 2 * H; np.fill_diagonal(l, 1)
    lap = lambda W: np.diag(W.sum(1)) - W
    pG = np.full((N, N), 1 / (N * (N - 1))); np.fill_diagonal(pG, 0)
    pN = np.zeros((N, N)); nrm = np.zeros(N)
    for A, B in cl: c = np.r_[A, B]; nrm[c] += 1 / len(c)
    for A, B in cl: c = np.r_[A, B]; pN[np.ix_(c, c)] += 1 / len(c) / nrm[c][:, None] / (len(c) - 1) / N
    np.fill_diagonal(pN, 0); assert abs(pN.sum() - 1) < 1e-9 and abs(pG.sum() - 1) < 1e-9
    BG, BN = lap((pG + pG.T) / l), lap((pN + pN.T) / l)
    D = np.zeros((N, len(cl)))
    for j, (A, B) in enumerate(cl): D[A, j] = 1 / len(A); D[B, j] = -1 / len(B)
    BC = (D / np.einsum('ij,ij->j', D, H @ D)) @ D.T
    R = np.linalg.solve(H, np.c_[D, np.ones(N)]); R = R[:, :-1] - R[:, -1:] * (R[:, :-1].sum(0) / R[:, -1].sum())   # H^-1 a, sum zero
    BH = (R / np.einsum('ij,ij->j', R, H @ R)) @ R.T
    a = np.where(np.arange(N) < N // 2, 1., 0.)
    arms = {"G4": 4 * BG, "G16": 16 * BG, "GN": N * BG, "NN": N * BN, "NN+G4": N * BN + 4 * BG, "C": BC, "C+NN+G4": BC + N * BN + 4 * BG,
            "H": BH, "H+NN": BH + N * BN}
    return N, share, l[np.triu_indices(N, 1)].mean() / 2, {k: slow(B, H, a) for k, B in arms.items()}

def time_(args):
    T, E = args; S = np.tril(np.ones((T, T))); H = np.eye(T) + S.T @ S / E**2; t = np.arange(T); a = np.where(t < T // 2, 1., -1.)
    d = np.diag(H); l = d[:, None] + d[None] - 2 * H; np.fill_diagonal(l, 1); lap = lambda W: np.diag(W.sum(1)) - W
    dist = np.abs(t[:, None] - t[None]); U = np.where(dist > 0, 2 / (T * (T - 1)), 0.)
    W = np.zeros((T, T)); K = int(np.log2(T))
    for k in range(K):                                    # distance uniform in [2^k, 2^(k+1)), each scale equally likely
        m = (dist >= 2**k) & (dist < 2**(k + 1)); W += np.where(m, 2 / m.sum(), 0) / K
    return T, E, {"uniform": slow(T * lap(U / l), H, a), "dyadic": slow(T * lap(W / l), H, a)}

if __name__ == "__main__":
    if sys.argv[1] == "space":
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(space, [(s, b) for b in (0., .05, .2, .5) for s in (4, 8, 16, 32)][::-1]))[::-1]
        ks = list(R[0][3]); print("sweeps: slowest mode / export of one half\n share    N  line factor " + "".join(f"{k:>15s}" for k in ks))
        for N, b, x, r in R: print(f"{b:6.2f} {N:4d} {x:12.2f} " + "".join(f"{r[k][0]:8.1f}/{r[k][1]:6.1f}" for k in ks))
    else:
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(time_, [(T, E) for E in (1e6, 30., 10., 3.) for T in (64, 256, 1024)]))
        print("T draws per sweep; sweeps: slowest mode / half-year contrast\n     E     T        uniform         dyadic")
        for T, E, r in R: print(f"{E:6.0g} {T:5d} " + "".join(f"{r[k][0]:8.1f}/{r[k][1]:6.1f}" for k in r))
