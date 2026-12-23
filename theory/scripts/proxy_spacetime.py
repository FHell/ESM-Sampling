"""Storage and grid together in the quadratic proxy (theory/01 §1.4 (d), 03 §3.3): sweeps for the slowest mode against N and T.
s x s grid, T steps (cyclic), gas at every node and step (width 1), a store at every fourth node: release (width 1), state of charge e (width E),
line flows as in proxy_scaling.grid (a share of the lines binding). Widths constant in time, so H and the moves are block circulant in time: one
(N + Q) x (N + Q) problem per frequency, exact. One sweep: per step N gas pairs (uniform partner), per store T `upair` draws (e raised on
(a, a + l], gas of the node follows) with l uniform on 1 .. T-1 or dyadic, and one shift of its
level (`slevel`: all e of the store). Checked against the assembled matrices for a small case.
   env/venv/bin/python theory/scripts/proxy_spacetime.py [procs]"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from proxy_scaling import grid

def parts(s, share):
    N, P = grid(s, share); Hf = P.T @ P; st = np.arange(0, N, 4); H = np.eye(N) + Hf; d = np.diag(H); l = d[:, None] + d[None] - 2 * H; np.fill_diagonal(l, 1)
    W = N * 2 / (N * (N - 1)) / l; np.fill_diagonal(W, 0); return N, Hf, st, np.diag(W.sum(1)) - W

def lengths(T, law): return np.arange(1, T) if law == "uniform" else 2**np.arange(int(np.log2(T)))
def block(om, T, E, law, N, Hf, st, BG):
    Q = len(st); z = 1 - np.exp(1j * om); S = np.zeros((N, N + Q), complex); S[:, :N] = np.eye(N); S[st, N + np.arange(Q)] = z    # injection of (g, e)
    H = S.conj().T @ Hf @ S; H[np.arange(N), np.arange(N)] += 1; ii = N + np.arange(Q); H[ii, ii] += abs(z)**2 + 1 / E**2
    ls = lengths(T, law); D = np.where(abs(om) < 1e-12, ls, (1 - np.exp(-1j * om * ls)) / (1 - np.exp(-1j * om) if abs(om) > 1e-12 else 1)); c = (abs(D)**2 / (4 + ls / E**2)).mean()
    B = np.zeros((N + Q,) * 2, complex); B[:N, :N] = BG; B[ii, ii] += c; B[st, st] += c * abs(z)**2; B[st, ii] -= c * z; B[ii, st] -= c * np.conj(z)
    if abs(om) < 1e-12: B[ii, ii] += E**2                            # the level shift: direction (1, .., 1), energy T / E^2
    return H, B, np.r_[np.ones(N), np.full(Q, z)]                    # the constraint row: total injection of the step
def slowest(H, B, con):
    Z = np.linalg.svd(con.reshape(-1, len(H)))[2][np.linalg.matrix_rank(con.reshape(-1, len(H))):].conj().T
    L = np.linalg.cholesky(Z.conj().T @ H @ Z); M = L.conj().T @ (Z.conj().T @ B @ Z) @ L; return 1 / np.linalg.eigvalsh((M + M.conj().T) / 2)[0]

def run(a):
    s, share, T, E, law = a; p = parts(s, share); k = np.unique(np.r_[0, np.round(np.geomspace(1, T // 2, 14))]).astype(int)
    v = [slowest(*block(2 * np.pi * x / T, T, E, law, *p)) for x in k]; return a, max(v), int(k[int(np.argmax(v))])

def assembled(s, share, T, E, law):                                  # the same without Fourier
    N, Hf, st, BG = parts(s, share); Q = len(st); n = (N + Q) * T; g = lambda i, t: i + N * (t % T); e = lambda q, t: N * T + q + Q * (t % T)
    S = np.zeros((N * T, n)); H = np.zeros((n, n)); B = np.zeros((n, n))
    for t in range(T):
        for i in range(N): S[g(i, t), g(i, t)] = 1; H[g(i, t), g(i, t)] = 1
        ix = [g(i, t) for i in range(N)]; B[np.ix_(ix, ix)] = BG
        for q, i in enumerate(st): S[g(i, t), e(q, t)] += 1; S[g(i, t), e(q, t + 1)] -= 1
    R = np.zeros((Q * T, n))
    for t in range(T):
        for q in range(Q): R[q + Q * t, e(q, t)] += 1; R[q + Q * t, e(q, t + 1)] -= 1; H[e(q, t), e(q, t)] += 1 / E**2
    H += R.T @ R + S.T @ np.kron(np.eye(T), Hf) @ S; ls = lengths(T, law)
    for q in range(Q):
        for a in range(T):
            for l in ls:
                v = np.zeros(n)
                for x in range(1, l + 1): v[e(q, a + x)] = 1
                r = R @ v
                for t in range(T): v[g(st[q], t)] = -r[q + Q * t]
                B += np.outer(v, v) / (v @ H @ v) / len(ls)
        v = np.zeros(n); v[[e(q, t) for t in range(T)]] = 1; B += np.outer(v, v) / (v @ H @ v)
    con = np.array([np.where(np.arange(N * T) // N == t, 1., 0) @ S for t in range(T)]); return slowest(H, B, con)

if __name__ == "__main__":
    for c in ((4, .5, 8, 3., "dyadic"), (4, 0., 8, 1e3, "uniform")):
        p = parts(*c[:2]); f = max(slowest(*block(2 * np.pi * x / 8, 8, c[3], c[4], *p)) for x in range(8)); a = assembled(*c); print(f"check {c}: Fourier {f:.6f}, assembled {a:.6f}"); assert abs(f / a - 1) < 1e-6
    Ts = (64, 512, 4096); jobs = [(s, b, T, E, law) for law in ("uniform", "dyadic") for E in (3., 30., 1e3) for b in (0., .5) for s in (4, 8, 16) for T in Ts]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex: R = {a: (v, k) for a, v, k in ex.map(run, jobs)}
    print("sweeps of the slowest mode (frequency index); columns T = " + ", ".join(map(str, Ts)))
    for law in ("uniform", "dyadic"):
        for E in (3., 30., 1e3):
            for b in (0., .5): print(f"{law:8s} E = {E:6.0f}  binding {b:.1f} | " + " | ".join(f"N = {s * s:3d}: " + " ".join(f"{R[s, b, T, E, law][0]:6.1f} ({R[s, b, T, E, law][1]})" for T in Ts) for s in (4, 8, 16)))
