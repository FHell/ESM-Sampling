# 36 par. 36.11 (Prop. 132): stores that swap energy in a few scarce hours. S = sum_t D_t'F_t D_t + own level energies, F_t = own power energies + c_t K with K the common balance of a line of nodes (exchange over short
# distances cheap, net change dear), c_t large in the scarce hours. Preconditioner: every store alone + one label per zone and hour (as in the rounds), with and without one exact block for all stores in the scarce window.
# python3 -I theory/scripts/check_window_block.py      (20 s)
import numpy as np
rng = np.random.default_rng(1); ns, T = 24, 120
def system(scarce, stiff=3e4):
    own = 10 ** rng.uniform(-1, 1, (T, ns)); lev = 10 ** rng.uniform(-3, -1, (T, ns)); pos = np.linspace(0, 1, ns); L = np.exp(-np.abs(pos[:, None] - pos[None]) / 3.0)      # nearly one pool
    S = np.zeros((T * ns, T * ns)); own2 = np.zeros((T, ns))
    for t in range(T):
        F = np.diag(own[t]) + (stiff if t in scarce else 3.0) * L * rng.uniform(.8, 1.2); own2[t] = np.diag(F); a, b = t * ns, (t + 1) % T * ns; i, j = np.arange(a, a + ns), np.arange(b, b + ns)
        S[np.ix_(i, i)] += F; S[np.ix_(j, j)] += F; S[np.ix_(i, j)] -= F; S[np.ix_(j, i)] -= F; S[i, i] += lev[t]
    return S, own2
def base(S, own2, zones=2):
    B = np.zeros_like(S)
    for q in range(ns): i = np.arange(q, T * ns, ns); B[np.ix_(i, i)] += np.linalg.inv(S[np.ix_(i, i)])
    Z = np.zeros((T * ns, T * zones)); z = np.arange(ns) * zones // ns
    for t in range(T): Z[t * ns + np.arange(ns), t * zones + z] = 1 / (own2[t] + own2[t - 1])
    Z /= np.linalg.norm(Z, axis=0); return B + Z @ np.linalg.inv(Z.T @ S @ Z) @ Z.T
def look(P, S, name):
    C = np.linalg.cholesky(S); e, V = np.linalg.eigh(C.T @ P @ C); b = rng.standard_normal(len(S)); x = np.zeros_like(b); r = b.copy(); y = P @ r; p = y.copy(); g = r @ y; g0 = g; n = 0
    while g > 1e-8 * g0 and n < 5000: q = S @ p; a = g / (p @ q); x += a * p; r -= a * q; y = P @ r; h = r @ y; p = y + h / g * p; g = h; n += 1
    print(f"  {name:34s} iterations {n:4d}, eigenvalues {e[0]:.1e} to {e[-1]:.2f}, below 0.03: {(e < .03).sum()}"); return e, np.linalg.solve(C.T, V)
for name, scarce in (("no scarce hours", []), ("ten scarce hours", list(range(50, 55)) + list(range(60, 65)))):
    print(name); S, own2 = system(scarce); B = base(S, own2); e, V = look(B, S, "stores alone, 2 zones"); look(base(S, own2, 8), S, "stores alone, 8 zones")
    if scarce:
        for lo, hi in ((50, 66), (46, 70)):
            i = np.arange(lo * ns, hi * ns); Q = np.zeros_like(S); Q[np.ix_(i, i)] = np.linalg.inv(S[np.ix_(i, i)]); f, _ = look(B + Q, S, f"and one block, hours {lo} to {hi-1}")
            best = 0.0
            for m in range(1, 200): U = V[:, :m]; G = U.T @ S @ Q @ S @ U; c2 = max(np.linalg.eigvalsh(G)[0], 0.0); best = max(best, c2 * e[m] / (1 + c2 + e[m]))      # Prop. 132, best m
            print(f"     Prop. 132: smallest at least {best:.1e} (is {f[0]:.1e}); largest at most {e[-1] + 1:.2f} (is {f[-1]:.2f}); none smaller than before: {bool((f >= e - 1e-9).all())}")
print("two scarce times"); S, own2 = system(list(range(30, 35)) + list(range(90, 95))); B = base(S, own2); e, V = look(B, S, "stores alone, 2 zones"); med = np.median(own2, axis=0); rise = np.log(own2 / med).mean(axis=1); print("  mean rise at hours 32, 92, 60:", np.round(rise[[32, 92, 60]], 2))
Q = np.zeros_like(S)
for n, lo in enumerate((28, 88)):
    i = np.arange(lo * ns, (lo + 10) * ns); Q[np.ix_(i, i)] = np.linalg.inv(S[np.ix_(i, i)]); f, _ = look(B + Q, S, ("one block, the first time only", "two blocks, one for each time")[n])
    print(f"     largest at most {e[-1] + 1:.2f} (is {f[-1]:.2f}); none smaller than before: {bool((f >= e - 1e-9).all())}; (QS)^2 = QS to {np.abs(Q @ S @ Q @ S - Q @ S).max():.0e}")
