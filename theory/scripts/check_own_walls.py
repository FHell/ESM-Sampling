# theory/44 §44.5: (1) the local moves of Corollary 171 keep a lossy store inside all its limits and end at the wall of the chosen level or charge;
# (2) Theorem 170 and Theorem 172 on two variables, by eigenvalues on a grid.     python3 -I theory/scripts/check_own_walls.py   (5 s)
import os; [os.environ.setdefault(k, "2") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]      # shared login node
import numpy as np
rng = np.random.default_rng(1)
def state(T, E, hb, rb, eta):                       # levels x[0..T], charge h[1..T], release r = eta^2 h - eta dx, all limits kept; often at limits
    x = [rng.choice([0, E, rng.uniform(0, E)])]; h = []
    for _ in range(T):
        lo, hi = max(0, x[-1] - rb / eta), min(E, x[-1] + eta * hb); y = rng.choice([lo, hi, rng.uniform(lo, hi)]); d = y - x[-1]
        a = max(0, d / eta); b = max(a, min(hb, (rb + eta * d) / eta**2)); h.append(rng.choice([a, b, rng.uniform(a, b)])); x.append(y)
    return np.array(x), np.array([0.0] + h)
def move(x, h, t, what, E, hb, rb, eta):            # target and weights of the proof
    T = len(x) - 1; s = np.arange(T + 1); P = min(eta * hb, rb / eta); ht = 0.5 * min(hb, rb / eta**2); z = np.zeros(T + 1); zeta = np.full(T + 1, ht)
    if what in ("full", "empty"):
        eps = P / (8 * E); a = (1 + eps) ** (-np.abs(s - t).astype(float)); b = a.copy(); b[t] = 1 - P / (8 * eta * hb)
        z = np.maximum(E / 2, E - P / 4 * np.abs(s - t)); z = z if what == "full" else E - z
    else:                                           # charge of step t to zero
        eps = P / (4 * E); k = 1 - P / (4 * eta * hb + P); d = np.where(s >= t, s - t, t - 1 - s).astype(float); a = k * (1 + eps) ** (-d); b = a.copy(); b[t] = 1; zeta[t] = 0
        z[:] = E / 2; z[t] = E / 2 - P / 4
    return lambda th: (x + th * a * (z - x), h + th * b * (zeta - h)), a, b
bad = 0; worst = 0.0; n = 0
for _ in range(1500):
    eta = rng.uniform(0.5, 1); hb, rb = 10 ** rng.uniform(-1, 1, 2); P = min(eta * hb, rb / eta); E = P * 10 ** rng.choice([0, rng.uniform(0, 2)]); T = 40; x, h = state(T, E, hb, rb, eta); t = int(rng.integers(1, T + 1))
    for what in ("full", "empty", "charge"):
        S, a, b = move(x, h, t, what, E, hb, rb, eta)
        for th in (0.1, 0.5, 0.9, 1.0):
            y, g = S(th); r = eta**2 * g[1:] - eta * np.diff(y); v = max(-y.min(), (y - E).max(), -g.min(), (g - hb).max(), -r.min(), (r - rb).max()) / max(E, hb, rb); worst = max(worst, v); bad += v > 1e-9; n += 1
        end = {"full": y[t] - E, "empty": y[t], "charge": g[t]}[what]; assert abs(end) < 1e-9 * max(E, 1); w = np.r_[a[np.arange(T + 1) != t], b[1:][np.arange(1, T + 1) != t]] if what != "charge" else np.r_[a, b[1:][np.arange(1, T + 1) != t]]; assert w.max() < 1
print(f"store moves: {n} points, outside a limit {bad}, largest violation (relative) {worst:.1e}")
bad = 0; worst = 0.0; n = 0                          # Corollary 171 b: level alone, change between -down and up, cyclic year of T steps; level of step t to full or empty
for _ in range(1000):
    up, dn = 10 ** rng.uniform(-1, 1, 2); P = min(up, dn); E = P * 10 ** rng.choice([0, rng.uniform(0, 2)]); T = int(rng.integers(2, 60)); t = int(rng.integers(T)); d = np.abs(np.arange(T) - t); d = np.minimum(d, T - d)
    lo, hi = np.zeros(T), np.full(T, E); x = np.full(T, rng.uniform(0, E))
    for _ in range(3):                              # single levels to an end of their free interval or into it
        for i in rng.permutation(T): a, b = x[i - 1], x[(i + 1) % T]; l = max(0, a - dn, b - up); h = max(l, min(E, a + up, b + dn)); x[i] = rng.choice([l, h, rng.uniform(l, h)])
    for full in (True, False):
        a = (1 + P / (8 * E)) ** (-d.astype(float)); z = np.maximum(E / 2, E - P / 4 * d); z = z if full else E - z; y = x + a * (z - x); c = y - np.roll(y, 1); v = max(-y.min(), (y - E).max(), (c - up).max(), (-c - dn).max()) / max(E, up, dn); worst = max(worst, v); bad += v > 1e-9; n += 1; assert abs(y[t] - (E if full else 0)) < 1e-9 * max(E, 1)
print(f"level alone, cyclic: {n} moves, outside a limit {bad}, largest violation (relative) {worst:.1e}")
def two(V, m=33):                                    # variables in [-1,1]^2: best constants of  Var u <= C sum E (d_j u)^2  and  Var u <= K sum E Var_j u
    x = np.linspace(-1, 1, m); X, Y = np.meshgrid(x, x, indexing="ij"); p = np.exp(-V(X, Y)); w = np.ones(m); w[[0, -1]] = 0.5; p = p * np.outer(w, w); p /= p.sum(); q = p.ravel(); N = m * m; h = x[1] - x[0]; A = np.zeros((N, N)); B = np.diag(2 * q); idx = np.arange(N).reshape(m, m)
    for a, b in [(idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:])]:
        a, b = a.ravel(), b.ravel(); c = np.sqrt(q[a] * q[b]) / h**2; np.add.at(A, (a, a), c); np.add.at(A, (b, b), c); np.add.at(A, (a, b), -c); np.add.at(A, (b, a), -c)
    for k in range(m):
        for I in (idx[k], idx[:, k]): B[np.ix_(I, I)] -= np.outer(q[I], q[I]) / q[I].sum()
    d = np.sqrt(q); f = lambda M: 1 / np.linalg.eigvalsh(M / np.outer(d, d))[1]; return f(A), f(B)
print("two variables on [-1,1]: best C | bound (2/pi)^2 exp(2L) ; best K | bound 2(1+L^2 C)")
for name, f in (("L|x+y|", lambda L: lambda X, Y: L * np.abs(X + Y)), ("L|x-y| + L/2 max(0,x+y-.3)", lambda L: lambda X, Y: L * np.abs(X - Y) / 1.5 + L / 3 * np.maximum(0, X + Y - .3)), ("L max(0,-x-y+.5)", lambda L: lambda X, Y: L * np.maximum(0, .5 - X - Y))):
    for L in (1.0, 4.0, 12.0): C, K = two(f(L)); b = (2 / np.pi) ** 2 * np.exp(2 * L); print(f"  {name:28s} L {L:4.0f}: {C:7.2f} | {b:9.3g} ; {K:7.2f} | {2*(1+L*L*b):9.3g}   {'ok' if C <= b*1.01 and K <= 2*(1+L*L*b) else 'VIOLATED'}")
