"""31 §31.29: one matrix inequality per state (Prop. 81) with soft nearest first as multiplier.
T = sum_a alpha (u_a^2 / s_a) w_a x w_a x w_a, w_a = M z_a / u_a, z_a = tau^a n_a, s_a = n_a.z_a, tau^a = inverse of M_a = sum_b theta_b'' (1 + K0 (u_a/u_b)^p) n_b n_b' (nothing extra on a itself and on limits without a variable).
Z = G - A + eta P; the condition is Z <= B M at every state. Printed: largest eigenvalue of Z relative to G ('rel', <= 0 means B = 0 there).
Usage: check_master.py identity | search CASE SECONDS [alpha eta K0 p K2 cut]      CASE: pair (two near limits + stiffness), kink2, kink3, run10 (a store from full to empty), cyc-3-4 (4 runs of 3 steps from limit to limit), any-3-6 (any 6 limits in 3 dimensions)"""
import numpy as np, sys, time, itertools
# K0 = -1: the plain multiplier; K0 = -2: shares of the balance (runs only)
K2 = 0.                 # weight of the held sum of pushes: M_a gets K2 u_a h h', h = sum over b != a of sigma_b n_b / u_b
CUT = 0.                # with CUT = 1 only limits nearer than a are held: K0 (u_a/u_b - 1)_+^p
def master(u, n, var, th, dth, c, alpha, eta, K0, p, parts=False):
    """u rooms, n normals (gradients of the rooms), var: limits with a variable, th, dth: theta'' and its derivative in u, c cost"""
    m, d = n.shape; M = (n.T * th) @ n; tau = np.linalg.inv(M); A = np.zeros((d, d)); G = (n[var].T / u[var]**2) @ n[var]; Sv = np.zeros((d, d, d)); I = np.eye(d)
    for a in var:
        r = u[a] / u - CUT; kap = np.zeros(m); kap[var] = K0 * np.maximum(r[var], 0)**p; kap[a] = 0; dk = np.where(kap > 0, p * kap / np.where(r > 0, r, 1) * u[a] / u, 0); W = th * (1 + kap); Ma = (n.T * W) @ n; o = np.arange(m) != a; sg = th * np.einsum('ij,jk,ik->i', n, tau, n) * o; h = (sg / u) @ n; t0 = np.linalg.inv(Ma); z0 = t0 @ n[a]; Ma = Ma + K2 * u[a] * np.outer(h, h); ta = np.linalg.inv(Ma); z = ta @ n[a]; s = n[a] @ z; xi = z / s
        def dz(v):                                                                                    # derivative of z, s along v, and of M z
            du = n @ v; dW = dth * du * (1 + kap) + th * dk * (du[a] / u[a] - du / u); dt = -tau @ ((n.T * (dth * du)) @ n) @ tau; ds_ = ((dth * du) * np.einsum('ij,jk,ik->i', n, tau, n) + th * np.einsum('ij,jk,ik->i', n, dt, n)) * o; dh = (ds_ / u - sg * du / u**2) @ n; return -ta @ (n.T @ (dW * (n @ z)) + K2 * (du[a] * h * (h @ z) + u[a] * (dh * (h @ z) + h * (dh @ z))))
        def dz0(v): du = n @ v; dW = dth * du * (1 + kap) + th * dk * (du[a] / u[a] - du / u); return -t0 @ (n.T @ (dW * (n @ z0)))                                      # the split uses the matrix without the held sum
        divz = 0.; ds = np.zeros(d)
        for i in range(d): q = dz(I[i]); divz += q[i]; ds[i] = n[a] @ q
        divxi = divz / s - (z @ ds) / s**2; divV = alpha * (1 + u[a] * (divxi - c @ xi)); V = alpha * u[a] * xi; w = M @ z0 / u[a]
        dw = ((n.T * (dth * (n @ V))) @ n @ z0 + M @ dz0(V)) / u[a] - w * (n[a] @ V) / u[a]
        A -= divV * np.outer(w, w) + np.outer(w, dw) + np.outer(dw, w); Bm = np.outer(M @ V, w); Sv += np.einsum('i,jk->ijk', w, (Bm + Bm.T) / 2)
    P = np.einsum('ijk,lmn,jm,kn->il', Sv, Sv, tau, tau, optimize=True); Z = G - A + eta * P
    return (Z, G, M, A, P) if parts else (Z, G, M)
def simple(u, n, var, th, dth, c, alpha, eta, share=None):
    """V_a = alpha tau (n_a - f_a n_r / r), w_a = n_a / u_a: the plain multiplier; with share = (coefficients of r in the rooms, power) that of Prop. 68: alpha r tau grad(u_a / r)"""
    m, d = n.shape; M = (n.T * th) @ n; tau = np.linalg.inv(M); I = np.eye(d); A = np.zeros((d, d)); G = (n[var].T / u[var]**2) @ n[var]; Sv = np.zeros((d, d, d)); dtau = [-tau @ ((n.T * (dth * n[:, i])) @ n) @ tau for i in range(d)]
    nr = np.zeros(d) if share is None else share @ n; r = 1. if share is None else share @ u
    for a in var:
        y = n[a] - u[a] / r * nr; V = alpha * tau @ y; divV = alpha * sum(dtau[i][i] @ y + tau[i] @ (-(n[a, i] / r - u[a] * nr[i] / r**2) * nr) for i in range(d)) - c @ V; w = n[a] / u[a]; dw = -w * (n[a] @ V) / u[a]
        A -= divV * np.outer(w, w) + np.outer(w, dw) + np.outer(dw, w); B = alpha / 2 * (np.outer(y, w) + np.outer(w, y)); Sv += np.einsum('i,jk->ijk', w, B)
    P = np.einsum('ijk,lmn,jm,kn->il', Sv, Sv, tau, tau, optimize=True); return G - A + eta * P, G, M, A, P
def rel(Z, G):
    L = np.linalg.cholesky(G); Li = np.linalg.inv(L); return np.linalg.eigvalsh(Li @ Z @ Li.T)[-1]
def case(name):
    """returns (number of parameters, function parameters -> (u, n, var, th, dth))"""
    if name == 'pair':                       # rooms x1, x2 and a stiffness on their difference
        n = np.array([[1., 0], [0, 1], [1, -1]])
        def f(z): u = np.r_[1, np.exp(z[0]), 1]; return u, n, np.arange(2), np.r_[1 / u[:2], np.exp(z[1])], np.r_[-1 / u[:2]**2, 0]
        return 2, f
    if name.startswith('kink'):
        m = int(name[4:]); k = np.array([(1,) + s for s in itertools.product((0, 1), repeat=m)], float); n = np.vstack([k, np.eye(m + 1)[1:]]); N = len(k)
        def f(z): v = np.sinh(z[:m]); base = k[:, 1:] @ v; r = np.exp(z[m]) - base.min() + base; r = r / r.min(); return np.r_[r, np.ones(m)], n, np.arange(N), np.r_[1 / r, np.exp(z[m + 1:])], np.r_[-1 / r**2, np.zeros(m)]
        return 2 * m + 1, f
def more(name):
    if name.startswith('level'):             # level-k-E: k + 1 consecutive levels above empty (mean room E steps at full power), k changes with both limits (mean room 1); rows and rooms in units of the mean rooms (31.29 (e))
        k, E = [int(v) for v in name.split('-')[1:]]; D = np.diff(np.eye(k + 1), axis=0); n = np.vstack([np.eye(k + 1) / E, D, -D])
        def f(z): c = np.tanh(z[1:]) * (1 - 1e-6); L = np.r_[0, np.cumsum(c)]; L = L - L.min() + np.exp(z[0]); u = np.r_[L / E, 1 + c, 1 - c]; return u, n, np.arange(3 * k + 1), 1 / u, -1 / u**2
        return k + 1, f
    if name.startswith('tilt'):              # tilt-m: unit square and m walls almost parallel to y = 0 (tilt and offset 1e-5 .. 1), rooms in units of about their means (31.29 (e))
        m = int(name[5:]); sq = np.array([[1., 0], [-1, 0], [0, 1], [0, -1]])
        def f(z):
            e = np.sign(z[3:3 + m]) * np.exp(-1.6 * abs(z[3:3 + m])); x = 1 / (1 + np.exp(z[0])); n = np.vstack([sq, np.c_[e, np.ones(m)]]); h = np.exp(-1.6 * abs(z[3 + m:3 + 2 * m])) * np.exp(z[2]) / 10       # rooms of the tilted walls h, y from z[1]
            y = np.exp(-1.6 * abs(z[1])) * .5; r = np.r_[x, 1 - x, y, 1 - y, h]; mean = np.r_[.5, .5, .5, .5, np.maximum(.2, h + e * (.5 - x) + .5 - y)]; u = r / mean; return u, n / mean[:, None], np.arange(4 + m), 1 / u, -1 / u**2
        return 3 + 2 * m, f
    if name.startswith('run'):               # §31.25: k steps at full power from full to empty: rooms a_1..a_k, u_f, u_e = sum a_i - u_f; d = k + 1
        k = int(name[3:]); n = np.vstack([np.eye(k + 1), np.r_[np.ones(k), -1.]])
        def f(z): a = np.exp(z[:k]); r = a.sum(); s = 1 / (1 + np.exp(z[k])); u = np.r_[a, s * r, (1 - s) * r]; return u, n, np.arange(k + 2), 1 / u, -1 / u**2
        return k + 1, f
    if name.startswith('cyc'):               # cyc-3-2: a store of size 3 steps that goes empty, full, empty, ... in runs of exactly k steps, r runs: rooms of the changes and of the levels at the turns, near limits only (the exact corner)
        k, r = [int(v) for v in name.split('-')[1:]]; d = k * r + 1; n = np.zeros((k * r + r + 1, d)); n[:k * r, :k * r] = np.eye(k * r); n[k * r, -1] = 1.                              # u_0 = last coordinate; run j: u_j + u_(j-1) = sum of its a
        for j in range(r): n[k * r + 1 + j] = -n[k * r + j]; n[k * r + 1 + j, j * k:(j + 1) * k] += 1
        def f(z):                            # rooms of the levels free, the changes of a run share u_(j-1) + u_j
            v = np.exp(z[:r + 1]); a = np.concatenate([(v[j] + v[j + 1]) * (lambda e: e / e.sum())(np.exp(z[r + 1 + j * k:r + 1 + (j + 1) * k])) for j in range(r)]); u = np.r_[a, v]; return u, n, np.arange(len(u)), 1 / u, -1 / u**2
        return r + 1 + k * r, f
    if name[0] == 'r' and name[:3] != 'run':  # rnet-D-M, rint-, reff-, rany-: the same rows, but rooms that one mean state allows: mean rooms u_b + n_b.delta > 0, u_b at most D + 1 times its mean; rows and rooms are returned in units of the mean rooms
        d0, g = more(name[1:]); D = int(name.split('-')[1])
        def f(z):
            u, n, var = g(z[:d0])[:3]; e = z[d0:d0 + D]; s = n @ (e / np.linalg.norm(e)); t = np.min(np.r_[1e9, u[s < 0] * D / (D + 1) / -s[s < 0]]); l = np.exp(2 * z[-1]); m = u + s * (l * t / (l + t)); r = u / m; return r, n / m[:, None], var, 1 / r, -1 / r**2
        return d0 + D + 1, f
    if name[:3] in ('net', 'int'):           # net-D-M: M limits in D dimensions, each a potential or a difference of two (network rows, totally unimodular); int-D-M: entries -1, 0, 1; rooms any; eff-D-M: network rows with an efficiency 0.3..1 on the second entry
        D, m = [int(v) for v in name.split('-')[1:]]; R = [v for v in itertools.product((-1, 0, 1), repeat=D) if any(v) and (name[:3] == 'int' or (sum(map(abs, v)) < 3 and abs(sum(v)) < 2))]; R = np.array(R, float)
        def f(z): n = R[(np.floor(np.abs(z[:m]) * 1e3).astype(int)) % len(R)]; u = np.exp(z[m:]); return u, n, np.arange(m), 1 / u, -1 / u**2
        return 2 * m, f
    if name[:3] == 'eff':
        D, m = [int(v) for v in name.split('-')[1:]]; R = np.array([v for v in itertools.product((-1, 0, 1), repeat=D) if any(v) and sum(map(abs, v)) < 3 and abs(sum(v)) < 2], float)
        def f(z):
            n = R[(np.floor(np.abs(z[:m]) * 1e3).astype(int)) % len(R)].copy(); e = .3 + .7 / (1 + np.exp(z[2 * m:]))
            for i in range(m):
                j = np.flatnonzero(n[i]); n[i, j[-1]] *= e[i] if len(j) > 1 else 1
            u = np.exp(z[m:2 * m]); return u, n, np.arange(m), 1 / u, -1 / u**2
        return 3 * m, f
    D, m = [int(v) for v in name.split('-')[1:]]                                                      # any-D-M: any M limits in D dimensions, any rooms (local data of some polytope)
    def f(z): n = z[:D * m].reshape(m, D); u = np.exp(z[D * m:]); return u, n, np.arange(m), 1 / u, -1 / u**2
    return D * m + m, f
PAY = 1.; BOX = 8.
def search(name, T, alpha, eta, K0, p, seed=0):
    rng = np.random.default_rng(seed); d, f = (case if name == 'pair' or name[:4] == 'kink' else more)(name); best = (-9e9, None); t0 = time.time(); k = 0
    def ev(z):
        if abs(z).max() > BOX: return -9e9
        u, n, var, th, dth = f(z)
        try: Z, G, M = simple(u, n, var, th, dth, np.zeros(n.shape[1]), alpha, eta, None if K0 > -2 else np.r_[np.zeros(len(u) - 2), 1., 1.])[:3] if K0 < 0 else master(u, n, var, th, dth, np.zeros(n.shape[1]), alpha, eta, K0, p); o = np.setdiff1d(np.arange(len(u)), var); Y = (n[o].T * th[o]**2) @ n[o]; return rel(Z - PAY * Y, G + Y)      # a stiffness is another near limit and pays for itself
        except np.linalg.LinAlgError: return -9e9
    while time.time() - t0 < T:
        z = rng.normal(size=d) * rng.choice([1, 3]); g = ev(z); q = 1.; k += 1
        for _ in range(150):
            y = z + q * rng.normal(size=d) * (rng.random(d) < .6); h = ev(y)
            if h > g: z, g = y, h; q = min(2, 1.3 * q)
            else: q = max(.01, .95 * q)
            if time.time() - t0 > T: break
        if g > best[0]: best = (g, z)
    return best, k, f(best[1])
if __name__ == '__main__':
    if len(sys.argv) > 8: K2 = float(sys.argv[8])
    if len(sys.argv) > 9: CUT = float(sys.argv[9])
    if sys.argv[1] == 'identity':            # E tr-form: E A(q,q) = 2 E <H, S(q)> for u = polynomial, on the triangle x, y, 1-x-y >= 0 with a cost, midpoint grids
        for N in (60, 120, 240):
            n = np.array([[1., 0], [0, 1], [-1, -1]]); b = np.array([0, 0, 1.]); c = np.array([.7, -.4]); wt = np.array([1., .6, 1.7]); L = R = E2 = Lu2 = 0.
            g = (np.arange(N) + .5) / N
            for x in g:
                for t in g:
                    X = np.array([x, (1 - x) * t]); u = n @ X + b; th = wt / u; dth = -wt / u**2; mu = (1 - x) * np.exp(-c @ X); Z, G, M, A, P = master(u, n, np.arange(3), th, dth, c, 3., .1, 1., 2., True)
                    # u(x) = x^2 y + 0.5 y^2 - x: gradient, Hessian; q = tau grad u; D = tau (Hess - dM q) tau
                    gr = np.array([2 * X[0] * X[1] - 1, X[0]**2 + X[1]]); He = np.array([[2 * X[1], 2 * X[0]], [2 * X[0], 1.]]); tau = np.linalg.inv(M); q = tau @ gr; D = tau @ (He - (n.T * (dth * (n @ q))) @ n) @ tau
                    # S(q) again from its definition
                    s2 = 0.
                    for a in range(3):
                        kap = (u[a] / u)**2; kap[a] = 0; ta = np.linalg.inv((n.T * (th * (1 + kap))) @ n); z = ta @ n[a]; w = M @ z / u[a]; s2 += 3. * u[a]**2 / (n[a] @ z) * (w @ q) * (w @ D @ w)
                    L += mu * (q @ A @ q); R += mu * 2 * s2; E2 += mu * np.trace(D @ M @ D @ M); divq = np.trace(D @ M) - c @ q; Lu2 += mu * divq**2
            print('N %d: E A(q,q) %.5f, 2 E <H, S(q)> %.5f | E |H|^2 %.5f, E (Lu)^2 %.5f' % (N, L / N**2, R / N**2, E2 / N**2, Lu2 / N**2), flush=True)
    else:
        name, T = sys.argv[2], float(sys.argv[3]); al, eta, K0, p = [float(v) for v in sys.argv[4:8]] if len(sys.argv) > 7 else (4., .05, 1., 2.); b, k, s = search(name, T, al, eta, K0, p); m = len(s[2]); print('%s K2 %g cut %g alpha %g eta %g K0 %g p %g: largest Z rel G %.3f (%d starts) at rooms %s, stiffness %s' % (name, K2, CUT, al, eta, K0, p, b[0], k, s[0][:m].round(3), s[3][m:].round(4)), flush=True)
