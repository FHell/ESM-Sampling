"""Rounds whose second step is a Gaussian draw (theory/22): one solve instead of a trajectory, exact for the flat density. A step of a random grid (the system of check_hmc.py), a store, a node over time.

Per limit t ~ g(t) = t^-1 exp(-k(1-t)^2/2) (1 - exp(-2kt)) / c, rho = t/u. Given rho, x is N(xhat, M^-1), M = k sum rho^2 a a', times w(x) = 1_P prod (1 - exp(-2k rho u)) <= 1.
  python -I theory/scripts/check_gauss_rounds.py wall K [A]                 one pressed limit (exp(-u)): mean (exact 1), tau
  python -I theory/scripts/check_gauss_rounds.py grid N K ROUNDS [A] [SEED]     acceptance, tau in rounds; A in [0,1): over-relaxation, both draws reflected with weight A
  python -I theory/scripts/check_gauss_rounds.py store E T K ROUNDS [A] [seg]     one store at a constant price (theory/21), free ends; seg: T/4 exact shifts of random segments of the level between rounds (contains shift and pairs)
  python -I theory/scripts/check_gauss_rounds.py node E T K ROUNDS [A]      one node: gas, dump, shed, a store of E steps of full power, cyclic; daily and seasonal load and wind
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ndtr, ndtri

def noise(k):
    """distribution function of g on a grid in log t, as maps t -> normal score and back"""
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]
    s = t * np.gradient(np.log(d), t); J = (s**2 * d).sum() / d.sum(); keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep]))), J
def tau(X, B=16):
    q = len(X) // B; X = X[:q * B]; return q * X.reshape(B, q, -1).mean(1).var(0) / X.var(0)

def rounds(A, a0, c, x, obs, k, R, a, rng, between=None):
    """R rounds from x, with another exact move of the density itself between them; returns observables, acceptance and seconds per round"""
    A = sp.csr_matrix(A); At = A.T.tocsr(); X, acc = [], []; t0 = time.time(); u = A @ x + a0; rho = draw(rng.normal(size=len(a0))) / u
    for it in range(R):
        rho = draw(-a * score(rho * u) + (1 - a * a)**.5 * rng.normal(size=len(u))) / u; W = k * rho**2
        lu = sla.splu((At @ sp.diags(W) @ A).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        xh = lu.solve(At @ (k * rho - W * a0) - c); nu = lu.solve(At @ (W**.5 * rng.normal(size=len(u)))); y = xh - a * (x - xh) + (1 - a * a)**.5 * nu; v = A @ y + a0
        ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); acc.append(ok)
        if ok: x, u = y, v
        if between: t_ = rho * u; x = between(x); u = A @ x + a0; rho = t_ / u          # t = rho u is independent of x, so it is kept
        X.append(obs @ x)
    return np.array(X)[R // 5:], np.mean(acc[R // 5:]), (time.time() - t0) / R
def centre(A, a0, c, x):
    At = A.T.tocsr()
    for it in range(400):                                                # interior-point centre by damped Newton steps
        u = A @ x + a0; g = c - At @ (1 / u); d = -sla.spsolve((At @ sp.diags(1 / u**2) @ A).tocsc(), g); dec = -g @ d; x = x + d / (1 + dec**.5)
        if dec < 1e-6: return x
    return x

k = float(sys.argv[{"wall": 2, "grid": 3}.get(sys.argv[1], 4)]); score, draw, J = noise(k)
if sys.argv[1] == "wall":
    a = float(sys.argv[3]) if len(sys.argv) > 3 else 0.; rng = np.random.default_rng(1); n = 4000; u = rng.exponential(size=n); rho = draw(rng.normal(size=n)) / u; out = []
    for it in range(1500):
        rho = draw(-a * score(rho * u) + (1 - a * a)**.5 * rng.normal(size=n)) / u; m = 1 / rho - 1 / (k * rho**2); v = m - a * (u - m) + (1 - a * a)**.5 * rng.normal(size=n) / (k**.5 * rho)
        w = lambda u: np.where(u > 0, -np.expm1(-2 * k * rho * np.maximum(u, 1e-300)), 0.); ok = rng.random(n) * w(u) < w(v); u = np.where(ok, v, u); out.append(u)
    X = np.array(out); print(f"k {k:g}, A {a}: score variance J = {J:.1f}; accepted {ok.mean():.3f}; mean {X.mean():.4f}, second moment {(X**2).mean():.4f} (exact 1, 2); tau of u {np.mean(tau(X)):.0f} rounds, of log u {np.mean(tau(np.log(X))):.0f}"); sys.exit()

if sys.argv[1] in ("store", "node"):
    Em, T, R = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[5]); a = float(sys.argv[6]) if len(sys.argv) > 6 else 0.; rng = np.random.default_rng(1); I = sp.identity(T, format="csr"); t = np.arange(T)
    if sys.argv[1] == "store":
        D = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T)); A = sp.vstack([I, -I, D, -D]).tocsr(); a0 = np.r_[np.zeros(T), np.full(T, Em), np.ones(2 * T - 2)]; c = np.zeros(T); x = np.full(T, Em / 2)
        obs = np.array([np.ones(T) / T, np.eye(T)[T // 2], np.where(t < T // 2, 1., -1.) / T]); names = ["mean level", "middle level", "first minus second half"]
    else:                                                                # e_t cyclic, gas g, dump w; discharge d = e_t - e_{t+1}; shed = load - wind - g - d + w >= 0
        need = 1 + .8 * np.cos(2 * np.pi * t / T) + .8 * np.cos(np.pi * t) + rng.normal(size=T); D = I - sp.csr_matrix((np.ones(T), (t, (t + 1) % T))); O = sp.csr_matrix((T, T)); sh = np.maximum(need, 0) + .2
        A = sp.bmat([[I, O, O], [-I, O, O], [D, O, O], [-D, O, O], [O, I, O], [O, -I, O], [O, O, I], [-D, -I, I]]).tocsr(); a0 = np.r_[np.zeros(T), np.full(T, Em), np.ones(2 * T), np.zeros(T), np.full(T, 4.), np.zeros(T), need]
        price = 10. + 3 * rng.normal(size=T) * (t % 7 == 0); c = np.r_[np.zeros(T), price, .5 * np.ones(T)] + 300 * (A.T @ np.r_[np.zeros(7 * T), np.ones(T)]); x = np.r_[np.full(T, Em / 2), np.full(T, 2.), np.maximum(2 - need, 0) + .5]
        obs = np.array([c, np.r_[np.zeros(T), np.ones(T), np.zeros(T)], np.r_[np.ones(T) / T, np.zeros(2 * T)], np.r_[np.where(t < T // 2, 1., -1.) / T, np.zeros(2 * T)]]); names = ["cost", "gas", "mean level", "half years"]
    def segments(e):
        e = e.copy()
        for i in range(max(1, T // 4)):
            L = int(T**rng.random()); i0 = rng.integers(1 - L, T); s, q = max(i0, 0), min(i0 + L, T); lo, hi = -e[s:q].min(), Em - e[s:q].max()
            if s > 0: d = e[s] - e[s - 1]; lo, hi = max(lo, -1 - d), min(hi, 1 - d)
            if q < T: d = e[q] - e[q - 1]; lo, hi = max(lo, d - 1), min(hi, d + 1)
            e[s:q] += rng.uniform(lo, hi)
        return e
    seg = sys.argv[-1] == "seg"; assert not seg or sys.argv[1] == "store", "the segments ignore the limits, prices and cycle of a node"
    x = centre(A, a0, c, x); X, acc, sec = rounds(A, a0, c, x, obs, k, R, a, rng, segments if seg else None); tt = tau(X)
    print(f"{sys.argv[1]} E {Em:g}, T {T}, limits {len(a0)}, k {k:g}, A {a}{', segments' if seg else ''}: accepted {acc:.2f}; " + "; ".join(f"{nm}: tau {ti:.0f}, mean {xi.mean():.3f} +- {xi.std() * (ti / len(xi))**.5:.3f}, sd {xi.std():.3f}" for nm, ti, xi in zip(names, tt, X.T)) + f"; {sec * 1e3:.1f} ms per round"); sys.exit()

N, R = int(sys.argv[2]), int(sys.argv[4]); a = float(sys.argv[5]) if len(sys.argv) > 5 else 0.; rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 1); m = int(round(N**.5)); N = m * m
idx = np.arange(N).reshape(m, m); E = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(E)
F, Gm, load, wind = 10**rng.uniform(1.5, 3.3, l), 10**rng.uniform(1.5, 3.5, N), 10**rng.uniform(2, 3.3, N), 10**rng.uniform(1.5, 3.5, N); bd = 24 * 4e-5
I, O = sp.identity(N), sp.csr_matrix((N, l)); Bal = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[E[:, 0], E[:, 1]], np.r_[np.arange(l), np.arange(l)])), (N, l)); Z = sp.csr_matrix((l, N)); Il = sp.identity(l)
A = sp.bmat([[Il, Z, Z], [-Il, Z, Z], [O, I, None], [O, -I, None], [O, None, I], [-Bal, -I, I]], format="csr"); a0 = np.r_[F, F, np.zeros(N), Gm, np.zeros(N), load - wind]; At = A.T.tocsr(); n = A.shape[1]
cg = rng.uniform(70, 160, N); c = bd * (np.r_[np.zeros(l), cg, 5 * np.ones(N)] + 3000 * (At @ np.r_[np.zeros(2 * l + 3 * N), np.ones(N)])); west = np.repeat(np.arange(m) < m / 2, m) * 2. - 1
obs = np.array([c, np.r_[np.zeros(l), np.ones(N), np.zeros(N)], np.r_[np.zeros(l + N), np.ones(N)], np.r_[np.zeros(l), west, -west]]); x = np.r_[np.zeros(l), Gm / 2, np.zeros(N)]; x[l + N:] = np.maximum(wind + Gm / 2 - load, 0) + 20.
x = centre(A, a0, c, x)
X, acc, sec = rounds(A, a0, c, x, obs, k, R, a, rng); T = tau(X)
print(f"N {N}, n {n}, limits {len(a0)}, k {k:g}, A {a}: accepted {acc:.2f}; tau in rounds: cost {T[0]:.0f}, gas {T[1]:.0f}, dump {T[2]:.0f}, left-right {T[3]:.0f}; mean cost {X[:, 0].mean():.2f} +- {X[:, 0].std() * (T[0] / len(X))**.5:.2f}, gas {X[:, 1].mean() / 1e3:.4f} +- {X[:, 1].std() / 1e3 * (T[1] / len(X))**.5:.4f} GW; {sec * 1e3:.1f} ms per round")
