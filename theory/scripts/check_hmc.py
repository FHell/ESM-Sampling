"""Step 2 of a round (08 par. 8.3) by one Hamiltonian trajectory for all coordinates at once (theory/19_solver_ideas.md). Flat density, b = 0.

pi_r ~ exp(-c.x) prod u_a^k exp(-r_a u_a) is smooth and, in the metric M = k sum a a'/v_a^2 with v_a = k/r_a, close to a standard normal; M depends on r only.
Two integrators: plain leapfrog, and "rot": the Gaussian part (centre and M depend on r only) is a rotation and done exactly, only the rest is kicked.
  python -I theory/scripts/check_hmc.py count                 leapfrog steps for acceptance 0.65 against the number of limits n (quadrature)
  python -I theory/scripts/check_hmc.py grid N K STEPS ROUNDS [SEED] [rot]  one step of a grid of N nodes: acceptance, passes (1 + 2 sum rho, rounds) of cost, gas, dump, balance
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.stats import gamma

if sys.argv[1] == "count":
    # worst case: n independent limits; in s = u/v the potential is k (s - log s), mass k, s ~ Gamma(k)/k; mean energy error mu per limit, n mu = 0.41 at acceptance 0.65
    print("leapfrog steps of a trajectory of length pi/2 for acceptance 0.65, n independent limits")
    for k, rot in [(k, v) for v in (False, True) for k in (4, 8, 16, 32)]:
        g = np.linspace(np.log(gamma.ppf(1e-13, k)), np.log(gamma.isf(1e-13, k)), 700); y = np.exp(g); ws = gamma.pdf(y, k) * y * (g[1] - g[0]); z = np.linspace(-7.5, 7.5, 241); wz = np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * (z[1] - z[0])
        mus = []; Ls = np.unique(np.round(np.geomspace(3, 400, 40)).astype(int))
        for L in Ls:
            h = np.pi / 2 / L; s = np.repeat((y / k)[:, None], len(z), 1); p = np.repeat(z[None] / np.sqrt(k), len(y), 0); H0 = k * (s - np.log(s) + p * p / 2); bad = np.zeros(s.shape, bool)
            F = (lambda s: -(s - 1)**2 / s) if rot else (lambda s: 1 - 1 / s); p = p - h / 2 * F(s)
            for i in range(L):
                s, p = (1 + np.cos(h) * (s - 1) + np.sin(h) * p, np.cos(h) * p - np.sin(h) * (s - 1)) if rot else (s + h * p, p); bad |= s <= 0; s = np.where(bad, 1., s); p = p - (h if i < L - 1 else h / 2) * F(s)
            d = np.where(bad, np.inf, k * (s - np.log(s) + p * p / 2) - H0)
            W = ws[:, None] * wz; mus.append(((np.where(bad, 0, np.minimum(d * d, 25)) * W).sum() / 2, (bad * W).sum()))    # mean error = half its variance; share that crosses the wall
        mus = np.array(mus)
        out = []
        for n in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
            ok = np.where((n * mus[:, 0] < .41) & (n * mus[:, 1] < .1))[0]; out.append(str(Ls[ok[0]]) if len(ok) else "-")
        print(f"  {'rot  ' if rot else 'plain'} k {k:3d}: " + "  ".join(f"n=1e{i + 3}: {v:>4s}" for i, v in enumerate(out)))
else:
    N, k, L, R = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 1); rot = sys.argv[-1] == "rot"; m = int(round(N**.5)); N = m * m; t0 = time.time()
    idx = np.arange(N).reshape(m, m); E = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(E)
    F, Gm, load, wind = 10**rng.uniform(1.5, 3.3, l), 10**rng.uniform(1.5, 3.5, N), 10**rng.uniform(2, 3.3, N), 10**rng.uniform(1.5, 3.5, N); bd = 24 * 4e-5
    I, O = sp.identity(N), sp.csr_matrix((N, l)); Bal = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[E[:, 0], E[:, 1]], np.r_[np.arange(l)] .repeat(1).tolist() * 2)), (N, l)); Z = sp.csr_matrix((l, N)); Il = sp.identity(l)
    # coordinates: flows, gas, dump; shed = load - wind - gas - inflow + dump >= 0
    A = sp.bmat([[Il, Z, Z], [-Il, Z, Z], [O, I, None], [O, -I, None], [O, None, I], [-Bal, -I, I]], format="csr"); a0 = np.r_[F, F, np.zeros(N), Gm, np.zeros(N), load - wind]; At = A.T.tocsr(); n = A.shape[1]
    cg = rng.uniform(70, 160, N); c = bd * (np.r_[np.zeros(l), cg, 5 * np.ones(N)] + 3000 * (At @ np.r_[np.zeros(2 * l + 3 * N), np.ones(N)])); west = np.repeat(np.arange(m) < m / 2, m) * 2. - 1
    obs = np.array([c, np.r_[np.zeros(l), np.ones(N), np.zeros(N)], np.r_[np.zeros(l + N), np.ones(N)], np.r_[np.zeros(l), west, -west]]); x = np.r_[np.zeros(l), Gm / 2, np.zeros(N)]; x[l + N:] = np.maximum(wind + Gm / 2 - load, 0) + 20.
    for it in range(300):                                                    # start: the interior-point centre, minimum of c.x - sum log u, by damped Newton steps
        u = A @ x + a0; g = c - At @ (1 / u); d = -sla.spsolve((At @ sp.diags(1 / u**2) @ A).tocsc(), g); dec = -g @ d; du = A @ d; x = x + d / (1 + dec**.5)
        if dec < 1e-6: break
    X, acc = [], []
    for it in range(R):
        u = A @ x + a0; r = rng.gamma(k, size=len(u)) / u; w = r * r / k; M = (At @ sp.diags(w) @ A).tocsc(); lu = sla.splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        grad = lambda u: c + At @ (r - k / u); U = lambda x, u: c @ x + r @ u - k * np.log(u).sum()
        q = lu.solve(At @ (np.sqrt(w) * rng.normal(size=len(u)))); H0 = U(x, u) + q @ (M @ q) / 2; h = np.pi / 2 / L * rng.uniform(.8, 1.2) * (.1 if it < R // 20 else 1); y, ok = x.copy(), True   # q: velocity
        x0 = lu.solve(At @ (w * (k / r - a0)) - c); F = (lambda y, u: lu.solve(grad(u)) - (y - x0)) if rot else (lambda y, u: lu.solve(grad(u))); q = q - h / 2 * F(y, u)
        for i in range(L):
            y, q = (x0 + np.cos(h) * (y - x0) + np.sin(h) * q, np.cos(h) * q - np.sin(h) * (y - x0)) if rot else (y + h * q, q); uy = A @ y + a0
            if uy.min() <= 0: ok = False; break
            q = q - (h if i < L - 1 else h / 2) * F(y, uy)
        a = ok and np.log(rng.random()) < H0 - U(y, uy) - q @ (M @ q) / 2; acc.append(a); x = y if a else x; X.append(obs @ x)
    X = np.array(X)[R // 5:]; B = 16; q = len(X) // B; X = X[:q * B]; tau = q * X.reshape(B, q, -1).mean(1).var(0) / X.var(0)
    print(f"N {N}, n {n}, limits {len(a0)}, k {k:g}, {L} {'rot' if rot else 'plain'} steps: accepted {np.mean(acc[R // 5:]):.2f}; tau in rounds: cost {tau[0]:.0f}, gas {tau[1]:.0f}, dump {tau[2]:.0f}, left-right {tau[3]:.0f} (batches of {q}); mean cost {X[:, 0].mean():.2f} +- {X[:, 0].std() * (tau[0] / len(X))**.5:.2f}, gas {X[:, 1].mean() / 1e3:.3f} +- {X[:, 1].std() / 1e3 * (tau[1] / len(X))**.5:.3f} GW; {(time.time() - t0) / R * 1e3:.0f} ms per round")
