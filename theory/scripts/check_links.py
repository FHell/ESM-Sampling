"""Flows over DC links parallel to an AC grid, one time step, Gaussian rounds (theory/27): why they are slow and two remedies.
  all    every limit has a variable
  list   line and link limits that a pilot run never brought closer than Z of the pilot's spread get no variable; they are checked in the accept test (exact, Prop. 22: the list is fixed)
  draw   all limits, and after every round one exact draw per link along its circulation (link up, lines answer by the voltage law, injections held)
  python -I theory/scripts/check_links.py M NLINKS ROOM K A [Z]        M x M nodes; ROOM: line capacity over the mean load; about a minute
"""
import sys, time, numpy as np
from scipy.special import ndtr, ndtri
m, nl, room, k, a = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); Zp = float(sys.argv[6]) if len(sys.argv) > 6 else 3.; q = (1 - a * a)**.5; g0 = np.random.default_rng(5); rng = np.random.default_rng(1); N = m * m; idx = np.arange(N).reshape(m, m); C = 48
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)
Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(-.3, .3, l); load = 10**g0.uniform(2, 3.3, N); Fm = room * load.mean() * g0.uniform(.6, 1.6, l)
K = np.zeros((l, N)); K[np.arange(l), Ed[:, 0]] = 1; K[np.arange(l), Ed[:, 1]] = -1; Lp = np.linalg.pinv(K.T @ (b[:, None] * K)); PT = b[:, None] * K @ Lp                       # flows from injections
Lk = np.array([g0.choice(N, 2, replace=False) for _ in range(nl)]).reshape(nl, 2); KL = np.zeros((nl, N)); KL[np.arange(nl), Lk[:, 0]] = 1; KL[np.arange(nl), Lk[:, 1]] = -1; FL = room * load.mean() * g0.uniform(.8, 1.6, nl)
# coordinates: gas g_i in [0, G_i], dump d_i >= 0 (i > 0: balance fixes gas of node 0), link flows f; injections g - d - load - KL' f
G = 1.6 * load; wind = np.where(g0.random(N) < .4, 2.2 * load, 0.); cg = g0.uniform(70, 160, N) * 24 * 4e-5; cd = np.full(N, 5 * 24 * 4e-5)
n = 2 * N - 1 + nl; E = np.zeros((N, n)); e0 = np.zeros(N)                       # injection as an affine function of the coordinates
gas = np.zeros((N, n)); gas[1:, :N - 1] = np.eye(N - 1); dmp = np.zeros((N, n)); dmp[:, N - 1:2 * N - 1] = np.eye(N); lk = np.zeros((nl, n)); lk[:, 2 * N - 1:] = np.eye(nl); gas[0] = dmp.sum(0) - gas[1:].sum(0); g00 = np.zeros(N); g00[0] = (load - wind).sum()
inj = gas - dmp - KL.T @ lk; i0 = g00 + wind - load; fl = PT @ inj; f0 = PT @ i0
A = np.r_[gas, -gas, dmp, fl, -fl, lk, -lk]; b0 = np.r_[g00, G - g00, np.zeros(N), Fm + f0, Fm - f0, FL, FL]; c = cg @ gas + cd @ dmp; nn = 3 * N; M_ = len(A)
def centre(x, b0):
    for _ in range(200):
        u = A @ x + b0; g = c - A.T @ (1 / u); H = (A.T / u**2) @ A; dx = -np.linalg.solve(H, g); s = min(1, .9 / max(1e-9, (-(A @ dx) / u).max())); x = x + s * dx
        if -g @ dx < 1e-9: break
    return x
from scipy.optimize import linprog
r_ = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[-A, np.linalg.norm(A, axis=1)], b_ub=b0, bounds=[(None, None)] * (n + 1), method="highs"); x0 = centre(r_.x[:n], b0)
def tau(X):                                                                      # rounds x chains x coordinates
    X = X - X.mean((0, 1)); s2 = (X**2).mean((0, 1)); R = len(X); J = min(400, R // 3); F = np.fft.rfft(X, 2 * R, axis=0); ac = np.fft.irfft(np.abs(F)**2, axis=0)[:J].mean(1) / (R - np.arange(J))[:, None] / s2; out = []
    for i in range(X.shape[2]):
        g = ac[:, i]; t, j = 1., 1
        while j + 1 < J and g[j] + g[j + 1] > .02: t += 2 * (g[j] + g[j + 1]); j += 2
        out.append(t)
    return np.array(out)
def run(use, R, way, x=None, warm=40):
    x = np.tile(x0, (C, 1)) if x is None else x.copy(); Au = A[use]; u = x @ A.T + b0; t = draw(rng.normal(size=(C, use.sum()))); X, acc = [], []; D = -lk.T * 0
    if way == "draw": Dl = np.zeros((nl, n)); Dl[:, 2 * N - 1:] = np.eye(nl); Hl = Dl @ A.T
    for it in range(R + warm):
        uu = u[:, use]; t = draw(-a * score(t) + q * rng.normal(size=uu.shape)); rho = t / uu; W = k * rho**2; P = np.einsum("ca,ai,aj->cij", W, Au, Au, optimize=True); Lc = np.linalg.cholesky(P); dx = np.linalg.solve(P, ((k * rho * (1 - rho * uu)) @ Au - c)[..., None])[..., 0]; nu = np.linalg.solve(np.swapaxes(Lc, 1, 2), rng.normal(size=(C, n))[..., None])[..., 0]
        s = 1. if it >= warm else np.minimum(1, .8 / np.maximum(1e-9, (-(dx @ A.T) / u).max(1) * (1 + a)))[:, None]; y = x + s * (1 + a) * dx + q * nu; v = y @ A.T + b0; ok = v.min(1) > 0; vs = v[:, use].clip(1e-300)
        if it >= warm: ok &= np.log(rng.random(C)) < (np.log(-np.expm1(-2 * k * rho * vs)) - np.log(-np.expm1(-2 * k * rho * uu))).sum(1); acc.append(ok.mean())
        x = np.where(ok[:, None], y, x); u = x @ A.T + b0
        t = np.clip(rho * u[:, use], 1e-9, 1 + 9 / k**.5)                          # before the exact draws, and kept there: t is independent of the state, rho is not
        if way == "draw":
            for j in range(nl): h = Hl[j]; rat = -u / np.where(h == 0, 1, h); lo = np.where(h > 1e-12, rat, -np.inf).max(1); hi = np.where(h < -1e-12, rat, np.inf).min(1); s_ = lo + (hi - lo) * rng.random(C); x = x + s_[:, None] * Dl[j]; u = u + s_[:, None] * h                                # cost of a circulation is 0
        if it >= warm: X.append(x @ np.r_[gas, dmp, lk, fl].T)
    return np.array(X), np.mean(acc), x
every = np.ones(M_, bool); X, ac, xe = run(every, 500, "all"); res = {}
F = np.concatenate([X[..., 2 * N + nl:], X[..., 2 * N:2 * N + nl]], -1); lim = np.r_[Fm, FL]; fo = np.r_[f0, np.zeros(nl)]; F = F + fo; sd = F.std((0, 1)); far = np.r_[(lim + F.min((0, 1))) > Zp * sd, (lim - F.max((0, 1))) > Zp * sd]; L1 = l + nl
use = every.copy(); use[nn:nn + l] = ~far[:l]; use[nn + l:nn + 2 * l] = ~far[L1:L1 + l]; use[nn + 2 * l:nn + 2 * l + nl] = ~far[l:L1]; use[nn + 2 * l + nl:] = ~far[L1 + l:]
print(f"{N} nodes, {l} lines, {nl} links, k {k:g}, A {a}: {M_} limits, {2 * L1} of them for flows; the list keeps {use[nn:].sum()}; spread of link flows over their capacity " + " ".join(f"{v:.2f}" for v in (sd[l:] / FL)))
for way, us in (("all", every), ("list", use), ("draw", every)):
    X, ac, _ = run(us, 1500, way, xe); t = tau(X); mn = X.mean((0, 1)); res[way] = mn; q_ = lambda v: f"median {np.median(v):5.1f} largest {v.max():5.1f}"
    print(f"   {way:5s} accepted {ac:.3f}; tau, rounds: links {q_(t[2 * N:2 * N + nl])}; lines {q_(t[2 * N + nl:])}; gas {q_(t[:N])}; largest difference of a mean to 'all', in spreads {np.abs((mn - res['all']) / X.std((0, 1))).max():.3f}")
