"""theory/31 par. 31.27: the gap lambda_1 of L (metric M = sum theta''(u_a) n_a n_a', theta'' = 1/u for changes, 1/(u (1 + (u/r)^3)) for levels, r the usual change under the prices, 1 at flat ones) and the crowding at rare states.
  python -I check_gap.py store       one store, any prices: K with Var f <= K E grad f' M^-1 grad f for ALL functions f of the path (backward recursion of 21 par. 21.3 with M in place of G), so lambda_1 >= 1/K; r = 1 throughout, and r the store's own. 15 s
  python -I check_gap.py size [E]    the same in an endless year at flat prices, stores up to 80 steps (25 s; one size: 120 takes 70 s)
  python -I check_gap.py sigma       the one inequality the proof needs: sigma(e) >= c min(1, u^-4). 2 s
  python -I check_gap.py system      the argument for any polytope (Prop. 69) on polygons with and without costs, every inequality of the chain. 5 s
  python -I check_gap.py crowding SECONDS    largest crowding found with three weights of the level limits, hill climbing over all states; and of the two parts bounded in Lemma 71"""
import sys, time, numpy as np, scipy.linalg as sl
from multiprocessing import Pool
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import eigs, LinearOperator
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from check_store_bound import problem, steps, flux
def far(u, m=3): u = np.maximum(u, 1e-12); return np.where(u > 1e-9, 1 / (u * (1 + u**m)), 0.0)
def finite_first(K, st, n, d, logh, lev):
    "as check_store_bound.finite, but the first level has the weight of every level, and no shift term"
    lam = np.zeros(n + 1)
    for s in range(len(st) - 1, -1, -1):
        new = np.empty(n + 1)
        for j, (lo, hi, w, a, iu, B, lv) in enumerate(st[s]):
            L = lam[lo:hi + 1] + lv; b = 1 - a; H = K * np.eye(B.shape[1]) - B.T @ ((w * (iu + L))[:, None] * B); g = B.T @ (w * (L * a - iu * b))
            try: c = np.linalg.cholesky(H)
            except np.linalg.LinAlgError: return False
            v = np.linalg.solve(c, g); new[j] = (w * (iu * b * b + L * a * a)).sum() + v @ v
        lam = new
        if lam.max() > 1e8: return False
    k = np.exp(logh[0] - logh[0].max()); kc = (k[1:] + k[:-1]) / 2; q, qc = k / (kc.sum() * d), kc / (kc.sum() * d); w = q * d; w[[0, -1]] /= 2
    _, _, B = flux(qc, q, d); return np.linalg.eigvalsh(K * np.eye(n - 1) - B.T @ ((w * (lev + lam))[:, None] * B))[0] > 0
def spread(n, d, c, p, logh, st):
    "forward law of the levels: standard deviation of each change given the level before, averaged"
    k = np.exp(logh[0] - logh[0].max()); w = np.full(n + 1, d); w[[0, -1]] /= 2; r = k * w; r /= r.sum(); out = []
    for row in st:
        new = np.zeros(n + 1); v = 0.0
        for j, (lo, hi, w, a, iu2, B, lv) in enumerate(row): z = (np.arange(lo, hi + 1) - j) * d; m = (w * z).sum(); v += r[j] * ((w * z * z).sum() - m * m); new[lo:hi + 1] += r[j] * w
        out.append(v); r = new / new.sum()
    return np.array(out)
def bound(E, T, c, prices, theta, seed, own):
    n, d, p, logh = problem(E, T, c, prices, theta, seed); st = steps(n, d, c, p, logh, 0.0); x = np.arange(n + 1) * d; v = spread(n, d, c, p, logh, st) * 3
    # own clock: variance of the change near t (1 at flat prices), smoothed over the time the store needs to move by itself
    V = np.empty(T + 1)
    for t in range(T + 1):
        k = 1
        while v[max(0, t - k):t + k].sum() < E * E / 4 and k < T: k += 1
        V[t] = min(1.0, v[max(0, t - k):t + k].mean())
    th = lambda u, s: np.where(u > 1e-9, 1 / (np.maximum(u, 1e-12) * (1 + np.maximum(u, 1e-12)**3 / s**1.5)), 0.0) if own else far(u)
    levs = [th(x, V[t]) + th(E - x, V[t]) for t in range(T + 1)]
    st = [[(lo, hi, w, a, np.where(iu2 > 0, 1 / np.maximum(1 - z, 1e-12) + 1 / np.maximum(1 + z, 1e-12), 0.0), B, levs[s + 1][lo:hi + 1]) for j, (lo, hi, w, a, iu2, B, _) in enumerate(row) for z in [(np.arange(lo, hi + 1) - j) * d]] for s, row in enumerate(st)]
    lo, hi = 0.25, 0.5
    while not finite_first(hi, st, n, d, logh, levs[0]): lo, hi = hi, 2 * hi
    while hi / lo > 1.03: mid = (lo * hi)**0.5; lo, hi = (lo, mid) if finite_first(mid, st, n, d, logh, levs[0]) else (mid, hi)
    return hi, V.min(), V.max()
def store():
    rows = [(4, T, c, "day", th, 1, own) for th, c, Ts in ((5.0, 6, (60, 240, 720)), (5.0, 12, (240,)), (10.0, 12, (60, 240, 720))) for T in Ts for own in (0, 1)] + [(10, T, 4, "day", 5.0, 1, own) for T in (240, 720) for own in (0, 1)] + [(4, 240, 12, "rare", 10.0, 1, 1), (4, 240, 8, "random", 10.0, 1, 1), (4, 240, 8, "step", 5.0, 1, 1), (3, 100, 12, "flat", 0.0, 1, 0), (10, 200, 4, "flat", 0.0, 1, 0)]
    with Pool(14) as P: out = P.starmap(bound, rows, chunksize=1)
    for r, o in zip(rows, out): print("E %4g T %4d cells %2d prices %-6s %4g  %-9s K %6.2f, gap >= %.2f   (r^2 %.3f to %.3f)" % (*r[:5], "own r" if r[6] else "r = 1", o[0], 1 / o[0], *o[1:]))
def size(Es=(5, 10, 20, 40, 80)):
    rows = [(E, c, "M") for E, c in ((3, 3), (3, 6), (3, 12), (10, 6))] * (len(Es) > 1) + [(E, 2, "M") for E in Es]
    with Pool(12) as P:
        for r, k in zip(rows, P.imap(endless, rows)): print("E %3g cells %2d: K %.2f" % (r[0], r[1], k), flush=True)
def build(E, c):
    n = round(E * c); d = 1 / c; x = np.arange(n + 1) * d; i = np.arange(n + 1); h = np.sin(np.pi * (x + 0.6) / (E + 1.2))
    A = np.zeros((n + 1, n + 1))
    for j in range(n + 1): lo, hi = max(0, j - c), min(n, j + c); A[j, lo:hi + 1] = d; A[j, lo] /= 2; A[j, hi] /= 2
    w0 = np.full(n + 1, d); w0[[0, -1]] /= 2
    val, vec = np.linalg.eig(A); k = np.argmax(val.real); h = np.abs(vec[:, k].real); h /= h.max()
    m = 2 * c + 1; W = np.zeros((n + 1, m)); a_ = np.zeros((n + 1, m)); iu = np.zeros((n + 1, m)); B = np.zeros((n + 1, m, m - 2)); idx = np.zeros((n + 1, m), int)
    for j in range(n + 1):
        lo, hi = max(0, j - c), min(n, j + c); r = np.arange(lo, hi + 1); q = h[r]; qc = (q[1:] + q[:-1]) / 2; N = qc.sum() * d; q = q / N; qc = qc / N; Q, R, b = flux(qc, q, d); dn, up = float(j > c) + .5 * (j == c), float(j + c < n) + .5 * (j + c == n); o = lo - (j - c); s = slice(o, o + len(r)); ww = q * d; ww[[0, -1]] /= 2
        z = (r - j) * d; W[j, s] = ww; a_[j, s] = (dn * q[0] * R + up * q[-1] * Q) / q; iu[j, s] = np.where(np.abs(z) < 1 - 1e-9, 1 / np.maximum(1 - z, 1e-12) + 1 / np.maximum(1 + z, 1e-12), 0); B[j, s, :b.shape[1]] = b; idx[j, s] = r
    return n, d, x, h, W, a_, iu, B, idx
def ok(K, D, T, lev):
    n, d, x, h, W, a, iu, B, idx = D; lam = np.zeros(n + 1); I = K * np.eye(B.shape[2]); b = 1 - a; base = np.einsum("jki,jk,jkl->jil", B, W * iu, B)
    for t in range(T):
        L = (lam + lev)[idx]; WL = W * L; H = I - base - np.einsum("jki,jk,jkl->jil", B, WL, B); gg = np.einsum("jki,jk->ji", B, WL * a - W * iu * b)
        try: c = np.linalg.cholesky(H)
        except np.linalg.LinAlgError: return False, t
        v = np.linalg.solve(H, gg[..., None])[..., 0]; new = (W * iu * b * b + WL * a * a).sum(1) + (v * gg).sum(1)
        if new.max() > 1e6: return False, t
        if np.abs(new - lam).max() < 1e-11: lam = new; break
        lam = new
    k = h * h; kc = (k[1:] + k[:-1]) / 2; q, qc = k / (kc.sum() * d), kc / (kc.sum() * d); w = q * d; w[[0, -1]] /= 2; _, _, Bf = flux(qc, q, d)
    return np.linalg.eigvalsh(K * np.eye(n - 1) - Bf.T @ ((w * (lev + lam))[:, None] * Bf))[0] > 0, t
def endless(j):
    E, c, kind = j; D = build(E, c); x = D[2]; lev = far(x) + far(E - x) if kind == "M" else (np.minimum(1, 1 / np.maximum(x, .5 / c)**4) * (x > 0) + np.minimum(1, 1 / np.maximum(E - x, .5 / c)**4) * (x < E) if kind == "far" else 0 * x); lo, hi = 0.5, 1.0; T = int(6 * E * E + 200)
    while not ok(hi, D, T, lev)[0]: lo, hi = hi, 2 * hi
    while hi / lo > 1.03: mid = (lo * hi)**0.5; r = ok(mid, D, T, lev); lo, hi = (lo, mid) if r[0] else (mid, hi)
    return hi
def sigma():
    "h > 0 with K h = kappa h; lam = (ln h)', l = -lam', a and U = 1 - a of 21 par. 21.2; sigma = E[a U l | e] / 2 (+ wall end). Cells of 1 / c, h linear in between"
    for E in (2.5, 4, 5.3, 8, 10, 20, 40, 80, 160):
        c = 80 if E <= 20 else 40; n = round(E * c); d = 1 / c; x = np.arange(n + 1) * d; h = np.sin(np.pi * (x + 0.6) / (E + 1.2))
        def K(h): S = np.r_[0, np.cumsum((h[1:] + h[:-1]) / 2)] * d; i = np.arange(n + 1); return S[np.minimum(i + c, n)] - S[np.maximum(i - c, 0)]
        val, vec = eigs(LinearOperator((n + 1, n + 1), matvec=lambda v: K(np.ravel(v))), k=1, which='LR', v0=h, ncv=60, tol=1e-12); kap = val[0].real; h = np.abs(vec[:, 0].real); h = (h + h[::-1]) / 2; h /= h.max()
        i = np.arange(n + 1); hp = np.where(i + c <= n, h[np.minimum(i + c, n)], 0.0); hm = np.where(i - c >= 0, h[np.maximum(i - c, 0)], 0.0); lam = (hp - hm) / (kap * h); l = -np.gradient(lam, d)
        l[np.abs(i - c) <= 1] = np.nan; l[np.abs(i - n + c) <= 1] = np.nan; l = np.interp(x, x[~np.isnan(l)], l[~np.isnan(l)]); l[np.minimum(x, E - x) < 1] = np.interp(np.minimum(x, E - x), x, l)[np.minimum(x, E - x) < 1]; sig = np.empty(n + 1)
        for j in range(n + 1):
            lo, hi = max(0, j - c), min(n, j + c); q = h[lo:hi + 1] / (kap * h[j]); w = np.full(hi - lo + 1, d); w[[0, -1]] /= 2; m = q * w; Q = np.r_[0, np.cumsum((q[1:] + q[:-1]) / 2 * d)]; Q /= Q[-1]
            dn, up = j - c >= 0, j + c <= n; a = np.clip((dn * q[0] * (1 - Q) + up * q[-1] * Q) / q, 0, 1); sig[j] = 0.5 * (m * a * (1 - a) * np.maximum(l[lo:hi + 1], 0)).sum() + (0 if dn and up else q[0] * q[-1])
        th = far(x) + far(E - x); r = np.minimum(x, E - x); th1 = np.minimum(1, 1 / np.maximum(r, 1e-9)**4) ; ratio = sig / th1; k = np.argmin(ratio[1:-1]) + 1; rho = np.maximum(1, r)
        print("E %5g: kappa %.6f, pi/mu - E = %.3f; l rho^2 from %.3f; sigma / min(1, u^-4): least %.4f at level %.2f, in the middle %.4f; largest h(e)/h(e') at distance 1: %.2f" % (E, kap, np.pi / mu(kap) - E, np.nanmin(l * rho**2), ratio[k], x[k], ratio[n // 2], max((h[c:] / h[:-c]).max(), (h[:-c] / h[c:]).max())))
def mu(kap):
    lo, hi = 1e-6, 3.0
    for _ in range(80): m = (lo + hi) / 2; lo, hi = (m, hi) if 2 * np.sin(m) / m > kap else (lo, m)
    return lo
def polygon(P, c, deg=7, nq=60):
    "rooms u_a = b_a - n_a x; phi = sum u ln u / ubar; law e^{-c x}; polynomials up to deg"
    P = np.array(P, float); k = len(P); N = []; b = []
    for i in range(k): e = P[(i + 1) % k] - P[i]; n = np.array([e[1], -e[0]]) / np.hypot(*e); N.append(n); b.append(n @ P[i])
    N, b = np.array(N), np.array(b); g, w = leggauss(nq); g = (g + 1) / 2; w = w / 2; X, W = [], []; o = P.mean(0)
    s, t = np.meshgrid(g, g, indexing="ij"); ws = np.outer(w * g, w)
    for i in range(k): a, d = P[i] - o, P[(i + 1) % k] - o; X.append((o + s[..., None] * (a + t[..., None] * (d - a))).reshape(-1, 2)); W.append((ws * abs(a[0] * d[1] - a[1] * d[0])).ravel())
    X, W = np.concatenate(X), np.concatenate(W); W = W * np.exp(-X @ c); W /= W.sum(); u = b - X @ N.T; ub = W @ u; m = W @ X; Cov = (W[:, None] * (X - m)).T @ (X - m); H = (N.T / ub**2) @ N; Lam = np.linalg.eigvalsh(np.diag(1 / ub) @ N @ Cov @ N.T @ np.diag(1 / ub))[-1]
    r = np.abs(X - m).max(0); Z = (X - m) / r; V = [np.polynomial.legendre.legvander(Z[:, i], deg) for i in (0, 1)]; dV = [np.stack([np.polynomial.legendre.legval(Z[:, i], np.polynomial.legendre.legder(np.eye(deg + 1)[j])) if j else 0 * Z[:, 0] for j in range(deg + 1)], 1) / r[i] for i in (0, 1)]
    ij = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i) if i + j]; F = np.stack([V[0][:, i] * V[1][:, j] for i, j in ij], 1); F -= W @ F; G = np.stack([np.stack([dV[0][:, i] * V[1][:, j], V[0][:, i] * dV[1][:, j]], 1) for i, j in ij], 2)
    M = np.einsum("qa,ai,aj->qij", 1 / (u * ub), N, N); q = np.linalg.solve(M, G); p = np.einsum("ai,qik->qak", N, q) / u[:, :, None]; form = lambda A, B: np.einsum("q,qik,qil->kl", W, A, B)
    var = (W[:, None] * F).T @ F; Gam = form(G, q); Gam = (Gam + Gam.T) / 2; Con = form(G, np.linalg.solve(H, G)); PP = form(p, p); LL = Gam @ np.linalg.solve(var, Gam)   # E (L u)^2 projected on the polynomials
    e = lambda A, B: sl.eigh(A, B, eigvals_only=True); return Lam, e(var, Con)[-1] / Lam, e(Con, PP)[-1], 1 / e(var, Gam)[-1], e(PP, LL)[-1]
def system():
    print("%-24s %7s %22s %28s %8s %16s %18s" % ("", "crowd", "Var/(crowd grad'H grad)", "grad'H grad / sum p^2 (<=1)", "gap", "sum p^2/(Lu)^2", "bound of the gap"))
    tri = [(0, 0), (1, 0), (0, 1)]; sq = [(0, 0), (1, 0), (1, 1), (0, 1)]; cut = [(0, 0), (1, 0), (1, .6), (.6, 1), (0, 1)]; a = np.radians(5); flat = [(0, 0), (2, 0), (2, .8), (1, .8 + np.tan(a)), (0, .8)]; hexa = [(np.cos(t), np.sin(t)) for t in np.arange(6) * np.pi / 3]; strip = [(0, 0), (12, 0), (12, 1), (0, 1)]
    for name, P in (("triangle", tri), ("square", sq), ("cut square", cut), ("hexagon", hexa), ("corner of 170 degrees", flat), ("strip 12 x 1", strip)):
        for c in ((0, 0), (8, 3)):
            if name.startswith("strip") and c[0]: c = (1, 3)
            L, k, r, g, A = polygon(P, np.array(c, float)); print("%-24s %7.2f %22.2f %28.2f %8.2f %16.2f %18.2f" % (name + (" cost" if c[0] else ""), L, k, r, g, A, (k * L * A)**-0.5))
def rooms(z, E): # z: start level share, then logits of the change within what is allowed
    T = len(z) - 1; l = np.empty(T + 1); a = np.empty(T); b = np.empty(T); s = 1 / (1 + np.exp(-z)); s1 = 1 / (1 + np.exp(z)); l[0] = E * s[0]; dn = [l[0]]; up = [E * s1[0]]
    for t in range(T):
        lo, hi = min(1, dn[-1]), min(1, up[-1]); w = lo + hi; x = -lo + w * s[t + 1]; b[t] = (1 - lo) + w * s[t + 1]; a[t] = (1 - hi) + w * s1[t + 1]
        dn.append((dn[-1] - lo) + w * s[t + 1]); up.append((up[-1] - hi) + w * s1[t + 1])
    return np.maximum(a, 1e-14), np.maximum(b, 1e-14), np.maximum(np.array(dn), 1e-14), np.maximum(np.array(up), 1e-14)
def correlations(a, b, e, f):
    "correlations of (changes, levels) in tau = M^-1. M is a resistor chain (links r = 1/(1/a+1/b), leaks g = theta''(e) + theta''(f)): only sums and products of positive numbers, because the inverse in double precision is wrong at rooms of 1e-11 (it gave 14 for a true 1.0)"
    T = len(a); r = a * b / (a + b); g = far(e) + far(f); L = np.empty(T); R = np.empty(T); q = g[0]
    for i in range(T): L[i] = q; q = g[i + 1] + q / (1 + r[i] * q)
    q = g[T]
    for i in range(T - 1, -1, -1): R[i] = q; q = g[i] + q / (1 + r[i] * q)
    rl, rr = r * L, r * R; left = np.r_[0, np.cumsum(np.log1p(rl))]; right = np.r_[0, np.cumsum(np.log1p(rr))]; n = np.arange(T + 1); up = n[:, None] <= n; ts = 1 / (g + np.r_[0, L / (1 + rl)] + np.r_[R / (1 + rr), 0])
    P = np.where(up, np.exp(-np.abs(right[None] - right[:, None])), np.exp(-np.abs(left[None] - left[:, None]))); cl = P * np.sqrt(ts[:, None] / ts)                                            # potential at t for a unit at s
    rest = 1 / L + 1 / R; tx = r * rest / (r + rest); lx = np.where(n[:, None] > n[None, :T], P[:, 1:] * rl / (1 + rl), -P[:, :T] * rr / (1 + rr)) * np.sqrt(ts)[:, None] / np.sqrt(tx)
    I = r / (r + rest); v = -(I / L)[None] * np.exp(-np.abs(left[1:, None] - left[None, :T])); xx = v * (rl / (1 + rl))[:, None] / np.sqrt(tx[:, None] * tx); xx = np.triu(xx, 1); return np.block([[xx + xx.T + np.eye(T), lx.T], [lx, cl]])
def value(z, E, kind, near):
    a, b, e, f = rooms(z, E); T = len(a); C = correlations(a, b, e, f); r = np.r_[1, np.minimum(a, b)]; u = np.minimum(e, f); lev = np.minimum(1, (1 if kind == "1/u2" else r)**2 / u**2) * (u < near)
    w = np.sqrt(np.r_[np.full(T, 1.0 * (kind != "levels")), lev * (kind != "changes")]); return np.linalg.eigvalsh(w[:, None] * C * w)[-1]
def climb(j):
    E, T, kind, near, seed, sec = j; rng = np.random.default_rng(seed); t0 = time.time(); best = 0; bz = None; cur = None
    while time.time() - t0 < sec:
        if cur is None or rng.random() < .002:
            z = rng.normal(size=T + 1) * rng.choice([1, 3, 8])
            if rng.random() < .5: z[1:] = rng.choice([-1, 1]) * (-1)**np.arange(T) * rng.uniform(2, 14) + rng.normal(size=T); z[0] = -rng.uniform(1, 12)
            if rng.random() < .3: z[1:] += rng.normal() * 3
            cur = value(z, E, kind, near); zc = z; st = 1.0
        z = zc.copy(); m = rng.random(T + 1) < rng.choice([1 / T, .1, .5, 1]); z[m] += st * rng.normal(size=m.sum()) * rng.choice([.2, 1, 3]); z = np.clip(z, -25, 25); v = value(z, E, kind, near)
        if v > cur: cur, zc = v, z
        if cur > best: best, bz = cur, zc.copy()
    return best
def crowding(sec):
    rows = [(E, T, k, n) for E, T in ((4, 20), (4, 40), (10, 40)) for k, n in (("1/u2", 1), ("in", 1), ("changes", 1), ("levels", 1))]; name = {"1/u2": "changes 1, levels min(1, 1/u^2)", "in": "changes 1, levels min(1, e^2/u^2) (proved: 32)", "changes": "the changes alone (proved: 13)", "levels": "levels min(1, e^2/u^2) alone (proved: 19)"}
    with Pool(12) as P: out = P.map(climb, [(*r, s, sec) for r in rows for s in range(2)], chunksize=1)
    for i, r in enumerate(rows): print("E %3g T %3d  %-48s largest found: %s" % (r[0], r[1], name[r[2]], "  ".join("%.1f" % v for v in out[2 * i:2 * i + 2])))
if __name__ == "__main__":
    t0 = time.time(); a = sys.argv[1:]; {"store": store, "size": lambda: size(*[(float(e),) for e in a[1:]]), "sigma": sigma, "system": system, "crowding": lambda: crowding(float(a[1]))}[a[0]](); print("%.0f s" % (time.time() - t0))
