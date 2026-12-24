"""Which weights (theory/29 par. 29.8, Prop. 28): the centre whose weights are the leverages in the metric w^e / u^2. e = 0: volumetric centre, e = 1: largest inscribed ellipsoid; the exponent of the Lewis weights is p = 2 / (1 - e).
  exact                        gradient and curvature by finite differences; response to a small cost on balls, cubes, simplices; 10 s
  polytopes N M [SEED]         random polytopes with M limits in N dimensions: error of the mean cost and of the coordinates against long Gibbs runs, for several exponents; up to 5 minutes at 20 80
  walls N M CASES              exact weights (wall density times mean distance, Prop. 29) on random polytopes against the model's, by size; 1 to 3 minutes at 6 40 30
  hinge                        one hot capacity with many small kinks: the centre is right, independent random weights give too little spread; 3 minutes
  hot M T E K 1 A SEED r=R [e=1] [nd=300] ref=GLOB      capacities at the temperature ratio R from random weights, against chains saved by check_capacity_network.py long R J M T E K ROUNDS A SEED pd save=FILE.npz; 1 to 3 minutes
  python -I theory/scripts/check_weight_exponent.py WAY ...
"""
import sys, os, time, glob
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from scipy.optimize import linprog
here = os.path.dirname(os.path.abspath(__file__)); way_ = sys.argv[1]
if way_ == "exact":
    rng = np.random.default_rng(2)
    def wts(A, u, e):
        m, n = A.shape; w = np.full(m, n / m)
        for it in range(3000):
            q = w**e / u**2; M = A.T @ (q[:, None] * A); s = np.einsum("ij,jk,ik->i", A, np.linalg.inv(M), A) * q; ch = abs(s - w).max(); w = (w * s)**.5
            if ch < 1e-13: break
        return w, M
    def Phi(A, u, e): w, M = wts(A, u, e); return .5 * np.linalg.slogdet(M)[1]
    # gradient -A'(w/u), curvature A'U^-1 W (1 + 2 [(1-e) + e R]^-1 (1-R)) U^-1 A with R = W^-1 (P o P)
    for e in (0, .35, .8):
        A = rng.normal(size=(14, 4)); x = rng.normal(size=4) * .1; b = rng.uniform(.5, 2, 14); F = lambda x: Phi(A, A @ x + b, e); u = A @ x + b; w, M = wts(A, u, e); q = w**e / u**2
        P = (q**.5)[:, None] * A @ np.linalg.inv(M) @ (A.T * q**.5); R = P**2 / w[:, None]; I = np.eye(14); H = (A / u[:, None]).T @ (w[:, None] * (I + 2 * np.linalg.solve((1 - e) * I + e * R, I - R))) @ (A / u[:, None]); h = 1e-4; E = np.eye(4) * h
        g = np.array([(F(x + d) - F(x - d)) / 2 / h for d in E]); Hn = np.array([[(F(x + a + b_) - F(x + a - b_) - F(x - a + b_) + F(x - a - b_)) / 4 / h**2 for a in E] for b_ in E])
        print(f"e {e}: gradient off {abs(g + A.T @ (w / u)).max():.1e}, curvature off, relative {abs(H - Hn).max() / abs(H).max():.1e}, smallest eigenvalue of R {np.linalg.eigvals(R).real.min():.3f}, sum of the weights {w.sum():.6f}")
    # small-cost response: ball, cube, simplex
    def resp(A, e): u = np.ones(len(A)); w, M = wts(A, u, e); q = w**e; P = (q**.5)[:, None] * A @ np.linalg.inv(M) @ (A.T * q**.5); R = P**2 / w[:, None]; I = np.eye(len(A)); return np.linalg.inv(A.T @ (w[:, None] * (I + 2 * np.linalg.solve((1 - e) * I + e * R, I - R))) @ A)
    for n in (2, 3, 5):
        t = np.arange(4000) * 2 * np.pi / 4000; B = np.c_[np.cos(t), np.sin(t)] if n == 2 else rng.normal(size=(6000 if n == 3 else 4000, n)); B /= np.linalg.norm(B, axis=1)[:, None]
        es = (0, 1 / 3, (n - 1) / (n + 1), .5); print(f"ball n {n}: variance of the centre's curvature times n+2:", " ".join(f"e {e:.2f}: {np.trace(resp(B, e)) / n * (n + 2):.3f} (formula {(1 - e) / (3 - e) * (n + 2):.3f})" for e in es))
        S = np.linalg.svd(np.eye(n + 1) - 1 / (n + 1))[0][:, :n]; C = np.r_[np.eye(n), -np.eye(n)]; print("   simplex, over the true variance:", " ".join(f"e {e:.2f}: {np.trace(resp(S, e)) / n * (n + 2) / (n + 1):.3f}/{(n - e) / (n - e + 2) * (n + 2) / n:.3f}" for e in (0, 1 / 3, .8)), "| cube:", " ".join(f"e {e:.2f}: {np.trace(resp(C, e)) / n * 3:.3f}/{(1 - e) / (3 - e) * 3:.3f}" for e in (0, 1 / 3)))
if way_ == "polytopes":
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1); n, m = int(sys.argv[2]), int(sys.argv[3]); ES = (0, .1, .2, .35, .5, .7)
    def centre(A, b, c, w, x):
        f = lambda x: np.inf if (A @ x + b).min() <= 0 else c @ x - w @ np.log(A @ x + b)
        for it in range(200):
            u = A @ x + b; g = c - A.T @ (w / u); dx = -np.linalg.solve(A.T @ ((w / u**2)[:, None] * A) + 1e-12 * np.eye(n), g); dec = -g @ dx; h = 1.
            while f(x + h * dx) > f(x) - .1 * h * dec and h > 1e-10: h /= 2
            x = x + h * dx
            if dec < 1e-10: break
        return x
    def selfc(A, b, c, e):
        w = np.full(m, n / m); x = np.zeros(n)
        for it in range(400):
            x = centre(A, b, c, w, x); u = A @ x + b; q = w**e / u**2; wn = np.einsum("ij,ij->i", A @ np.linalg.inv(A.T @ (q[:, None] * A)), A) * q; ch = np.abs(wn - w).max(); w = np.maximum((w * wn)**.5, 1e-12)
            if ch < 1e-6: break
        return x
    def gibbs(A, b, c, K=3000, sweeps=600):
        X = np.zeros((K, n)); U = np.tile(b, (K, 1)); s = np.zeros(n); s2 = np.zeros(n); cnt = 0; cb = []; t0 = time.time()
        for sw in range(sweeps):
            for j in range(n):
                D = rng.normal(size=(K, n)) if sw % 2 else None
                if D is None: a = A[:, j][None]; cc = c[j]
                else: D /= np.linalg.norm(D, axis=1)[:, None]; a = D @ A.T; cc = D @ c
                r = -U / np.where(a == 0, 1e-300, a); lo = np.where(a > 0, r, -np.inf).max(1); hi = np.where(a < 0, r, np.inf).min(1); L = np.minimum(hi - lo, 1e6); v = rng.random(K); q = cc * L * np.ones(K); q = np.where(np.abs(q) < 1e-9, 1e-9, q)
                t = np.where(q > 0, -np.log1p(v * np.expm1(-np.abs(q))) / np.abs(q), 1 + np.log1p(v * np.expm1(-np.abs(q))) / np.abs(q)) * L + lo
                if D is None: X[:, j] += t
                else: X += t[:, None] * D
                U += t[:, None] * a; 
            U = np.maximum(X @ A.T + b, 0)
            if sw >= sweeps // 5: s += X.mean(0); s2 += (X**2).mean(0); cnt += 1; cb.append((X @ c).mean())
        cb = np.array(cb); B = cb[:len(cb) // 10 * 10].reshape(10, -1).mean(1); return s / cnt, (s2 / cnt - (s / cnt)**2)**.5, B.std(ddof=1) / 10**.5
    R = []; Rm = []
    for rep in range(40):
        if len(R) == 6: break
        A = rng.normal(size=(m, n)); A /= np.linalg.norm(A, axis=1)[:, None]; b = rng.uniform(.2, 2, m); c = rng.normal(size=n) * n**.5 * rng.choice([1, 4]); lamb = rng.exponential(size=m) * (rng.random(m) < 2 * n / m); c = A.T @ lamb * rng.choice([1, 3])
        if linprog(np.zeros(m), A_eq=A.T, b_eq=np.zeros(n), bounds=[(1, None)] * m).status: continue          # unbounded
        mu, sd, er = gibbs(A, b, c, 1000, 400); r = []
        for e in ES: x = selfc(A, b, c, e); r.append(((c @ x - c @ mu) / n, (((x - mu) / sd)**2).mean()**.5))
        R.append([a for a, _ in r] + [er / n]); Rm.append([a for _, a in r])
    R = np.array(R); print(f"n {n} m {m}: cost error per variable, mean over cases, exponents {ES}: " + " ".join(f"{v:+.4f}" for v in R[:, :-1].mean(0)) + f" (noise {(R[:, -1]**2).mean()**.5 / len(R)**.5:.4f}); rms over cases " + " ".join(f"{v:.4f}" for v in (R[:, :-1]**2).mean(0)**.5) + "; coordinates off, spreads " + " ".join(f"{v:.3f}" for v in np.array(Rm).mean(0)))
if way_ == "walls":
    rng = np.random.default_rng(4); n, m, C = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    W0, WE = [], {e: [] for e in (0, .35, .5)}
    def centre(A, b, c, w, x):
        f = lambda x: np.inf if (A @ x + b).min() <= 0 else c @ x - w @ np.log(A @ x + b)
        for it in range(200):
            u = A @ x + b; g = c - A.T @ (w / u); dx = -np.linalg.solve(A.T @ ((w / u**2)[:, None] * A) + 1e-12 * np.eye(n), g); dec = -g @ dx; h = 1.
            while f(x + h * dx) > f(x) - .1 * h * dec and h > 1e-10: h /= 2
            x = x + h * dx
            if dec < 1e-10: break
        return x
    def lev(A, u, e):
        w = np.full(m, n / m)
        for it in range(500):
            q = w**e / u**2; s = np.einsum("ij,ij->i", A @ np.linalg.inv(A.T @ (q[:, None] * A)), A) * q; ch = abs(s - w).max(); w = np.maximum((w * s)**.5, 1e-14)
            if ch < 1e-9: break
        return w
    for rep in range(C):
        while True:
            A = rng.normal(size=(m, n)); A /= np.linalg.norm(A, axis=1)[:, None]; b = rng.uniform(.2, 2, m)
            if linprog(np.zeros(m), A_eq=A.T, b_eq=np.zeros(n), bounds=[(1, None)] * m).status == 0: break
        c = A.T @ (rng.exponential(size=m) * (rng.random(m) < 2 * n / m)) * rng.choice([1, 3])
        K = 4000; X = np.zeros((K, n)); U = np.tile(b, (K, 1)); mx = np.zeros(n); fl = np.zeros(m); cnt = 0
        for sw in range(700):
            for j in range(n):
                D = rng.normal(size=(K, n)); D /= np.linalg.norm(D, axis=1)[:, None]; a = D @ A.T; cc = D @ c; r = -U / a; I = np.where(a > 0, r, -np.inf); J_ = np.where(a < 0, r, np.inf); il, ih = I.argmax(1), J_.argmin(1); k_ = np.arange(K); lo, hi = I[k_, il], J_[k_, ih]; L = hi - lo; q = cc * L; q = np.where(np.abs(q) < 1e-7, 1e-7, q)
                if sw > 60:                                             # density of the conditional law at its two ends over |a_i . d|: unbiased for the wall density after averaging over directions with weight |a.d|: E_d,x[ f_end |a.d| ] n
                    Zl = -np.expm1(-q) / (q / L); fl += np.bincount(il, np.abs(a[k_, il]) / Zl, m) + np.bincount(ih, np.abs(a[k_, ih]) * np.exp(-q) / Zl, m); cnt += K; mx += X.sum(0)
                v = rng.random(K); t = np.where(q > 0, -np.log1p(v * np.expm1(-np.abs(q))) / np.abs(q), 1 + np.log1p(v * np.expm1(-np.abs(q))) / np.abs(q)) * L + lo; X += t[:, None] * D; U += t[:, None] * a
            U = np.maximum(X @ A.T + b, 1e-300)
        p = fl / cnt * n; mu = mx / cnt                                  # wall density: E|a.d|^2 = 1/n
        ws = p * (A @ mu + b); W0.append(ws)
        for e in WE: WE[e].append(lev(A, A @ mu + b, e))
        if rep < 4: print(f"A'p - c relative {np.linalg.norm(A.T @ p - c) / np.linalg.norm(c):.3f}; sum of the exact weights {ws.sum():.3f} of {n}; centre with them off by {np.abs(centre(A, b, c, ws, mu) - mu).max():.4f}")
    W0 = np.concatenate(W0)
    for e in WE:
        we = np.concatenate(WE[e]); print(f"e {e}: exact weight over the model's by size of the model's: " + "  ".join(f"[{a}-{b_}] {W0[z].sum() / we[z].sum():.3f}" for a, b_ in ((0, .03), (.03, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .7), (.7, .85), (.85, 1.01)) if (z := (we >= a) & (we < b_)).sum() > 5) + f"; rms difference {((W0 - we)**2).mean()**.5:.3f}")
if way_ == "hinge":
    rng = np.random.default_rng(1)
    def solve(w1, w2, d, a, C, k0):                       # min C k + sum a x - w1 log x - w2 log(x + k - d) over x (closed form) and k (bisection on the slope)
        def p2(k):                                         # price of the second limit: w1/x + w2/(x+k-d) = a
            D = k - d; b_ = a * D - w1 - w2; x = (-b_ + np.sqrt(b_**2 + 4 * a * w1 * D)) / (2 * a); x2 = np.where(D >= 0, x, 0)
            # for D<0 use y = x + D: w1/(y - D) + w2/y = a
            b2 = -a * D - w1 - w2; y = (-b2 + np.sqrt(np.maximum(b2**2 - 4 * a * w2 * D, 0))) / (2 * a)
            u1 = np.where(D >= 0, x, y - D); u2 = np.where(D >= 0, x + D, y); return u1, u2
        lo, hi = -3., 4.
        for _ in range(60):
            k = (lo + hi) / 2; u1, u2 = p2(k)
            if C - (w2 / np.maximum(u2, 1e-300)).sum() < 0: lo = k
            else: hi = k
        return k, u1, u2
    for J, a in ((1, 40.), (10, 4.), (100, .4), (100, 4.), (1000, .04), (1000, .4)):          # a = r c
        d = (np.arange(J) + .5) / J; C = .5 * a * J; g = np.linspace(-6, 7, 200001); F = C * g + a * np.maximum(0, d[None, :] - g[::1, None]).sum(1) if J <= 100 else C * g + sum(a * np.maximum(0, dj - g) for dj in d)
        p = np.exp(-(F - F.min())); p /= p.sum(); m = (p * g).sum(); s = (p * (g - m)**2).sum()**.5
        for e in (0., .5, 1.):
            w1 = np.full(J, .5 / J); w2 = w1.copy()
            for it in range(3000):
                k, u1, u2 = solve(w1, w2, d, a, C, 0); q1, q2 = w1**e / u1**2, w2**e / u2**2; h = q1 * q2 / (q1 + q2); H = h.sum()
                # leverage of the capacity beyond x: rows (x:1/u1, k:0), (x:1/u2, k:1/u2); residual of the k column after x: r1 = -(q2/(q1+q2)) sqrt(q1), r2 = q1/(q1+q2) sqrt(q2)
                t1 = (q2 / (q1 + q2))**2 * q1 / H; t2 = (q1 / (q1 + q2))**2 * q2 / H; ch = max(abs(t1 - w1).max(), abs(t2 - w2).max()); w1, w2 = np.maximum((w1 * t1)**.5, 1e-12), np.maximum((w2 * t2)**.5, 1e-12)
                if ch < 1e-7: break
            k, u1, u2 = solve(w1, w2, d, a, C, 0); q1, q2 = w1 / u1**2, w2 / u2**2; Hb = (q1 * q2 / (q1 + q2)).sum(); out = []
            for rec in ("min(1,2w)", "w"):
                X = []
                for i in range(1500):
                    f = lambda w: rng.gamma(np.minimum(1, 2 * w)) * np.maximum(w, .5) if rec != "w" else rng.gamma(w)
                    X.append(solve(np.maximum(f(w1), 1e-14), np.maximum(f(w2), 1e-14), d, a, C, 0)[0])
                out.append((np.mean(X), np.std(X) / s))
            print(f"J {J:5d} slope {a:5.2f} exponent {e}: exact mean {m:.3f} spread {s:.3f}; centre {k:.3f}, 1/sqrt(curvature) over the spread {Hb**-.5 / s:.2f}; draws, spread over the exact: " + ", ".join(f"{b:.2f}" for _, b in out) + f"; passes {it + 1}, limits with weight > 0.01: {(np.r_[w1, w2] > .01).sum()}")
if way_ == "hot":
    src = open(os.path.join(here, "check_capacity_network.py")).read(); sys.argv = [sys.argv[0], "prices", "1", "1"] + sys.argv[2:]
    exec(src[src.index("import sys"):src.index("kap = np.r_[")])
    kap = np.r_[1.2 * load0, 1.5 * load0, .25 * load0[st], np.full(l, .5 * np.median(load0))]; kap = np.clip(kap, 1.5 * lo, .95 * hi)
    x = np.concatenate([np.r_[np.zeros(N - 1), kap[:N] / 2, np.maximum(cf[s] * kap[N:2 * N] + kap[:N] / 2 - load[s], 0) + 20] for s in range(T)] + [np.tile(Eh * kap[2 * N:2 * N + S] / 2, T)])
    rr = float([w[2:] for w in sys.argv if w.startswith("r=")][0]); ND = int(([w[3:] for w in sys.argv if w.startswith("nd=")] + ["300"])[0])
    AA = sp.vstack([sp.hstack([A, Hk]), sp.hstack([sp.csr_matrix((d, n)), sp.identity(d)]), sp.hstack([sp.csr_matrix((d, n)), -sp.identity(d)])]).tocsr(); aa = np.r_[a0, -lo, hi]; cc = np.r_[c, ck]; m_ = len(aa); AD = AA.toarray()
    def pdsolve(w, y, s, lam, tol, hot=10.):
        for it in range(1, 300):
            rp = AA @ y + aa - s; rd = cc - AA.T @ lam; W = lam / s; lu = factor(AA, W); rel = np.abs(rp / s).max(); mu = min(hot, max(1., rel)); tc = mu * w - s * lam
            def direc(tc): dx = lu.solve(AA.T @ (tc / s - W * rp) - rd); ds = AA @ dx + rp; return dx, ds, (tc - lam * ds) / s
            lng = lambda v, dv: min(1., .95 / max(1e-9, (-dv / v).max())); fl = .1; m1 = mu * np.maximum(w, fl)
            dx, ds, dl = direc(tc); ap, ad = lng(s, ds), lng(lam, dl); q1 = direc(tc - np.clip((s + ds) * (lam + dl) - mu * w, -.9 * m1, 3 * m1)); bp, bd_ = lng(s, q1[1]), lng(lam, q1[2])
            if bp + bd_ > ap + ad: (dx, ds, dl), ap, ad = q1, bp, bd_
            y = y + ap * dx; s = s + ap * ds; lam = lam + ad * dl; v = AA @ y + aa
            if v.min() > 0 and np.abs(v / s - 1).max() < .01 and (np.abs(s * lam - w) / np.maximum(w, fl)).max() < tol: return y, v, lam, it
        return y, v, lam, 999
    pe = float(([w[2:] for w in sys.argv if w.startswith("e=")] + ["1"])[0])
    def levs(u, w=None):                                                               # dispatch: plain leverages given the capacities; capacities: added leverage in the metric w^e / u^2
        Q = AD / u[:, None]; Mx = Q[:, :n].T @ Q[:, :n]; Lx = np.linalg.cholesky(Mx + 1e-14 * np.diag(np.diag(Mx))); sx = (sl.solve_triangular(Lx, Q[:, :n].T, lower=True)**2).sum(0)
        if w is not None: Q = Q * (w / rr)[:, None]**(pe / 2)
        Mf = Q.T @ Q; Lx = np.linalg.cholesky(Mf[:n, :n] + 1e-14 * np.diag(np.diag(Mf[:n, :n]))); Y = sl.solve_triangular(Lx, Q[:, :n].T, lower=True)
        R_ = Q[:, n:] - Y.T @ sl.solve_triangular(Lx, Mf[:n, n:], lower=True); Sc = R_.T @ R_; Lk = np.linalg.cholesky(Sc); return sx, (sl.solve_triangular(Lk, R_.T, lower=True)**2).sum(0)
    kap = np.clip(1.3 * kap, 1.5 * lo, .9 * hi); z = np.r_[x, kap]; w = np.ones(m_); s_ = np.maximum(AA @ z + aa, 1e-2); lam = 1 / s_; tr = []
    for it in range(60):
        z, s_, lam, k_ = pdsolve(w / rr if it else w, z, s_, lam, .01 if it else .3); tr.append(k_)
        if it == 0: w = np.ones(m_)
        sx, tk = levs(s_, w); wn = np.maximum(rr * sx + tk, 1e-7); e_ = np.abs(wn - w).max(); w = (w * wn)**.5 if it else wn
        if e_ < 2e-3: break
    print("steps", tr)
    print(f"r {rr:g}: centre after {it + 1} passes, change {e_:.1e}; sums of the leverages {sx.sum():.1f} of {n}, {tk.sum():.1f} of {d}; limits with capacity leverage above 0.5: {(tk > .5).sum()}, 0.1: {(tk > .1).sum()}, 0.01: {(tk > .01).sum()}")
    sx, tk = levs(s_, w); D = []; its = []; t0 = time.time()
    for i in range(ND): g = np.maximum(rr * sx + rng.gamma(np.minimum(1, 2 * tk)) * np.maximum(tk, .5), 1e-9); y, _, _, k_ = pdsolve(g / rr, z, s_, lam, .1); D.append(y[n:]); its.append(k_)
    D = np.array(D); print(f"{ND} draws of the capacities, {np.mean(its):.0f} Newton steps each, {time.time() - t0:.0f} s")
    FS = sorted(glob.glob([w[4:] for w in sys.argv if w.startswith("ref=")][0])); refs = [np.load(f_)["KP"] for f_ in FS]; X = np.concatenate(refs); bm = np.array([b_.mean(0) for q_ in refs for b_ in np.array_split(q_, 6)]); er = bm.std(0, ddof=1) / len(bm)**.5; mr, sr = X.mean(0), X.std(0)
    print(f"reference: {len(FS)} chains, {len(X)} steps")
    def show(lab, L):
        a1, a2, e1 = mr @ L.T, D @ L.T, (bm @ L.T).std(0, ddof=1) / len(bm)**.5; s1 = (X @ L.T).std(0); cen = z[n:] @ L.T
        print(f"   {lab:14s} draws minus chain, in spreads: rms {(((a2.mean(0) - a1) / s1)**2).mean()**.5:.2f} mean {((a2.mean(0) - a1) / s1).mean():.2f} (noise {((e1 / s1)**2 + (a2.std(0) / s1)**2 / ND).mean()**.5:.2f}); centre rms {(((cen - a1) / s1)**2).mean()**.5:.2f}; spread over the chain's: median {np.median(a2.std(0) / s1):.2f}, 10-90 % {np.quantile(a2.std(0) / s1, .1):.2f} {np.quantile(a2.std(0) / s1, .9):.2f}")
    I_ = np.eye(d)
    for nm in ("gas", "wind", "store", "line"): show(nm, I_[name == nm])
    for nm in ("gas", "wind", "store", "line"): show("all " + nm, I_[name == nm].sum(0)[None])
    show("capital cost", (bd * capital)[None]); show("random sums", rng.normal(size=(100, d)) / sr)
