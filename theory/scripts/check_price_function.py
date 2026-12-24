"""The dispatch without mixing (theory/29): a price function from the volumetric centre, and independent draws from centres with random weights.
  small                              one interval, simplices, random polytopes in 2 to 4 dimensions, law of the random centres; 1 to 2 minutes
  network M T E K ROUNDS A SEED [cold=Q] [fac=F | opt=F]     toy grid of check_capacity_network.py at fixed capacities (fac: random factors on them; opt: F times the cost optimum): prices of the capacities, means and spreads of the dispatch against long runs of rounds; random centres, then 1, 3, 10 rounds; 1 to 5 minutes; [weights=lev | shape | exp]: gamma with shape min(1, 2 sigma) and mean sigma, the shape only, exponential
  steps   M T E K 1 A SEED [cold=Q]  solver steps per random centre, primal-dual
  python -I theory/scripts/check_price_function.py WAY ...
"""
import sys, os, time
import numpy as np
way_ = sys.argv[1]
if way_ == "small":
    from scipy.optimize import minimize_scalar, brentq
    # interval [0, W], cost e^{-x}: derivative of log Z in W, volumetric, analytic-centre saddle point (BH), plain barrier
    def V(W): r = minimize_scalar(lambda t: W/(1+np.exp(-t)) + .5*np.log(1/(W/(1+np.exp(-t)))**2 + 1/(W-W/(1+np.exp(-t)))**2), bounds=(-40, 10), method="bounded", options=dict(xatol=1e-12)); return r.fun
    def an(W): return brentq(lambda u: 1 - 1/u + 1/(W-u), 1e-14*W, W*(1-1e-14)) if W>0 else 0
    def BH(W): u = an(W); return u + .5*np.log(1/u**2+1/(W-u)**2)
    def PL(W): u = an(W); return u - np.log(u) - np.log(W-u)
    ex = lambda W: -np.log(-np.expm1(-W))
    print("   W   V+logZ   BH+logZ   price exact, V, BH, plain")
    for W in (.01,.1,.5,1,2,3,4,5,6,8,10,15,30):
        h=1e-4*W; D=lambda f: -(f(W+h)-f(W-h))/(2*h); print(f"{W:6.2f} {V(W)-ex(W):8.4f} {BH(W)-ex(W):8.4f}   {1/np.expm1(W):9.5f} {D(V):9.5f} {D(BH):9.5f} {D(PL):9.5f}")
    # simplex without cost: defect V + log Z - n
    from math import lgamma, log
    for n in (1,2,5,20,100,1000): print(n, n*log(n+1)+.5*log(n+1)-lgamma(n+1)-n)
    print('mean of the random centre on an interval: draws, their error, formula')
    rng = np.random.default_rng(3); X = (np.arange(200000) + .5) / 200000
    for W in (.5, 2., 5.):
        m = []
        for i in range(20): g = rng.exponential(size=(2, 1000000)); s = g.sum(0) + W; m.append((2 * g[0] * W / (s + np.sqrt(s * s - 4 * W * g[0]))).mean())
        x = X * W; w = np.exp(-x) * (1 + W - x); print(W, np.mean(m), np.std(m) / 20**.5, (x * w).sum() / w.sum())
    # log Z + V - n for random polytopes: between 0 (conjecture) and half the sum of sigma log 1/sigma (Brascamp-Lieb)
    from scipy.spatial import HalfspaceIntersection, ConvexHull, Delaunay
    from scipy.optimize import minimize
    rng = np.random.default_rng(1)
    def vmin(A, b, c, x):
        n = A.shape[1]
        def lev(x): u = A @ x + b; Q = A / u[:, None]; Mi = np.linalg.inv(Q.T @ Q); P = Q @ Mi @ Q.T; return u, Q, P, .5 * np.linalg.slogdet(Q.T @ Q)[1]
        f = lambda x: np.inf if (A @ x + b).min() <= 0 else c @ x + lev(x)[3]
        for it in range(500):
            u, Q, P, v = lev(x); s = np.diag(P); g = c - Q.T @ s; H = Q.T @ ((3 * np.diag(s) - 2 * P**2) @ Q); dx = -np.linalg.solve(H, g); dec = -g @ dx; h = 1.
            while f(x + h * dx) > f(x) - .1 * h * dec and h > 1e-12: h /= 2
            x = x + h * dx
            if dec < 1e-12: break
        return f(x), x, np.diag(lev(x)[2])
    def Zof(A, b, c, x0, order=14):
        V = HalfspaceIntersection(np.c_[-A, -b], x0).intersections; n = A.shape[1]; V = np.unique(np.round(V, 9), axis=0)
        if np.ptp(V @ c) > 20 or np.abs(V).max() > 1e3: return None
        D = Delaunay(V); t, w = np.polynomial.legendre.leggauss(order); t, w = (t + 1) / 2, w / 2; tot = 0
        G = np.stack(np.meshgrid(*[t] * n, indexing="ij"), -1).reshape(-1, n); Wt = np.prod(np.stack(np.meshgrid(*[w] * n, indexing="ij"), -1).reshape(-1, n), 1)
        L = np.zeros_like(G); rem = np.ones(len(G)); jac = np.ones(len(G))                          # Duffy coordinates of a simplex
        for i in range(n): L[:, i] = rem * G[:, i]; jac = jac * rem; rem = rem * (1 - G[:, i])
        for s in D.simplices: E = V[s[1:]] - V[s[0]]; tot += abs(np.linalg.det(E)) * (Wt * jac * np.exp(-(V[s[0]] + L @ E) @ c)).sum()
        return tot
    res = []
    for n in (2, 3, 4):
        for m in (n + 1, n + 2, 2 * n, 3 * n, 8 * n):
            d = []
            for rep in range(40):
                while True:
                    A = rng.normal(size=(m, n)); A /= np.linalg.norm(A, axis=1)[:, None]; b = rng.uniform(.2, 2, m)
                    if np.linalg.norm(np.linalg.svd(A.T, full_matrices=True)[2][n:] @ np.ones(m)) > 0:
                        from scipy.optimize import linprog
                        if linprog(np.zeros(m), A_eq=A.T, b_eq=np.zeros(n), bounds=[(1, None)] * m).status == 0: break
                c = rng.normal(size=n) * rng.choice([0, 1, 4]); v, x, s = vmin(A, b, c, np.zeros(n)); Z = Zof(A, b, c, np.zeros(n))
                if Z is None: continue
                d.append((np.log(Z) + v - n, .5 * (s * np.log(1 / s)).sum()))
            d = np.array(d); print(f"dimension {n}, {m:3d} limits, {len(d)} cases: log Z + V - n between {d[:, 0].min():.4f} and {d[:, 0].max():.4f}; largest part of the upper bound {np.max(d[:, 0] / d[:, 1]):.3f}, spread {d[:, 0].std():.3f}")
    sys.exit()

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_capacity_network.py")).read(); sys.argv = [sys.argv[0], "prices", "1", "1"] + sys.argv[2:]
exec(src[src.index("import sys"):src.index("kap = np.r_[")])                         # the network: A, a0, c, Hk (how the capacities enter the limits), names, bounds
kap = np.r_[1.2 * load0, 1.5 * load0, .25 * load0[st], np.full(l, .5 * np.median(load0))] * (dict(high=1.6, low=.5).get(far, 1.)); kap = np.clip(kap, 1.5 * lo, .95 * hi)

fac = float(([w[4:] for w in sys.argv if w.startswith("fac=")] + ["1"])[0]); kap = np.clip(kap * np.exp(np.log(fac) * rng.normal(size=d)), 1.5 * lo, .95 * hi) if fac != 1 else kap
fo_ = float(([w[4:] for w in sys.argv if w.startswith('opt=')] + ['0'])[0]); kap = np.clip(fo_ * opt.x[n:], 1.01 * lo, .99 * hi) if fo_ else kap                # near the cost optimum of the linear programme
x = np.concatenate([np.r_[np.zeros(N - 1), kap[:N] / 2, np.maximum(cf[s] * kap[N:2 * N] + kap[:N] / 2 - load[s], 0) + 20] for s in range(T)] + [np.tile(Eh * kap[2 * N:2 * N + S] / 2, T)])
b0 = a0 + Hk @ kap; Hd = Hk.T.tocsr()
def wcentre(w, x):                                                                 # minimum of c.x - sum w log u
    f = lambda x: c @ x - w @ np.log(A @ x + b0)
    for it in range(300):
        u = A @ x + b0; g = c - A.T @ (w / u); dx = -factor(A, w / u**2).solve(g); dec = -g @ dx; h = min(1, .95 / max(1e-9, (-(A @ dx) / u).max()))
        while h > 1e-9 and not f(x + h * dx) <= f(x) - .1 * h * dec: h /= 2
        x = x + h * dx
        if dec < 1e-5: break
    return x
PE = float(([v[2:] for v in sys.argv if v.startswith("e=")] + ["0"])[0])              # exponent of the weights in the metric (29 par. 29.8): 0 leverages, 1 weights of the largest inscribed ellipsoid
def lever(u, w=1.): q_ = w**PE / u**2; lu = factor(A, q_); Y = lu.solve(A.T.toarray()); return np.einsum("ij,ji->i", A.toarray(), Y) * q_
if way_ == "steps":
    def pdsolve(w, y, s, lam, tol, hot=10.):                                              # primal-dual steps to the centre with weights w; stops when the products differ from w by less than tol max(w, .1)
        for it in range(1, 200):
            rp = A @ y + b0 - s; rd = c - A.T @ lam; W = lam / s; lu = factor(A, W); rel = np.abs(rp / s).max(); mu = min(hot, max(1., rel)); tc = mu * w - s * lam
            def direc(tc): dx = lu.solve(A.T @ (tc / s - W * rp) - rd); ds = A @ dx + rp; return dx, ds, (tc - lam * ds) / s
            lng = lambda v, dv: min(1., .95 / max(1e-9, (-dv / v).max())); m1 = mu * np.maximum(w, .1)
            dx, ds, dl = direc(tc); ap, ad = lng(s, ds), lng(lam, dl); q1 = direc(tc - np.clip((s + ds) * (lam + dl) - mu * w, -.9 * m1, 3 * m1)); bp, bd_ = lng(s, q1[1]), lng(lam, q1[2])
            if bp + bd_ > ap + ad: (dx, ds, dl), ap, ad = q1, bp, bd_
            y = y + ap * dx; s = s + ap * ds; lam = lam + ad * dl; v = A @ y + b0
            if v.min() > 0 and np.abs(v / s - 1).max() < .01 and (np.abs(s * lam - w) / np.maximum(w, .1)).max() < tol: return y, v, lam, it
        return y, v, lam, 999
    t0 = time.time(); xc = wcentre(np.ones(len(b0)), x); uc = A @ xc + b0; print(f"{N} nodes, T {T}, {n} variables, {len(b0)} limits; plain centre in {time.time() - t0:.0f} s")
    for tol in (.3, .1):
        r1 = [pdsolve(rng.exponential(size=len(b0)), xc.copy(), uc.copy(), 1 / uc, tol)[3] for i in range(10)]; print(f"   exponential weights, tolerance {tol}: steps from the plain centre mean {np.mean(r1):.1f}, most {max(r1)}", flush=True)
    def probes(u, m_): lu = factor(A, 1 / u**2); return np.mean([(A @ lu.solve(A.T @ (rng.normal(size=len(u)) / u)) / u)**2 for _ in range(m_)], 0)
    w = np.ones(len(b0)); y, s, lam = xc.copy(), uc.copy(), 1 / uc; tot = 0; tr = []
    for it in range(8):                                                                    # volumetric centre: leverages from 8 random probes per pass, averaged over the passes
        new = np.maximum(probes(s, 8), 1e-3); w = new if it == 0 else w + (new - w) / (it - 2) if it > 2 else (w * new)**.5; y, s, lam, k_ = pdsolve(w, y, s, lam, .3); tot += k_; tr.append(k_)
    print(f"   volumetric centre: {len(tr)} passes, steps {tr}, sum of the weights {w.sum():.0f} of {n}; {time.time() - t0:.0f} s", flush=True)
    sh = np.minimum(1, 2 * w)
    for tol in (.3, .1):
        r1, r2, off = [], [], []; last = None
        for i in range(10):
            g = np.maximum(rng.gamma(sh) * w / sh, 1e-6); q1 = pdsolve(g, y.copy(), s.copy(), lam.copy(), tol); r1.append(q1[3])
            if last: r2.append(pdsolve(g, *last, tol)[3])
            last = [v.copy() for v in q1[:3]]
        print(f"   random weights, tolerance {tol}: steps from the volumetric centre mean {np.mean(r1):.1f}, most {max(r1)}; from the last draw {np.mean(r2):.1f}, most {max(r2)}; {time.time() - t0:.0f} s", flush=True)
    sys.exit()
xc = wcentre(np.ones(len(b0)), x); uc = A @ xc + b0; plain = Hd @ (1 / uc)
w = lever(uc); xv = xc
for it in range(60):
    xv = wcentre(w, xv); uv = A @ xv + b0; wn = lever(uv, w); e_ = np.abs(wn - w).max(); w = (w * wn)**.5
    if e_ < 1e-3: break
vol = Hd @ (wn / uv); print(f"weights: sum {wn.sum():.1f} of {n} variables, {len(wn)} limits, {it + 1} iterations, last change {e_:.1e}; largest {wn.max():.3f}, median {np.median(wn):.3f}")
x = xc; u = uc; tt = draw(rng.normal(size=len(u))); LM, acc = [], []; XS = []; q = (1 - a * a)**.5; big = 20 * 160 * bd; CL = []; OPm = []
for it in range(R):
    tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); dx = lu.solve(A.T @ (k * rho * (1 - rho * u)) - c); lam = k * rho * (1 - rho * (u + A @ dx)); y = x + (1 + a) * dx + q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u)))); v = A @ y + b0; ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); acc.append(ok)
    LM.append(Hd @ lam); CL.append(Hd @ np.clip(lam, -big, 3000 * bd + big)); OPm.append(c @ x); XS.append(x.copy())
    if ok: x, u = y, v
    tt = np.maximum(rho * u, 1e-9); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = A @ x + b0
h = R // 5; LM, CL = np.array(LM[h:]), np.array(CL[h:]); B = 20; bm = lambda X: X[:len(X) // B * B].reshape(B, -1, X.shape[1]).mean(1); mu_, er_ = bm(LM).mean(0), bm(LM).std(0, ddof=1) / B**.5; mc, ec = bm(CL).mean(0), bm(CL).std(0, ddof=1) / B**.5
print(f"{N} nodes, T {T}: accepted {np.mean(acc):.2f}; prices summed over the year, relative to the capital cost: flat law, centre with weight 1, centre with the leverages as weights")
rel = bd * capital
for nm in ("gas", "wind", "store", "line"):
    z = name == nm; o = lambda X: X[z] / rel[z]
    print(f"   {nm:6s} flat mean {o(mu_).mean():6.2f} (clipped {o(mc).mean():6.2f}); error of the mean {(er_[z]**2).sum()**.5 / z.sum() / rel[z][0]:.2f};  plain - flat {o(plain - mu_).mean():6.2f}, rms {(o(plain - mu_)**2).mean()**.5:5.2f};  leverage - flat {o(vol - mu_).mean():6.2f}, rms {(o(vol - mu_)**2).mean()**.5:5.2f}; clipped: leverage - flat {o(vol - mc).mean():6.2f}, rms {(o(vol - mc)**2).mean()**.5:5.2f} (noise {(o(ec)**2).mean()**.5:.2f})")
print(f"   operating cost: flat {np.mean(OPm[h:]):.1f}, plain centre {c @ xc:.1f}, leverage centre {c @ xv:.1f} (units of 1/beta, {n} variables)")

XS = np.array(XS[h:]); Bx = XS[:len(XS) // 20 * 20].reshape(20, -1, n); mx, sx = XS.mean(0), XS.std(0); ex = Bx.mean(1).std(0, ddof=1) / 20**.5
AD = A.toarray(); Q = AD / uv[:, None]; Mi = np.linalg.inv(Q.T @ Q); Pr = Q @ Mi @ Q.T; HV = Q.T @ ((3 * np.diag(np.diag(Pr)) - 2 * Pr**2) @ Q); Cv = np.linalg.inv(HV); sv = np.diag(Cv)**.5
Qc = AD / uc[:, None]; Cp = np.linalg.inv(Qc.T @ Qc); sc_ = np.diag(Cp)**.5
kind = np.r_[np.tile(np.r_[["angle"] * (N - 1), ["gas"] * N, ["spill/shed"] * N], T), ["level"] * (T * S)]; lev = np.arange(n - T * S, n).reshape(T, S); base = kap[2 * N:2 * N + S] * Eh
print("   means and spreads of the dispatch: volumetric centre and its curvature against the rounds (rms over the coordinates, in spreads; noise of the rounds in brackets); in the last columns the plain centre")
def show(lab, m1, e1, s1, mV, sV, mP, sP): print(f"   {lab:28s} mean {((mV - m1)**2 / s1**2).mean()**.5:5.2f} ({(e1**2 / s1**2).mean()**.5:4.2f})  spread over the true one, median {np.median(sV / s1):4.2f}, 10-90 % {np.quantile(sV / s1, .1):4.2f} {np.quantile(sV / s1, .9):4.2f} | plain: mean {((mP - m1)**2 / s1**2).mean()**.5:5.2f}, spread {np.median(sP / s1):4.2f}")
for kd in ("angle", "gas", "spill/shed", "level"): z = kind == kd; show(kd, mx[z], ex[z], sx[z], xv[z], sv[z], xc[z], sc_[z])
def lin(lab, L): Y = XS @ L.T; e1 = Y[:len(Y) // 20 * 20].reshape(20, -1, L.shape[0]).mean(1).std(0, ddof=1) / 20**.5; show(lab, Y.mean(0), e1, Y.std(0), L @ xv, np.einsum("ij,jk,ik->i", L, Cv, L)**.5, L @ xc, np.einsum("ij,jk,ik->i", L, Cp, L)**.5)
L1 = np.zeros((S, n)); L2 = np.zeros((S, n))
for j in range(S): L1[j, lev[:, j]] = 1 / T; L2[j, lev[:, j]] = np.cos(2 * np.pi * np.arange(T) / T) / T
lin("mean level per store", L1); lin("contrast over the period", L2); L3 = np.zeros((3, n)); L3[0] = c; L3[1, kind == "gas"] = 1; L3[2, kind == "spill/shed"] = 1; lin("cost, all gas, all spill", L3)
rg = np.random.default_rng(9); L4 = rg.normal(size=(100, n)) / sx; lin("random directions", L4)

t0 = time.time(); ND = 240; WG = ([w[8:] for w in sys.argv if w.startswith('weights=')] + ['lev'])[0]; shp = np.minimum(1., 2 * wn); Xr, Xr5 = [], {j: [] for j in (1, 3, 10)}; its = 0
_fac = factor; cnt = [0]
def factor(A, w): cnt[0] += 1; return _fac(A, w)
def gdraw():                                                                          # random weights: exponential, or gamma with a shape (and mean) from the leverages
    g = rng.exponential(size=len(b0)) if WG == "exp" else rng.gamma(shp) * (wn / shp if WG == "lev" else 1.)
    return np.maximum(g, 1e-6)
def rounds(x, nr, rec):
    u = A @ x + b0; tt = draw(rng.normal(size=len(u)))
    for it in range(nr):
        tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); dx = lu.solve(A.T @ (k * rho * (1 - rho * u)) - c); y = x + (1 + a) * dx + q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u)))); v = A @ y + b0; ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum()
        if ok: x, u = y, v
        tt = np.maximum(rho * u, 1e-9); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = A @ x + b0
        if it + 1 in rec: rec[it + 1].append(x.copy())
for i in range(ND): z = wcentre(gdraw(), xv); Xr.append(z); its = cnt[0] if i == ND - 1 else its; rounds(z.copy(), 10, Xr5) if i < 200 else None
print(f"random weights: {ND} draws, {time.time() - t0:.0f} s")
def cmp(lab, L, Xq):
    Y, Z = XS @ L.T, np.array(Xq) @ L.T; e1 = Y[:len(Y) // 20 * 20].reshape(20, -1, L.shape[0]).mean(1).std(0, ddof=1) / 20**.5; sd = Y.std(0); print(f"      {lab:26s} mean off, rms {(((Z.mean(0) - Y.mean(0)) / sd)**2).mean()**.5:5.2f} (noise {(e1**2 / sd**2 + Z.var(0) / sd**2 / len(Z)).mean()**.5:4.2f}), average {((Z.mean(0) - Y.mean(0)) / sd).mean():5.2f}; spread over the true one {np.median(Z.std(0) / sd):4.2f} ({np.quantile(Z.std(0) / sd, .1):4.2f} {np.quantile(Z.std(0) / sd, .9):4.2f})")
E = np.eye(n)
for nm_, Xq in (("random weights", Xr), ("then 1 round", Xr5[1]), ("then 3 rounds", Xr5[3]), ("then 10 rounds", Xr5[10])):
    print("   " + nm_ + (" (" + WG + ")" if nm_ == "random weights" else ""))
    for kd in ("angle", "gas", "spill/shed", "level"): cmp(kd, E[kind == kd], Xq)
    cmp("mean level per store", L1, Xq); cmp("contrast over the period", L2, Xq); cmp("cost, all gas, all spill", L3, Xq); cmp("random directions", L4, Xq)
