"""Weights on the toy grids (theory/29 par. 29.8, 29.9), exponent e, against exact rounds of tl seconds. Grid of check_capacity_network.py at fixed capacities.
  sums   M T E K 1 A SEED e=E tl=SECONDS [cold=Q] [fac=F | opt=F]     200 independent draws: means and spreads of contrasts over half the period, total cost, all gas, waves
  walls  M T E K 1 A SEED e=E tl=SECONDS [...]                        exact weights (mean price times mean distance) of every limit against the model's, by kind and size of the limit; centres with both
  python -I theory/scripts/check_weights_network.py WAY ...           TL seconds and a little more; up to 10 750 variables tried
"""
import sys, os, time
import numpy as np
way_ = sys.argv[1]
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

PE = float([v[2:] for v in sys.argv if v.startswith("e=")][0]); ND = 200; TL = float([v[3:] for v in sys.argv if v.startswith("tl=")][0]); t0 = time.time()
xc = wcentre(np.ones(len(b0)), x); uc = A @ xc + b0; w = np.ones(len(b0)); y, s, lam = xc.copy(), uc.copy(), 1 / uc
def probes(u, w, m_): q_ = np.maximum(w, 1e-9)**PE / u**2; lu = factor(A, q_); return np.mean([(A @ lu.solve(A.T @ (rng.normal(size=len(u)) * q_**.5)))**2 * q_ for _ in range(m_)], 0)
for it in range(10): new = np.maximum(probes(s, w, 12), 1e-4); w = new if it == 0 else w + (new - w) / (it - 2) if it > 2 else (w * new)**.5; y, s, lam, k_ = pdsolve(w, y, s, lam, .1)
shp = np.minimum(1, 2 * w); lev = np.arange(n - T * S, n).reshape(T, S); kind = np.r_[np.tile(np.r_[["angle"] * (N - 1), ["gas"] * N, ["spill/shed"] * N], T), ["level"] * (T * S)]; step = np.r_[np.repeat(np.arange(T), (n - T * S) // T), np.repeat(np.arange(T), S)]; half = np.where(step < T // 2, 1., -1.)
base = kap[2 * N:2 * N + S] * Eh; C1 = np.zeros((S, n)); L = {}
for i in range(S): C1[i, lev[:, i]] = half[lev[:, i]] / T
L["contrast, one store"] = C1; L["contrast, all stores"] = C1.sum(0)[None]; M1 = np.abs(C1); L["mean level, one store"] = M1; L["mean level, all"] = M1.sum(0)[None]; L["total cost"] = c[None]; L["all gas"] = 1. * (kind == "gas")[None]; L["all spill"] = 1. * (kind == "spill/shed")[None]; L["gas, half years"] = ((kind == "gas") * half)[None]; L["spill, half years"] = ((kind == "spill/shed") * half)[None]; q4 = np.cos(2 * np.pi * 4 * step / T); L["gas, 4 waves"] = ((kind == "gas") * q4)[None]; L["levels, 4 waves"] = ((kind == "level") * q4)[None]
if way_ == "sums":
    LL = np.concatenate(list(L.values())); lab = sum(([k_] * len(v) for k_, v in L.items()), [])
    print(f"{N} nodes, T {T}, {n} variables, hours {Eh}: centre {time.time() - t0:.0f} s, weights sum {w.sum():.0f}", flush=True); st_ = []; D = []
    for i in range(ND): g = np.maximum(rng.gamma(shp) * w / shp, 1e-6); z = pdsolve(g, y.copy(), s.copy(), lam.copy(), .1); D.append(LL @ z[0]); st_.append(z[3])
    D = np.array(D); print(f"draws {time.time() - t0:.0f} s, steps {np.mean(st_):.1f}", flush=True)
    x = y.copy(); u = A @ x + b0; tt = draw(rng.normal(size=len(u))); q = (1 - a * a)**.5; X = []; ac = []
    while time.time() - t0 < TL:
        tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); dx = lu.solve(A.T @ (k * rho * (1 - rho * u)) - c); yy = x + (1 + a) * dx + q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u)))); v = A @ yy + b0; ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); ac.append(ok)
        if ok: x, u = yy, v
        tt = np.maximum(rho * u, 1e-9); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = A @ x + b0; X.append(LL @ x)
    X = np.array(X[len(X) // 20:]); B = 16; bl = X[:len(X) // B * B].reshape(B, -1, X.shape[1]); ta = bl.shape[1] * bl.mean(1).var(0, ddof=1) / X.var(0); ne = len(X) / np.maximum(ta, 1)
    print(f"{len(X)} rounds, accepted {np.mean(ac):.2f}, {time.time() - t0:.0f} s; off in spreads (error), spread of the draws over the rounds' (error), tau"); lab = np.array(lab)
    for k_ in L: zz = lab == k_; o = (D.mean(0) - X.mean(0)) / X.std(0); sr_ = D.std(0) / X.std(0); print(f"   {k_:22s} {(o[zz]**2).mean()**.5:5.2f} mean {o[zz].mean():+.2f} ({(1 / ND + 1 / ne[zz]).mean()**.5:.2f})   centre {((((LL @ y) - X.mean(0)) / X.std(0))[zz]**2).mean()**.5:5.2f}   {np.exp(np.log(sr_[zz]).mean()):5.2f} ({((1 / ND + 1 / ne[zz]) / 2).mean()**.5 / zz.sum()**.5:.2f})   {np.median(ta[zz]):4.0f}")
if way_ == "walls":
    LL = np.concatenate(list(L.values())); lab = np.array(sum(([k_] * len(v) for k_, v in L.items()), []))
    wk = np.r_[np.tile(np.r_[["line"] * (2 * l), ["gas0"] * N, ["gas1"] * N, ["spill0"] * N, ["shed0"] * N], T), ["lev0"] * (T * S), ["lev1"] * (T * S), ["rate"] * (2 * T * S)]; KD = ["line", "gas0", "gas1", "spill0", "shed0", "lev0", "lev1", "rate"]; ed = np.r_[0, 10**np.linspace(-3, -.5, 6), .5, .7, .85, .95, 1.1]
    print(f"{N} nodes, T {T}, {n} variables, hours {Eh}, exponent {PE}", flush=True)
    x = y.copy(); u = A @ x + b0; tt = draw(rng.normal(size=len(u))); q = (1 - a * a)**.5; X = []; ac = []; pm = np.zeros(len(u)); xm = np.zeros(n); cnt = 0; nr = 0
    while time.time() - t0 < TL:
        tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); dx = lu.solve(A.T @ (k * rho * (1 - rho * u)) - c); la = k * rho * (1 - rho * (u + A @ dx)); yy = x + (1 + a) * dx + q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u)))); v = A @ yy + b0; ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); ac.append(ok); nr += 1
        if ok: x, u = yy, v
        tt = np.maximum(rho * u, 1e-9); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = A @ x + b0; X.append(LL @ x)
        if nr > 100: pm += la; xm += x; cnt += 1
    pm /= cnt; xm /= cnt; ub = A @ xm + b0; ws = pm * ub; X = np.array(X[100:]); sd = X.std(0); mu = X.mean(0); B = 16; bl = X[:len(X) // B * B].reshape(B, -1, X.shape[1]).mean(1); se = bl.std(0, ddof=1) / 4
    def leverages(u, w, reps=10, pr=24):                                              # self-consistent weights at given distances
        for it in range(reps): new = np.maximum(probes(u, w, pr), 1e-5); w = (w * new)**.5 if it < 3 else w + (new - w) / (it - 1)
        return w
    wm = leverages(ub, w); b_ = np.clip(np.digitize(wm, ed) - 1, 0, len(ed) - 2); kk = np.searchsorted(np.array(sorted(KD)), wk); 
    TA = np.zeros((2, len(KD), len(ed) - 1)); np.add.at(TA[0], (kk, b_), ws); np.add.at(TA[1], (kk, b_), wm);
    print(f"{cnt} rounds, accepted {np.mean(ac):.2f}; A'p - c, relative {np.linalg.norm(A.T @ pm - c) / np.linalg.norm(c):.1e}; sum of the exact weights {ws.sum():.1f} of {n}, of the model's {wm.sum():.1f}")
    print("   exact over model by kind (columns: model weight from " + " ".join(f"{v:.3f}" for v in ed[:-1]) + ")")
    for i, nm in enumerate(sorted(KD)): print(f"   {nm:7s} all {TA[0, i].sum() / TA[1, i].sum():.2f} (share {TA[1, i].sum() / n:.2f}) | " + " ".join(f"{TA[0, i, j] / TA[1, i, j]:5.2f}" if TA[1, i, j] > 3 else "  .  " for j in range(len(ed) - 1)))
    print("   all         " + " ".join(f"{TA[0, :, j].sum() / TA[1, :, j].sum():5.2f}" if TA[1, :, j].sum() > 3 else "  .  " for j in range(len(ed) - 1)))
    def report(lb, z):
        o = (LL @ z - mu) / sd; print(f"   {lb:34s}" + " ".join(f"{(o[lab == v]**2).mean()**.5 if (lab == v).sum() > 1 else o[lab == v][0]:+7.2f}" for v in L) + f"   coordinates {(((z - xm) / sx_)**2).mean()**.5:.3f}")
    sx_ = 1 / np.ones(n); print("   errors of the long run              " + " ".join(f"{(se / sd)[lab == v].mean():7.2f}" for v in L)); print("   " + " " * 34 + " ".join(f"{v[:7]:>7s}" for v in L))
    sx_ = np.maximum(np.abs(xm), 1)
    report("centre, model", y)
    y2, s2, lam2, _ = pdsolve(np.maximum(ws, 1e-5), y.copy(), s.copy(), lam.copy(), .02); report("exact weights of this run", y2)
    def calibrated(R):                                                                 # w = ratio(kind, size) times the model's weight, solved together with the centre
        ym, sm, lm = y.copy(), s.copy(), lam.copy(); wl = w.copy()
        for it in range(12):
            new = np.maximum(probes(sm, wl, 12), 1e-5); wl = (wl * new)**.5 if it < 3 else wl + (new - wl) / (it - 1); jb = np.clip(np.digitize(wl, ed) - 1, 0, len(ed) - 2); wc = np.maximum(wl * R[kk, jb], 1e-5); ym, sm, lm, _ = pdsolve(wc, ym, sm, lm, .05)
        return ym, wc.sum()
    al = (TA[0].sum(0) + 1) / (TA[1].sum(0) + 1); z, sw = calibrated(np.clip((TA[0] + 5 * al) / (TA[1] + 5), 0, 3)); report("model times ratio by kind and size", z)
