"""Capacities of a small network sampled with the rounds of theory/22 (theory/23 par. 23.5, theory/27): grid with voltage law, cyclic time, stores at a quarter of the nodes.
Investable: gas, wind (availability per step), store power (fixed hours), lines (impedance fixed). Law of the capacities: exp(-r (beta capital cost - log Z)), dispatch at beta.
  joint      r = 1 only: the capacities are further coordinates of the Gaussian draw; exact
  long       any r (27): steps of length J (in widths, learned in the first third) with momentum; the dispatch is dragged along by damped rounds, then a few exact rounds give the prices
  momentum   any r: one small capacity step per round, the dispatch follows along the response; a first attempt, slow (23 par. 23.5)
  pd         (with long, 27 par. 27.5) primal-dual steps to the next centre instead of the drag, from the last centre; hot=10: highest temporary barrier parameter; tight=3: how far the products may stay from their target
  centreprice (with pd, 29 par. 29.5) prices of the centre alone, no random rounds; exact: accept test, possible because the price function is known; vol: volumetric centre, leverages from probes=2 random solves per step, running average gain=.2
  python -I theory/scripts/check_capacity_network.py WAY R J M T E K ROUNDS A [SEED] [cold=Q] [damped] [relax=3 calm=2 gamma=1] [newton] [pd hot=10 tight=3 [centreprice [vol] [exact]]] [save=FILE.npz] [wide=1] [fcap=0] [high | low]     wide: factor on the upper bounds; fcap=2: width at most 2 over the mean force (27 par. 27.1); newton: drag along the centre of the limits, without noise; high, low: far starts; Q: factor on beta; 1 to 10 minutes
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as sl
from scipy.special import ndtr, ndtri
from scipy.optimize import linprog

way, r, J = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); m, T, Eh, k, R, a = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9]); seed = int(sys.argv[10]) if len(sys.argv) > 10 else 1; far = sys.argv[-1] if sys.argv[-1] in ("high", "low") else ""
g0 = np.random.default_rng(5); rng = np.random.default_rng(seed); N = m * m; idx = np.arange(N).reshape(m, m)
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)
def tau(X, B=16): n = len(X) // B; X = X[:n * B]; return n * X.reshape(B, n, -1).mean(1).var(0, ddof=1) / X.var(0)

Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(2.5, 3.5, l); st = np.sort(g0.permutation(N)[:max(2, N // 4)]); S = len(st)
load0 = 10**g0.uniform(2, 3.3, N); t = np.arange(T); load = load0[None] * (1 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .1 * g0.normal(size=(T, N)))
cf = np.clip(.4 + .1 * np.cos(2 * np.pi * t / T)[:, None] + .25 * np.repeat(g0.normal(size=(T, 1)), N, 1) + .1 * g0.normal(size=(T, N)) + g0.uniform(-.1, .1, N), .01, 1); bd = 24 * 4e-5 * ([float(v[5:]) for v in sys.argv if v.startswith("cold=")] + [1.])[0]
Bi = sp.csr_matrix((np.r_[np.ones(l), -np.ones(l)], (np.tile(np.arange(l), 2), np.r_[Ed[:, 0], Ed[:, 1]])), (l, N))[:, 1:]; Fl = sp.diags(b) @ Bi; Inc = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[Ed[:, 0], Ed[:, 1]], np.tile(np.arange(l), 2))), (N, l)); In = Inc @ Fl
nin = 3 * N - 1; I = sp.identity(N); O = sp.csr_matrix((N, N - 1)); Z = sp.csr_matrix((N, N)); Zl = sp.csr_matrix((l, 2 * N))
one = sp.vstack([sp.hstack([Fl, Zl]), sp.hstack([-Fl, Zl]), sp.hstack([O, I, Z]), sp.hstack([O, -I, Z]), sp.hstack([O, Z, I]), sp.hstack([-In, -I, I])]).tocsr(); r1 = one.shape[0]
Dt = sp.identity(T) - sp.csr_matrix((np.ones(T), (t, (t + 1) % T)), (T, T)); Qs = sp.csr_matrix((-np.ones(S), (r1 - N + st, np.arange(S))), (r1, S)); Ie, Dd = sp.identity(T * S), sp.kron(Dt, sp.identity(S))
A = sp.vstack([sp.hstack([sp.kron(sp.identity(T), one), sp.kron(Dt, Qs)]), sp.hstack([sp.csr_matrix((4 * T * S, T * nin)), sp.vstack([Ie, -Ie, Dd, -Dd])])]).tocsr(); n = A.shape[1]
d = 2 * N + S + l; name = np.r_[["gas"] * N, ["wind"] * N, ["store"] * S, ["line"] * l]                                                         # capacities: how they enter the limits
Hk = sp.vstack([sp.hstack([sp.vstack([sp.csr_matrix((2 * l + N, N)), I, sp.csr_matrix((2 * N, N))]), sp.vstack([sp.csr_matrix((r1 - N, N)), -sp.diags(cf[s])]), sp.csr_matrix((r1, S)), sp.vstack([sp.identity(l), sp.identity(l), sp.csr_matrix((r1 - 2 * l, l))])]) for s in range(T)]
     + [sp.hstack([sp.csr_matrix((4 * T * S, 2 * N)), sp.vstack([sp.csr_matrix((T * S, S))] + [Eh * sp.identity(S)] * T + [sp.identity(S)] * (2 * T)), sp.csr_matrix((4 * T * S, l))])]).tocsr()
a0 = np.r_[np.concatenate([np.r_[np.zeros(r1 - N), load[s]] for s in range(T)]), np.zeros(4 * T * S)]; lo = np.r_[.01 * load0, .01 * load0, .01 * load0[st], np.full(l, .01 * np.median(load0))]; hi = np.r_[3 * load0, 4 * load0, load0[st], np.full(l, 2 * np.median(load0))]
hi = hi * ([float(v[5:]) for v in sys.argv if v.startswith('wide=')] + [1.])[0]
capital = np.r_[np.full(N, 45e3), np.full(N, 130e3), np.full(S, 60e3), np.full(l, 25e3)] * T / 365 / 24                                          # per MW, in the units of the operating cost (EUR/MWh times 24 h)
cg = g0.uniform(70, 160, N); shed = np.zeros(A.shape[0]); shed[:T * r1] = np.tile(np.r_[np.zeros(r1 - N), np.ones(N)], T); c = bd * (np.r_[np.tile(np.r_[np.zeros(N - 1), cg, np.full(N, 5.)], T), np.zeros(T * S)] + 3000 * (A.T @ shed)); ck = bd * (capital + 3000 * (Hk.T @ shed)); const = bd * 3000 * (a0 @ shed)
if way == "joint": Af = sp.vstack([sp.hstack([A, Hk]), sp.hstack([sp.csr_matrix((d, n)), sp.identity(d)]), sp.hstack([sp.csr_matrix((d, n)), -sp.identity(d)])]).tocsr(); af = np.r_[a0, -lo, hi]; cf_ = np.r_[c, ck]
opt = linprog(np.r_[c, ck], A_ub=-sp.hstack([A, Hk]).tocsr(), b_ub=a0, bounds=[(None, None)] * n + list(zip(lo, hi)), method="highs"); unit = 1 / bd * 24 / 1e6 * 1e0

def factor(A, w):
    M = (A.T @ sp.diags(w) @ A).tocsc(); f = lambda M: sla.splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
    try: return f(M)
    except RuntimeError: pass
    for e in (1e-13, 1e-11, 1e-9, 1e-7):
        try: return f((M + e * sp.diags(M.diagonal())).tocsc())
        except RuntimeError: pass
    raise RuntimeError("no factor")
def centre(A, a0, c, x):
    f = lambda x: c @ x - np.log(A @ x + a0).sum()
    for it in range(200):
        u = A @ x + a0; g = c - A.T @ (1 / u); dx = -factor(A, 1 / u**2).solve(g); dec = -g @ dx; h = min(1, .95 / max(1e-9, (-(A @ dx) / u).max()))
        while h > 1e-9 and not f(x + h * dx) <= f(x) - .1 * h * dec: h /= 2
        x = x + h * dx
        if dec < 1e-4: break
    return x
kap = np.r_[1.2 * load0, 1.5 * load0, .25 * load0[st], np.full(l, .5 * np.median(load0))] * (dict(high=1.6, low=.5).get(far, 1.)); kap = np.clip(kap, 1.5 * lo, .95 * hi)
x = np.concatenate([np.r_[np.zeros(N - 1), kap[:N] / 2, np.maximum(cf[s] * kap[N:2 * N] + kap[:N] / 2 - load[s], 0) + 20] for s in range(T)] + [np.tile(Eh * kap[2 * N:2 * N + S] / 2, T)])
x = centre(A, a0 + Hk @ kap, c, x); FO, KP, OP, acc, th = [], [], [], [], []; t0 = time.time(); q = (1 - a * a)**.5
if way == "joint":
    z = centre(Af, af, cf_, np.r_[x, kap]) if not far else np.r_[x, kap]; u = Af @ z + af; tt = draw(rng.normal(size=len(u)))
    warm, calm, wr = "damped" in sys.argv, 0, []                                # warm-up: the mean step is shortened so that no distance falls by more than nine tenths, until that is not needed in 5 rounds running
    for it in range(R):
        tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(Af, W); dz = lu.solve(Af.T @ (k * rho * (1 - rho * u)) - cf_); fr = (-(Af @ dz) / u).max(); f = min(1., .9 / ((1 + a) * max(fr, 1e-9))) if warm else 1.; warm = warm and calm < 5; calm = calm + 1 if f == 1 else 0; wr.append(f); y = z + f * (1 + a) * dz + q * lu.solve(Af.T @ (W**.5 * rng.normal(size=len(u)))); v = Af @ y + af
        ok = v.min() > 0 and (warm or np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum()); acc.append(ok)
        if ok: z, u = y, v
        tt = np.maximum(rho * u, 1e-9); e = z[n - T * S:n].reshape(T, S); Em = Eh * z[n + 2 * N:n + 2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = Af @ z + af; KP.append(z[n:].copy()); OP.append(c @ z[:n] + (ck - bd * capital) @ z[n:])
elif way == "long":                                                                # J is the step: length of one capacity step in units of the (learned) spread
    opt_ = lambda nm, v: ([float(w[len(nm) + 1:]) for w in sys.argv if w.startswith(nm + "=")] + [v])[0]; relax, gam, Hd, big, calm = int(opt_("relax", 3)), opt_("gamma", 1.), Hk.T.tocsr(), 20 * 160 * bd, int(opt_("calm", 2))
    b0 = a0 + Hk @ kap; u = A @ x + b0; tt = draw(rng.normal(size=len(u))); used = 0; cut = np.zeros(d); drag = []; sig = np.minimum(1 / (r * ck.clip(1e-9)), (hi - lo) / 4) * .3; sig = np.minimum(np.where(np.isfinite(sig), sig, 1), (hi - lo) / 4)
    newton = "newton" in sys.argv
    def turn(rem=None):                                                               # one round: damped with a capacity step to be made (rem), exact without; returns the price score and the part of the step made
        global tt, x, u, kap, b0, used, cut
        used += 1
        if rem is not None and newton: rho = 1 / u; W = rho**2; lu = factor(A, W); g = A.T @ rho - c; nu = 0 * x                                    # a Newton step towards the minimum of c.x - sum log u
        else: tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); g = A.T @ (k * rho * (1 - rho * u)) - c; nu = q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u))))
        if rem is None:
            dx = lu.solve(g); lam = k * rho * (1 - rho * (u + A @ dx)); lc = np.clip(lam, -big, 3000 * bd + big); y = x + (1 + a) * dx + nu; v = A @ y + b0; f = 1.
            ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); acc.append(ok); cut += Hd @ (lam - lc); sc = Hd @ lc
            if ok: x, u = y, v
        else:
            bk = Hk @ rem; dx = lu.solve(g); da = A @ dx; fc = min(1., .7 / max(1e-9, (-da / u).max())); sc = None; f = 0.                       # first back to the centre; the capacities move only if that needs no shortening
            if fc == 1: fo = lu.solve(-(A.T @ (W * bk))); df = A @ fo + bk; neg = df < 0; f = min(1., ((.7 * u + da)[neg] / -df[neg]).min()) if neg.any() else 1.
            way_ = fc * dx + (f * fo if f else 0); y = x + way_ + nu; bn = b0 + f * bk; v = A @ y + bn
            if v.min() <= 0: y = x + way_; v = A @ y + bn
            x, u, b0, kap = y, v, bn, kap + f * rem
        tt = np.clip(rho * u, 1e-9, 1 + 9 / k**.5) if rem is None or not newton else draw(rng.normal(size=len(u))); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = np.maximum(A @ x + b0, 1e-9)                    # MW: below that only round-off
        return sc, f
    def jump(step):                                                                   # primal-dual steps to the centre at the new capacities: distances s and prices lam stay positive, the equations s = A x + b and A'lam = c may be violated on the way
        global tt, x, u, kap, b0, used
        kap = kap + step; b0 = a0 + Hk @ kap; hist_ = []
        if KEEP and "fromx" not in sys.argv: y, s, lam = (v.copy() for v in KEEP[0])
        else: y = centre(A, b0 - Hk @ step, c, x); s = A @ y + b0 - Hk @ step; lam = 1 / s
        we = WT[0] if WT else 1.
        hot = opt_("hot", 10.)
        for it in range(80):
            used += 1; rp = A @ y + b0 - s; rd = c - A.T @ lam; w = lam / s; lu = factor(A, w); rel = np.abs(rp / s).max(); mu = min(hot, max(1., rel)); tc = mu * we - s * lam
            def direc(tc): dx = lu.solve(A.T @ (tc / s - w * rp) - rd); ds = A @ dx + rp; return dx, ds, (tc - lam * ds) / s
            lng = lambda v, dv: min(1., PDF / max(1e-9, (-dv / v).max()))
            dx, ds, dl = direc(tc); ap, ad = lng(s, ds), lng(lam, dl); pr = np.clip((s + ds) * (lam + dl) - mu * we, -.9 * mu * we, 3. * mu * we); q1 = direc(tc - pr); bp, bd_ = lng(s, q1[1]), lng(lam, q1[2])
            if bp + bd_ > ap + ad: (dx, ds, dl), ap, ad = q1, bp, bd_
            y = y + ap * dx; s = s + ap * ds; lam = lam + ad * dl; v = A @ y + b0; pr = s * lam / we; hist_.append((ap, ad))
            if mu == 1 and v.min() > 0 and np.abs(v / s - 1).max() < .01 and pr.min() > 1 / TIGHT and pr.max() < TIGHT: break
        else: print("no centre", v.min(), pr.min(), pr.max())
        KEEP[:] = [(y, np.maximum(v, 1e-9), lam)]; STEPS.append(hist_); x, u = y.copy(), np.maximum(v, 1e-9); tt = draw(rng.normal(size=len(u)))
    TIGHT = opt_("tight", 3.); PDF, STEPS, KEEP = opt_("pdf", .95), [], []
    def probe(u_):                                                                    # leverages of the limits, unbiased: squares of a Gaussian draw at the centre
        global used
        lu = factor(A, 1 / u_**2); out = 0; m_ = int(opt_("probes", 2)); used += m_
        for _ in range(m_): out = out + (A @ lu.solve(A.T @ (rng.normal(size=len(u_)) / u_)) / u_)**2 / m_
        return out, lu
    WT, FL = [], 1e-3
    def energy(): u_ = KEEP[0][1]; lu = factor(A, 1 / u_**2); return r * (c @ KEEP[0][0] + ck @ kap + .5 * np.log(np.abs(lu.U.diagonal())).sum()) if WT else r * (c @ KEEP[0][0] + ck @ kap - np.log(u_).sum())
    def force(step):
        rem = step.copy(); full = 0; n0 = used
        if "pd" in sys.argv: jump(rem); full = calm
        while full < calm and used - n0 < 400: _, f = turn(rem); rem = rem * (1 - f); full = full + 1 if f == 1 else 0
        if "centreprice" in sys.argv: drag.append(used - n0); y_, s_, l_ = KEEP[0]; acc.append(1)
        if "centreprice" in sys.argv:
            if "vol" in sys.argv:
                if not WT:
                    WT.append(np.ones(len(u)))
                    for i in range(25): WT[0] = np.maximum(WT[0] + (probe(KEEP[0][1])[0] - WT[0]) / (1 + i / 3)**.7, FL); jump(0 * step)
                else: WT[0] = np.maximum(WT[0] + opt_("gain", .2) * (probe(s_)[0] - WT[0]), FL)
                l_ = KEEP[0][2]
            return r * (Hd @ l_ - ck)
        drag.append(used - n0); return r * (np.mean([turn()[0] for _ in range(relax)], 0) - ck)
    p = rng.normal(size=d); g = force(np.zeros(d)); hist = []; VE = []; EX = []; p0_ = p
    while used < R:
        o = np.exp(-gam * J); p = p + J / 2 * sig * g; new = kap + J / 2 * sig * p; p = o * p + (1 - o * o)**.5 * rng.normal(size=d); new = new + J / 2 * sig * p             # splitting BAOAB (Leimkuhler and Matthews)
        if "exact" in sys.argv:                                                      # the price function is known, so the step can be tested: refreshed velocity, one leapfrog step, turned round if refused
            o2 = np.exp(-gam * J); p = p0_ if len(KP) else p; p = o2 * p + (1 - o2 * o2)**.5 * rng.normal(size=d); H0 = energy() + p @ p / 2; back = (kap.copy(), b0.copy(), KEEP[0], g, p); p = p + J / 2 * sig * g; new = kap + J * sig * p
        for i in np.nonzero((new < lo) | (new > hi))[0]: new[i] = 2 * (lo[i] if new[i] < lo[i] else hi[i]) - new[i]; p[i] = -p[i]
        new = np.clip(new, lo * 1.0001, hi * .9999); g = force(new - kap); p = p + J / 2 * sig * g
        if "exact" in sys.argv:
            H1 = energy() + p @ p / 2; ok = np.log(rng.random()) < H0 - H1; EX.append(ok)
            if not ok: kap, b0, KEEP[0], g, p = back; p = -p; x, u = KEEP[0][0].copy(), KEEP[0][1].copy()
            p0_ = p.copy()
        KP.append(kap.copy()); OP.append(c @ x + (ck - bd * capital) @ kap); FO.append(g.copy()); hist.append(used); VE.append(p**2)
        if used < R // 3 and len(KP) % 10 == 0: sig = np.minimum((np.array(KP[len(KP) // 2:]).std(0) / np.array(FO[len(KP) // 2:]).std(0))**.5, (hi - lo) / 3)          # spread of the positions over that of the forces: right also before the chain has spread out
        if used < R // 3 and len(KP) % 10 == 0 and opt_('fcap', 0): sig = np.minimum(sig, opt_('fcap', 0) / np.abs(np.array(FO[len(KP) // 2:]).mean(0)).clip(1e-12))
    per = used / len(KP); R = len(KP); q = sig / np.array(KP[R // 3:]).std(0); print(f"   width over spread: median {np.median(q):.2f}, largest {q.max():.1f} ({name[q.argmax()]})")
else:
    b0 = a0 + Hk @ kap; u = A @ x + b0; tt = draw(rng.normal(size=len(u))); Pm, cnt = np.zeros((d, d)), 0; vel = None; om = (J * r)**.5; gam = 2 * om; Hd = Hk.toarray(); big = 20 * 160 * bd
    for it in range(R):
        tt = draw(-a * score(tt) + q * rng.normal(size=len(u))); rho = tt / u; W = k * rho**2; lu = factor(A, W); dx = lu.solve(A.T @ (k * rho * (1 - rho * u)) - c); lam = k * rho * (1 - rho * (u + A @ dx)); s = Hk.T @ np.clip(lam, -big, 3000 * bd + big)
        if it < R // 4 or it % 5 == 0: WH = W[:, None] * Hd; Res = -lu.solve(A.T @ WH)                                                       # response of the dispatch to every capacity
        elif it % 5: Res = None
        y = x + (1 + a) * dx + q * lu.solve(A.T @ (W**.5 * rng.normal(size=len(u)))); v = A @ y + b0; ok = v.min() > 0 and np.log(rng.random()) < np.log(-np.expm1(-2 * k * rho * v)).sum() - np.log(-np.expm1(-2 * k * rho * u)).sum(); acc.append(ok)
        if ok: x, u = y, v
        if it < R // 4: P = WH.T @ (Hd + A @ Res); cnt += 1; Pm += np.linalg.inv((P + P.T) / 2 + np.diag(1 / (hi - lo)**2)); F = np.linalg.cholesky(Pm / cnt / r).T if it % 20 == 0 or it == R // 4 - 1 else F          # F'F = mean of (r P)^-1; the mean of P itself has a heavy tail
        if it >= 20:
            vel = om * F.T @ rng.normal(size=d) if vel is None else vel; vel = np.exp(-gam) * (vel + om**2 * F.T @ (F @ (r * (s - ck)))) + (1 - np.exp(-2 * gam))**.5 * om * F.T @ rng.normal(size=d)
            new = kap + vel; out = (new < lo) | (new > hi); vel[out] *= -1; step = np.where(out, 0, vel); foll = lu.solve(-(A.T @ (W * (Hk @ step)))); du = Hk @ step + A @ foll; f = min(1., .7 / max(1e-9, (-du / u).max())); th.append(f); kap = kap + f * step; x = x + f * foll; b0 = a0 + Hk @ kap; u = A @ x + b0
        tt = np.maximum(rho * u, 1e-9); e = x[n - T * S:].reshape(T, S); Em = Eh * kap[2 * N:2 * N + S]; lo_, hi_ = -e.min(0), (Em - e).min(0); e += lo_ + (hi_ - lo_) * rng.random(S); u = A @ x + b0; KP.append(kap.copy()); OP.append(c @ x + (ck - bd * capital) @ kap); FO.append(r * (s - ck))
if way == "joint" and far: print(f"   warm-up: {int(np.sum(np.array(wr) < 1))} shortened rounds, the last is round {int(np.max(np.nonzero(np.array(wr) < 1)[0], initial=-1)) + 1}; accepted in rounds 1 to 50 {np.mean(acc[:50]):.2f}, 51 to 100 {np.mean(acc[50:100]):.2f}")
KP = np.array(KP); OP = np.array(OP); [np.savez(v[5:], KP=KP[len(KP) // 3:]) for v in sys.argv if v.startswith('save=')]; cap = KP @ (bd * capital); tot = np.c_[cap, OP + const, cap + OP + const] / bd * 24 / 1e6; h = R // 2 if way != "joint" else R // 5; me = 1e6 / 24
print(f"{way} r {r:g} J {J:g} {far}, beta times {bd / (24 * 4e-5):g}: {N} nodes, T {T}, {d} capacities, {len(a0)} limits, k {k:g}, A {a}: accepted {np.mean(acc[h:]):.2f}, {(time.time() - t0) / R * 1e3:.0f} ms per round" + (f", capacity steps shortened {np.mean(np.array(th[h:]) < 1):.2f}" if th else ""))
ko = opt.x[n:]; ot = (np.r_[c, ck] @ opt.x + const) / bd * 24 / 1e6; ocap = (bd * capital @ ko) / bd * 24 / 1e6
f = lambda X: (X[h:].mean(0), (X[h:].var(0) * tau(X[h:]) / (R - h))**.5, X[h:].std(0), tau(X[h:]))
G = np.c_[tot, *(KP[:, name == nm].sum(1) for nm in ("gas", "wind", "store", "line"))]; mn, er, sd, ta = f(G); og = [ocap, ot - ocap, ot] + [ko[name == nm].sum() for nm in ("gas", "wind", "store", "line")]
for i, nm in enumerate(["capital, MEUR", "operation, MEUR", "total, MEUR", "gas, MW", "wind, MW", "stores, MW", "lines, MW"]): print(f"   {nm:16s} {mn[i]:9.2f} +- {er[i]:7.2f}  spread {sd[i]:8.2f}  tau {ta[i]:5.0f}   optimum {og[i]:9.2f}")
mk, ek, sk, tk = f(KP)
if FO: X_, F_ = KP[h:], np.array(FO[h:]); st1, st2 = lo + hi - 2 * X_, (X_ - lo) * (hi - X_) * F_; q_ = st1 + st2; er_ = q_.std(0) * (tau(q_).clip(1) / len(q_))**.5; print("   identity with a weight that vanishes at the bounds, 1 if right: mean over the capacities %.3f +- %.3f, by kind " % ((1 - (q_.mean(0) / st1.std(0)).mean()), ((er_ / st1.std(0))**2).sum()**.5 / d) + ", ".join(f"{nm} {1 - (q_.mean(0) / st1.std(0))[name == nm].mean():.2f}" for nm in ("gas", "wind", "store", "line")) + f"; deviations in standard errors: rms {np.mean((q_.mean(0) / er_)**2)**.5:.1f}, largest {np.abs(q_.mean(0) / er_).max():.1f}")
if FO: V = -(np.array(FO[h:]) * (KP[h:] - mk)).mean(0); print(f"   mean of force times distance (1 at the right temperature, less at a bound): median {np.median(V):.2f}, 10 and 90 % {np.quantile(V, .1):.2f} {np.quantile(V, .9):.2f}")
if way == "long": print(f"   mean squared velocity (1 if right): {np.mean(VE[h:]):.3f}, largest of a capacity {np.mean(VE[h:], 0).max():.2f}"); print(f"   {R} capacity steps of {per:.1f} rounds each (dragged {np.mean(drag[len(drag) // 2:]):.1f}, at most {max(drag)}); part of the prices cut off, relative to the capital cost, largest {np.abs(cut / len(acc) / (bd * capital)).max():.3f}")
w = np.argsort(-tk)[:3]; print(f"   single capacities: tau median {np.median(tk):.0f}, 90 % {np.quantile(tk, .9):.0f}; slowest " + ", ".join(f"{name[i]} {i} ({tk[i]:.0f}, {mk[i]:.0f} +- {sk[i]:.0f} of {hi[i]:.0f})" for i in w))
if far: z_ = np.abs(tot[:, 2] - mn[2]) < 3 * sd[2]; print(f"   start: total {tot[0, 2]:.1f}; within three spreads of the mean after {int(np.argmax(z_)) + 1} rounds; final state: total {tot[-1, 2]:.4f}, first capacities " + " ".join(f"{v:.2f}" for v in KP[-1][:4]))

if "pd" in sys.argv: print("   steps of the last jumps:", " | ".join(" ".join(f"{a:.2f}/{b:.2f}" for a, b in h_) for h_ in STEPS[-3:]))

if 'exact' in sys.argv: print('   exact test: accepted %.3f' % np.mean(EX[len(EX) // 2:]))
