"""Capacity scores from the solve of a round (theory/23): the round with a Gaussian second step gives a price for every limit, lam_a = k rho_a (1 - rho_a u_a(xhat)), that balances the
costs exactly. Summed over the limits that a capacity enters: the derivative of log Z with respect to it. System and solver as in check_cheap_solver.py.
Printed for gas, store power and line capacities, in units of beta: mean, scatter of one round, tau, error of the mean; for gas also two estimates from line draws (gas with dump, gas with shedding).
With lp also the optimum of the linear program between the mean cost and the dual value of the mean prices.
  python -I theory/scripts/check_dual_score.py M T E K ROUNDS A [SEED] [scarce] [tight] [few] [lp]
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as sl
from scipy.special import ndtr, ndtri

pos = [v for v in sys.argv[1:] if v not in ("scarce", "tight", "few", "lp")]; m, T, Eh, k, R, a = int(pos[0]), int(pos[1]), float(pos[2]), float(pos[3]), int(pos[4]), float(pos[5]); seed = int(pos[6]) if len(pos) > 6 else 1; scarce = "scarce" in sys.argv; tight = "tight" in sys.argv; few = "few" in sys.argv
g0 = np.random.default_rng(5); rng = np.random.default_rng(seed); N = m * m; idx = np.arange(N).reshape(m, m)

def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)

Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(2.5, 3.5, l); st = np.sort(g0.permutation(N)[:max(2, N // 4)]); S = len(st)
load0 = 10**g0.uniform(2, 3.3, N); t = np.arange(T); load = load0[None] * (1 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .1 * g0.normal(size=(T, N))); wcap = 1.3 * load0 * 10**g0.uniform(-.7, .5, N); wind = wcap[None] * np.clip(.45 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .35 * np.repeat(g0.normal(size=(T, 1)), N, 1) + .15 * g0.normal(size=(T, N)), 0, 1)
F = (.15 if tight else .5) * np.median(load0) * 10**g0.uniform(-.3, .7, l); G = load0 * (.35 if scarce else 1.2) * 10**g0.uniform(-.1, .1, N); G = np.where(g0.permutation(N) < max(2, N // 8), 8 * np.exp(np.log(load0).mean()) * (.35 if scarce else 1.2), 1.) if few else G; P = .25 * load0[st]; Em = Eh * P; bd = 24 * 4e-5
Bi = sp.csr_matrix((np.r_[np.ones(l), -np.ones(l)], (np.tile(np.arange(l), 2), np.r_[Ed[:, 0], Ed[:, 1]])), (l, N))[:, 1:]; Fl = sp.diags(b) @ Bi; Inc = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[Ed[:, 0], Ed[:, 1]], np.tile(np.arange(l), 2))), (N, l)); In = Inc @ Fl
nin = 3 * N - 1; I = sp.identity(N); O = sp.csr_matrix((N, N - 1)); Z = sp.csr_matrix((N, N)); Zl = sp.csr_matrix((l, 2 * N))
one = sp.vstack([sp.hstack([Fl, Zl]), sp.hstack([-Fl, Zl]), sp.hstack([O, I, Z]), sp.hstack([O, -I, Z]), sp.hstack([O, Z, I]), sp.hstack([-In, -I, I])]).tocsr(); r1 = one.shape[0]; oneT = one.T.tocsr(); sh = r1 - N + st; Cs = one[sh].toarray().T       # shed rows of the store nodes
ain = np.array([np.r_[F, F, np.zeros(N), G, np.zeros(N), load[s] - wind[s]] for s in range(T)]); cg, cw = g0.uniform(70, 160, N), 5.
cin = np.tile(np.r_[np.zeros(N - 1), cg, np.full(N, cw)] + 3000 * (oneT @ np.r_[np.zeros(r1 - N), np.ones(N)]), (T, 1)) * bd                             # discharge summed over the cycle is 0: no cost on the levels
Dis = lambda e: e - np.roll(e, -1, 0); DisT = lambda d: d - np.roll(d, 1, 0)

def slack(x, e):
    d = Dis(e); u = (one @ x.T).T + ain; u[:, sh] -= d; return u, np.stack([e, Em - e, P + d, P - d])
def back(vi, vs):
    """transpose of the map to the slacks"""
    return (oneT @ vi.T).T, vs[0] - vs[1] + DisT(vs[2] - vs[3] - vi[:, sh])

class Year:
    """M = sum of w a a' : factors of the steps, chains for the levels"""
    def __init__(s, wi, ws, spectrum=0):
        s.w, s.wd, s.lam = wi, ws[2] + ws[3], ws[0] + ws[1]; s.lu = []; s.Fd = np.empty((T, S)); s.KP = []
        for q in range(T):
            H = (oneT @ sp.diags(wi[q]) @ one).tocsc(); lu = sla.splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.lu.append(lu)
            w = wi[q, sh]; Y = lu.solve(Cs * w); s.Fd[q] = w - w * np.einsum("ij,ij->j", Cs, Y) + s.wd[q]
            if q < spectrum: E = -(w[:, None] * (Cs.T @ Y)); E = (E + E.T) / 2; E[np.arange(S), np.arange(S)] += w + s.wd[q]; h = 1 / np.sqrt(s.Fd[q]); ev = np.linalg.eigvalsh(E * h[:, None] * h); s.KP.append((1 / ev[0], ev[-1]))
        nz = np.arange(T * S).reshape(T, S); up = np.roll(nz, -1, 0); dn = np.roll(s.Fd, 1, 0)
        s.ch = sla.splu((sp.diags((s.Fd + dn + s.lam).ravel()) - sp.csr_matrix((np.r_[s.Fd.ravel(), s.Fd.ravel()], (np.r_[nz.ravel(), up.ravel()], np.r_[up.ravel(), nz.ravel()])), (T * S, T * S))).tocsc()); s.count = 0
    def steps(s, f): s.count += 1; return np.array([s.lu[q].solve(f[q]) for q in range(T)])
    def coup(s, d): v = -s.w[:, sh] * d; return np.array([Cs @ v[q] for q in range(T)]) if S < 64 else (oneT[:, sh] @ v.T).T                        # inner force of a discharge d
    def apply(s, e):
        d = Dis(e); x = -s.steps(s.coup(d)); r = (one[sh] @ x.T).T - d; return DisT(s.wd * d - s.w[:, sh] * r) + s.lam * e
    def solve(s, fx, fe, tol=1e-9, most=600):
        x0 = s.steps(fx); g = fe - DisT(-s.w[:, sh] * (one[sh] @ x0.T).T); e = np.zeros_like(g); r = g.copy(); z = s.ch.solve(r.ravel()).reshape(T, S); p = z.copy(); rz = (r * z).sum(); gain = []
        for it in range(most):
            q = s.apply(p); al = rz / (p * q).sum(); e += al * p; r -= al * q; z = s.ch.solve(r.ravel()).reshape(T, S); new = (r * z).sum(); gain.append(al * rz); p = z + new / rz * p; rz = new
            if len(gain) > 6 and sum(gain[-4:]) < tol**2 * sum(gain): break
        left = np.sqrt(np.maximum(np.cumsum(gain[::-1])[::-1], 0) / sum(gain)); s.its = [int(np.argmax(left <= v)) if (left <= v).any() else -1 for v in (1e-2, 1e-4, 1e-6)]
        return x0 - s.steps(s.coup(Dis(e))), e

x = np.array([np.r_[np.zeros(N - 1), G / 2, np.maximum(wind[s] + G / 2 - load[s], 0) + 20] for s in range(T)]); e = np.tile(Em / 2, (T, 1)); t0 = time.time(); newton = []
val = lambda x, ui, us: (cin * x).sum() - np.log(ui).sum() - np.log(us).sum()
for it in range(150):                                                         # centre: minimum of c.x - sum log u, by Newton steps with a line search and the same solver
    ui, us = slack(x, e); Yr = Year(1 / ui**2, 1 / us**2); bx, be = back(1 / ui, 1 / us); gx, ge = bx - cin, be; dx, de = Yr.solve(gx, ge, 1e-5); dec = (gx * dx).sum() + (ge * de).sum(); newton.append(Yr.its[2]); vi, vs = slack(x + dx, e + de)
    h = min(1., .95 / max(1e-9, ((ui - vi) / ui).max(), ((us - vs) / us).max())); f0 = val(x, ui, us)
    while val(x + h * dx, *slack(x + h * dx, e + h * de)) > f0 - .1 * h * dec and h > 1e-6: h /= 2
    x, e = x + h * dx, e + h * de
    if dec < 1e-3: break
print(f"{N} nodes, {S} stores of {Eh:g} steps, T {T}, limits {ui.size + us.size}, k {k:g}, A {a}{', scarce' if scarce else ''}{', tight lines' if tight else ''}{', gas at 1/8 of the nodes' if few else ''}: centre after {it + 1} Newton steps, {time.time() - t0:.0f} s, iterations to 1e-6 median {np.median(newton):.0f}, largest {max(newton)}", flush=True)

ui, us = slack(x, e); ti, ts = draw(rng.normal(size=ui.shape)), draw(rng.normal(size=us.shape)); SC, LA, LB, acc, cost = [], [], [], [], []; sumi, sums = 0, 0; t0 = time.time(); q = (1 - a * a)**.5
il = np.arange(l); ig = 2 * l + N + np.arange(N); caps = lambda li, ls: np.r_[li[:, ig].sum(0), (ls[2] + ls[3]).sum(0), (li[:, il] + li[:, il + l]).sum(0)]
for it in range(R):
    mix = lambda v: draw(-a * score(v) + q * rng.normal(size=v.shape)); ti, ts = mix(ti), mix(ts); ri, rs = ti / ui, ts / us; Wi, Ws = k * ri**2, k * rs**2; Yr = Year(Wi, Ws)
    gx, ge = back(k * ri * (1 - ri * ui), k * rs * (1 - rs * us)); mx, me = Yr.solve(gx - cin, ge); nx, ne = Yr.solve(*back(Wi**.5 * rng.normal(size=ui.shape), Ws**.5 * rng.normal(size=us.shape)))
    if it >= R // 5:
        hi, hs = slack(x + mx, e + me); li, ls = k * ri * (1 - ri * hi), k * rs * (1 - rs * hs); SC.append(caps(li, ls) / bd); sumi, sums = sumi + li, sums + ls
        g, dmp, sd = x[:, N - 1:2 * N - 1], x[:, 2 * N - 1:], ui[:, -N:]
        sl_ = bd * (cg + cw); L = G - g + np.minimum(g, dmp); LA.append((sl_ / np.expm1(sl_ * L)).sum(0) / bd)
        sl_ = bd * (3000 - cg); L = np.minimum(G - g, sd) + g; LB.append(np.where(G - g < sd, sl_ / -np.expm1(-sl_ * L), 0).sum(0) / bd)
    dx, de = (1 + a) * mx + q * nx, (1 + a) * me + q * ne; vi, vs = slack(x + dx, e + de); lw = lambda r, u: np.log(-np.expm1(-2 * k * r * u)).sum()
    ok = min(vi.min(), vs.min()) > 0 and np.log(rng.random()) < lw(ri, vi) + lw(rs, vs) - lw(ri, ui) - lw(rs, us); acc.append(ok)
    if ok: x, e, ui, us = x + dx, e + de, vi, vs
    ti, ts = ri * ui, rs * us; lo, hi = -e.min(0), (Em - e).min(0); e = e + (lo + (hi - lo) * rng.random(S)); ui, us = slack(x, e); cost.append((cin * x).sum() / bd)
print(f"   {(time.time() - t0) / R:.2f} s per round, accepted {np.mean(acc):.2f}")
def tau(X, B=16): n = len(X) // B; X = X[:n * B]; return n * X.reshape(B, n, -1).mean(1).var(0, ddof=1) / X.var(0)
SC, LA, LB = map(np.array, (SC, LA, LB)); n = len(SC); f = lambda v: "  ".join(f"{z:9.3g}" for z in v)
for nm, o, m_, X2 in (("gas", 0, N, (("line gas + dump", LA), ("line gas + shed", LB))), ("store power", N, S, ()), ("lines", N + S, l, ())):
    X = SC[:, o:o + m_]; pick = np.argsort(-X.mean(0))[np.linspace(0, m_ - 1, 8).astype(int)]
    for lab, Y in (("prices of the solve", X),) + X2:
        Y = Y[:, pick]; ta = tau(Y); print(f"{nm}, {lab}\n   mean    {f(Y.mean(0))}\n   scatter {f(Y.std(0))}\n   tau     {f(ta)}\n   error   {f((Y.var(0) * ta / n)**.5)}")
        if lab != "prices of the solve": z = (Y.mean(0) - X[:, pick].mean(0)) / (Y.var(0) * ta / n + X[:, pick].var(0) * tau(X[:, pick]) / n)**.5; print(f"   deviation in errors {f(z)}")
if "lp" in sys.argv:
    li, ls = sumi / n, sums / n; dual = -((li * ain).sum() + (ls * np.array([0 * Em, Em, P, P])[:, None]).sum()) / bd; cst = 3000 * ((load - wind).sum())
    from scipy.optimize import linprog
    nx = T * nin; D = sp.identity(T) - sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) + 1) % T)), (T, T)); J = sp.csr_matrix((-np.ones(S), (sh, np.arange(S))), (r1, S))
    A = sp.vstack([sp.hstack([sp.kron(sp.identity(T), one), sp.kron(D, J)]), sp.hstack([sp.csr_matrix((2 * T * S, nx)), sp.vstack([sp.kron(D, sp.identity(S)), -sp.kron(D, sp.identity(S))])])]).tocsr()
    r = linprog(np.r_[cin.ravel() / bd, np.zeros(T * S)], A_ub=-A, b_ub=np.r_[ain.ravel(), np.tile(P, 2 * T)], bounds=[(None, None)] * nx + [(0, Em[j]) for _ in range(T) for j in range(S)], method="highs")
    neg = np.minimum(li, 0).sum() + np.minimum(ls, 0).sum(); print(f"cost (EUR, with shedding): dual value of the mean prices {dual + cst:.7g}, optimum {r.fun + cst:.7g}, mean of the sampler {np.mean(cost[R // 5:]) + cst:.7g}; one unit of 1/beta {1 / bd:.4g}, unknowns {nx + T * S}; negative part of the mean prices {neg / (li.sum() + ls.sum()):.1e} of their sum")
