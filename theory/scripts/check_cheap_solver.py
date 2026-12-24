"""Rounds with a Gaussian second step (theory/22) solved WITHOUT a factor of the year: exact factors of the single steps, conjugate gradients on the store levels,
preconditioned by one cyclic chain per store (matrix M^ of theory/18, Prop. 17). How do the iterations grow with the grid? System as in check_gauss_network.py.
Every iteration is one solve of all steps. Errors in the energy norm, relative to the zero start, from the identity of Hestenes and Stiefel.
  python -I theory/scripts/check_cheap_solver.py M T E K ROUNDS A [SEED] [scarce] [tight] [few]      [tol=0.1] [region=W] [cold=Q]
region: joint blocks for all stores in tiles of W x W nodes instead of one chain per store; cold: factor on beta;
few: gas at an eighth of the nodes only; tol: solve only to this absolute error in the energy norm (one unit: one standard deviation of one coordinate) and make the round exact by the test with the residual (Prop. 19), otherwise 1e-9; grid M x M; M = 16, T = 16: 0.2 s per round, M = 32: 3 s
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as sl
from scipy.special import ndtr, ndtri

tol = ([float(v[4:]) for v in sys.argv if v.startswith("tol=")] + [0.])[0]; pos = [v for v in sys.argv[1:] if v not in ("scarce", "tight", "few") and "=" not in v]; m, T, Eh, k, R, a = int(pos[0]), int(pos[1]), float(pos[2]), float(pos[3]), int(pos[4]), float(pos[5]); seed = int(pos[6]) if len(pos) > 6 else 1; scarce = "scarce" in sys.argv; tight = "tight" in sys.argv; few = "few" in sys.argv
g0 = np.random.default_rng(5); rng = np.random.default_rng(seed); N = m * m; idx = np.arange(N).reshape(m, m)

def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)

Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(2.5, 3.5, l); st = np.sort(g0.permutation(N)[:max(2, N // 4)]); S = len(st)
load0 = 10**g0.uniform(2, 3.3, N); t = np.arange(T); load = load0[None] * (1 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .1 * g0.normal(size=(T, N))); wcap = 1.3 * load0 * 10**g0.uniform(-.7, .5, N); wind = wcap[None] * np.clip(.45 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .35 * np.repeat(g0.normal(size=(T, 1)), N, 1) + .15 * g0.normal(size=(T, N)), 0, 1)
F = (.15 if tight else .5) * np.median(load0) * 10**g0.uniform(-.3, .7, l); G = load0 * (.35 if scarce else 1.2) * 10**g0.uniform(-.1, .1, N); G = np.where(g0.permutation(N) < max(2, N // 8), 8 * np.exp(np.log(load0).mean()) * (.35 if scarce else 1.2), 1.) if few else G; P = .25 * load0[st]; Em = Eh * P; bd = 24 * 4e-5 * ([float(v[5:]) for v in sys.argv if v.startswith("cold=")] + [1.])[0]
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

ran = []
side_ = ([int(v[7:]) for v in sys.argv if v.startswith("region=")] + [0])[0]; reg = (st // m // max(side_, 1)) * m + st % m // max(side_, 1); same = (reg[:, None] == reg) if side_ else np.eye(S, dtype=bool); si, sj = np.nonzero(same)
class Year:
    """M = sum of w a a' : factors of the steps, chains for the levels"""
    def __init__(s, wi, ws, spectrum=0):
        s.w, s.wd, s.lam = wi, ws[2] + ws[3], ws[0] + ws[1]; s.lu = []; s.Fd = np.empty((T, S)); s.Fb = np.empty((T, len(si))); s.KP = []
        for q in range(T):
            H = (oneT @ sp.diags(wi[q]) @ one).tocsc(); lu = sla.splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.lu.append(lu)
            w = wi[q, sh]; Y = lu.solve(Cs * w); s.Fd[q] = w - w * np.einsum("ij,ij->j", Cs, Y) + s.wd[q]; full = None
            if side_ or q < spectrum: full = -(w[:, None] * (Cs.T @ Y)); full = (full + full.T) / 2; full[np.arange(S), np.arange(S)] += w + s.wd[q]; s.Fb[q] = full[si, sj] if side_ else s.Fd[q]
            if q < spectrum: B = np.where(same, full, 0); s.KP.append((1 / sl.eigh(full, B, eigvals_only=True, subset_by_index=[0, 0])[0], sl.eigh(full, B, eigvals_only=True, subset_by_index=[S - 1, S - 1])[0]))
        if not side_: s.Fb = s.Fd
        Q = sp.block_diag([sp.csr_matrix((s.Fb[q], (si, sj)), (S, S)) for q in range(T)]).tocsr(); De = sp.kron(sp.identity(T) - sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) + 1) % T)), (T, T)), sp.identity(S)).tocsr()
        s.ch = sla.splu((De.T @ Q @ De + sp.diags(s.lam.ravel())).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.count = 0
    def steps(s, f): s.count += 1; return np.array([s.lu[q].solve(f[q]) for q in range(T)])
    def coup(s, d): v = -s.w[:, sh] * d; return np.array([Cs @ v[q] for q in range(T)]) if S < 64 else (oneT[:, sh] @ v.T).T                        # inner force of a discharge d
    def apply(s, e):
        d = Dis(e); x = -s.steps(s.coup(d)); r = (one[sh] @ x.T).T - d; return DisT(s.wd * d - s.w[:, sh] * r) + s.lam * e
    def solve(s, fx, fe, tol=1e-9, most=600, absolute=False):
        x0 = s.steps(fx); g = fe - DisT(-s.w[:, sh] * (one[sh] @ x0.T).T); e = np.zeros_like(g); r = g.copy(); z = s.ch.solve(r.ravel()).reshape(T, S); p = z.copy(); rz = (r * z).sum(); gain = []
        for it in range(most):
            q = s.apply(p); al = rz / (p * q).sum(); e += al * p; r -= al * q; z = s.ch.solve(r.ravel()).reshape(T, S); new = (r * z).sum(); gain.append(al * rz); p = z + new / rz * p; rz = new
            if len(gain) > 6 and sum(gain[-5:]) < tol**2 * (1 if absolute else sum(gain)): break
        ran.append(len(gain)); left = np.sqrt(np.maximum(np.cumsum(gain[::-1])[::-1], 0) / sum(gain)); s.its = [int(np.argmax(left <= v)) if (left <= v).any() else -1 for v in (1e-2, 1e-4, 1e-6)]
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

ui, us = slack(x, e); ti, ts = draw(rng.normal(size=ui.shape)), draw(rng.normal(size=us.shape)); its, acc, cost, KP, res = [], [], [], [], []; t0 = time.time()
for it in range(R):
    mix = lambda v: draw(-a * score(v) + (1 - a * a)**.5 * rng.normal(size=v.shape)); ti, ts = mix(ti), mix(ts); ri, rs = ti / ui, ts / us; Wi, Ws = k * ri**2, k * rs**2
    Yr = Year(Wi, Ws, T if it == R - 1 else 0); a0s = np.stack([0 * e, Em + 0 * e, P + 0 * e, P + 0 * e]); q = (1 - a * a)**.5                                 # y - x solves M (y - x) = -(1 + a) (M x - f) + noise
    if tol:
        kap = (1 + a) / (1 - a); mul = lambda x, e: back(*(lambda v, z: (Wi * (v - ain), Ws * (z - a0s)))(*slack(x, e))); hx, he = back(k * ri - Wi * ain, k * rs - Ws * a0s); mx, me = mul(x, e); nx, ne = back(Wi**.5 * rng.normal(size=ui.shape), Ws**.5 * rng.normal(size=us.shape))
        bx, be = hx - cin + (mx + kap**.5 * nx) / kap, he + (me + kap**.5 * ne) / kap; z = 2 / (1 + 1 / kap); fx, fe = Yr.solve(z * bx, z * be, tol, absolute=True); mx, me = mul(fx, fe); rx, re = (1 + 1 / kap) * mx - 2 * bx, (1 + 1 / kap) * me - 2 * be
        dx, de = fx - 2 * x, fe - 2 * e; corr = -((dx * rx).sum() + (de * re).sum()) / 2; res.append(corr)
    else:
        corr = 0.; vi, vs = k * ri * (1 - ri * ui), k * rs * (1 - rs * us); gx, ge = back((1 + a) * vi + q * Wi**.5 * rng.normal(size=ui.shape), (1 + a) * vs + q * Ws**.5 * rng.normal(size=us.shape)); dx, de = Yr.solve(gx - (1 + a) * cin, ge)
    its.append(Yr.its); KP += Yr.KP; vi, vs = slack(x + dx, e + de); lw = lambda r, u: np.log(-np.expm1(-2 * k * r * u)).sum()
    ok = min(vi.min(), vs.min()) > 0 and np.log(rng.random()) < corr + lw(ri, vi) + lw(rs, vs) - lw(ri, ui) - lw(rs, us); acc.append(ok)
    if ok: x, e, ui, us = x + dx, e + de, vi, vs
    ti, ts = ri * ui, rs * us
    lo, hi = -e.min(0), (Em - e).min(0); e = e + (lo + (hi - lo) * rng.random(S)); ui, us = slack(x, e); cost.append((cin * x).sum())                       # exact shift of the whole level (no cost: uniform)
its = np.array(its); h = R // 2; KP = np.array(KP)
print(f"   {(time.time() - t0) / R:.2f} s per round, accepted {np.mean(acc[h:]):.2f}; iterations to 1e-2, 1e-4, 1e-6: median {np.median(its[h:], 0)}, largest {its[h:].max(0)}, first round {its[0]}; all steps of the last round: K_t median, 90 %, largest {np.quantile(KP[:, 0], [.5, .9, 1]).round(1)}, p_t {np.quantile(KP[:, 1], [.5, .9, 1]).round(1)}, last round {its[-1]}; cost {np.mean(cost[h:]):.6g} (first half {np.mean(cost[R // 4:h]):.6g})")
if tol: print(f"   solved to an energy norm of the error of {tol:g}: iterations made median {np.median(ran[-(R - h):]):.0f}; log ratio of the test with the residual, standard deviation {np.std(res[h:]):.2f}")
