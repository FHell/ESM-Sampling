"""Capacities AND dispatch in one Gaussian draw per round, solved without a factor of the year (theory/28). Grid with voltage law, stores at a quarter of the nodes; gas, wind, store power and lines free; one temperature
(law exp(-beta cost) on the joint polytope, theory/23 par. 23.5). Exact factors of the steps; conjugate gradients on (levels, capacities); preconditioner: per tile of nodes its levels (chain over the year) and its capacities (border) together.
First the centre by damped Newton steps, then ROUNDS exact rounds from it (too few for averages; the cost is printed to compare variants).
  python -I theory/scripts/check_capacity_solver.py M T E K ROUNDS A [SEED] [cold=Q] [region=W] [cap=diag|tile|full] [apart] [few] [lp] [spec] [draws [tol=1e-1] [plainstep] [e=0]]
    cold: factor on beta; region: side of the tiles; apart: levels and capacities preconditioned separately; few: gas mostly at an eighth of the nodes; lp: optimum by HiGHS; spec: eigenvalues of the preconditioned matrix, bound from single steps, second levels (dense)
    draws: volumetric centre and ROUNDS independent draws of capacities and dispatch with random weights (theory/29), tol: accuracy of the conjugate gradients, plainstep: one solve per step instead of two, e: exponent of the weights in the metric (29 par. 29.8), 0.35 is best
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as sl
from scipy.special import ndtr, ndtri
opt = lambda nm, v: ([w[len(nm) + 1:] for w in sys.argv if w.startswith(nm + "=")] + [v])[0]; pos = [v for v in sys.argv[1:] if "=" not in v and v not in ("few", "apart", "lp", "spec", "draws", "plainstep")]
m, T, Eh, k, R, a = int(pos[0]), int(pos[1]), float(pos[2]), float(pos[3]), int(pos[4]), float(pos[5]); seed = int(pos[6]) if len(pos) > 6 else 1; W_ = int(opt("region", "4")); mode = opt("cap", "tile"); joint = "apart" not in sys.argv; few = "few" in sys.argv
g0 = np.random.default_rng(5); rng = np.random.default_rng(seed); N = m * m; idx = np.arange(N).reshape(m, m)
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)
Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(2.5, 3.5, l); st = np.sort(g0.permutation(N)[:max(2, N // 4)]); S = len(st)
load0 = 10**g0.uniform(2, 3.3, N); t = np.arange(T); load = load0[None] * (1 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .1 * g0.normal(size=(T, N)))
cf = np.clip(.4 + .1 * np.cos(2 * np.pi * t / T)[:, None] + .25 * np.repeat(g0.normal(size=(T, 1)), N, 1) + .1 * g0.normal(size=(T, N)) + g0.uniform(-.1, .1, N), .01, 1); bd = 24 * 4e-5 * float(opt("cold", "1"))
Bi = sp.csr_matrix((np.r_[np.ones(l), -np.ones(l)], (np.tile(np.arange(l), 2), np.r_[Ed[:, 0], Ed[:, 1]])), (l, N))[:, 1:]; Fl = sp.diags(b) @ Bi; Inc = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[Ed[:, 0], Ed[:, 1]], np.tile(np.arange(l), 2))), (N, l)); In = Inc @ Fl
nin = 3 * N - 1; I = sp.identity(N); O = sp.csr_matrix((N, N - 1)); Z = sp.csr_matrix((N, N)); Zl = sp.csr_matrix((l, 2 * N))
one = sp.vstack([sp.hstack([Fl, Zl]), sp.hstack([-Fl, Zl]), sp.hstack([O, I, Z]), sp.hstack([O, -I, Z]), sp.hstack([O, Z, I]), sp.hstack([-In, -I, I])]).tocsr(); r1 = one.shape[0]; oneT = one.T.tocsr(); sh = r1 - N + st; Cs = one[sh].toarray().T
ig = np.arange(N); iw = N + ig; ip = 2 * N + np.arange(S); il = 2 * N + S + np.arange(l); d = 2 * N + S + l
gcap = np.ones(N)
if few: gcap = np.where(g0.permutation(N) < max(2, N // 8), 1., .02)                                                                          # gas mostly at an eighth of the nodes: upper bound of the others small
# signs of the shed row: shed = load - wind cf - gas + dump - discharge - inflow: capacity of wind enters with -cf
Hin = [sp.csr_matrix((np.r_[np.ones(2 * l), np.ones(N), -cf[s]], (np.r_[np.arange(2 * l), 2 * l + N + ig, r1 - N + ig], np.r_[il, il, ig, iw])), (r1, d)) for s in range(T)]; HinT = [h.T.tocsr() for h in Hin]
ain = np.array([np.r_[np.zeros(r1 - N), load[s]] for s in range(T)])
lo = np.r_[.01 * load0, .01 * load0, .01 * load0[st], np.full(l, .01 * np.median(load0))]; hi = np.r_[3 * load0 * (gcap if not few else np.where(gcap == 1, 8., .05)), 4 * load0, load0[st], np.full(l, 2 * np.median(load0))]
capital = np.r_[np.full(N, 45e3), np.full(N, 130e3), np.full(S, 60e3), np.full(l, 25e3)] * T / 365 / 24; cg = g0.uniform(70, 160, N)
shed = np.r_[np.zeros(r1 - N), np.ones(N)]; cin = np.tile(np.r_[np.zeros(N - 1), cg, np.full(N, 5.)] + 3000 * (oneT @ shed), (T, 1)) * bd; ck = bd * (capital + 3000 * sum(h @ shed for h in HinT)); const = bd * 3000 * load.sum()
Dis = lambda e: e - np.roll(e, -1, 0); DisT = lambda v: v - np.roll(v, 1, 0)
def lin(x, e, c):
    """linear part of the slacks: inner limits (T, r1), stores (4, T, S), bounds (2, d)"""
    dd = Dis(e); u = (one @ x.T).T + np.array([h @ c for h in Hin]); u[:, sh] -= dd; p = c[ip]; return u, np.stack([e, Eh * p - e, p + dd, p - dd]), np.stack([c, -c])
def back(vi, vs, vb):
    gc = sum(HinT[q] @ vi[q] for q in range(T)) + vb[0] - vb[1]; gc[ip] += Eh * vs[1].sum(0) + (vs[2] + vs[3]).sum(0); return (oneT @ vi.T).T, vs[0] - vs[1] + DisT(vs[2] - vs[3] - vi[:, sh]), gc
def slack(x, e, c): ui, us, ub = lin(x, e, c); return ui + ain, us, ub + np.stack([-lo, hi])
dot = lambda p, q: sum((i * j).sum() for i, j in zip(p, q))
reg = (st // m // W_) * m + st % m // W_; same = reg[:, None] == reg; si, sj = np.nonzero(same); node = np.r_[ig, ig, st, Ed[:, 0]]; rc = (node // m // W_) * m + node % m // W_; samec = rc[:, None] == rc; joined = (reg[:, None] == rc)[None]
De = sp.kron(sp.identity(T) - sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) + 1) % T)), (T, T)), sp.identity(S)).tocsr(); CAP = 1e6     # largest weight inside the preconditioner: a distance of 1e-6 MW has weight 1e12 and the blocks, differences of such numbers, lose all digits; the matrix itself is applied with the true weights
class Year:
    def __init__(s, wi, ws, wb):
        s.w, s.ws, s.wb = wi, ws, wb; s.lu = []; Fb = np.empty((T, len(si))); P = np.zeros((d, d)); G = np.empty((T, S, d))
        for q in range(T):
            H = (oneT @ sp.diags(wi[q]) @ one).tocsc(); lu = sla.splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.lu.append(lu); wq = np.minimum(wi[q], CAP)
            if wi[q].max() > CAP: lu = sla.splu((oneT @ sp.diags(wq) @ one).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
            w = wq[sh]; Y = lu.solve(Cs * w)
            full = -(w[:, None] * (Cs.T @ Y)); full = (full + full.T) / 2; full[np.arange(S), np.arange(S)] += w + ws[2, q] + ws[3, q]; Fb[q] = full[si, sj]
            WH = sp.diags(wq) @ Hin[q]; B = (oneT @ WH).toarray(); P += (HinT[q] @ WH).toarray() - B.T @ lu.solve(B); G[q] = -(WH[sh].toarray()) + Y.T @ B; G[q, np.arange(S), ip] += ws[2, q] - ws[3, q]
        P[ip, ip] += Eh**2 * ws[1].sum(0) + (ws[2] + ws[3]).sum(0); P[np.arange(d), np.arange(d)] += wb.sum(0); P = (P + P.T) / 2
        Q = sp.block_diag([sp.csr_matrix((Fb[q], (si, sj)), (S, S)) for q in range(T)]).tocsr(); s.ch = sla.splu((De.T @ Q @ De + sp.diags((ws[0] + ws[1]).ravel())).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        if joint:
            K = DisT(G); K[:, np.arange(S), ip] -= Eh * ws[1]; K = K * (joined if mode != "full" else 1); s.K = K.reshape(T * S, d); P = np.where(samec, P, 0) if mode == "tile" else P; P = P - s.K.T @ s.ch.solve(s.K)
        s.D = np.diag(P)**.5; P = P / s.D / s.D[:, None]; P = np.eye(d) if mode == "diag" else np.where(samec, P, 0) if mode == "tile" else P; s.pc = sl.cho_factor(P + 1e-12 * np.eye(d))
    def steps(s, f): return np.array([s.lu[q].solve(f[q]) for q in range(T)])
    def pre(s, r):
        if joint: y = s.ch.solve(r[0].ravel()); z = sl.cho_solve(s.pc, (r[1] - s.K.T @ y) / s.D) / s.D; return (y - s.ch.solve(s.K @ z)).reshape(T, S), z
        return s.ch.solve(r[0].ravel()).reshape(T, S), sl.cho_solve(s.pc, r[1] / s.D) / s.D
    def apply(s, e, c):
        ui, us, ub = lin(np.zeros((T, nin)), e, c); x = -s.steps((oneT @ (s.w * ui).T).T); ui = ui + (one @ x.T).T; _, ge, gc = back(s.w * ui, s.ws * us, s.wb * ub); return ge, gc
    def solve(s, f, tol=1e-8, most=400):
        x0 = s.steps(f[0]); _, ge, gc = back(s.w * (one @ x0.T).T, np.zeros((4, T, S)), np.zeros((2, d))); r = [f[1] - ge, f[2] - gc]; v = [np.zeros_like(r[0]), np.zeros_like(r[1])]; z = s.pre(r); p = z; rz = dot(r, z); gain = []
        for it in range(most):
            q = s.apply(*p); al = rz / dot(p, q); v = [i + al * j for i, j in zip(v, p)]; r = [i - al * j for i, j in zip(r, q)]; z = s.pre(r); new = dot(r, z); gain.append(al * rz); p = [i + new / rz * j for i, j in zip(z, p)]; rz = new
            if len(gain) > 6 and sum(gain[-5:]) < tol**2 * sum(gain): break
        left = np.sqrt(np.maximum(np.cumsum(gain[::-1])[::-1], 0)); s.its = [int(np.argmax(left <= u)) if (left <= u).any() else len(gain) for u in (1., .1)] + [int(np.argmax(left <= u * left[0])) for u in (1e-4, 1e-6)]
        s.tot = len(gain); ui, _, _ = lin(np.zeros((T, nin)), *v); return x0 - s.steps((oneT @ (s.w * ui).T).T), v[0], v[1]
c = np.r_[1.2 * load0, 1.5 * load0, .25 * load0[st], np.full(l, .5 * np.median(load0))]; c = np.clip(c, 1.5 * lo, .95 * hi); e = np.tile(Eh * c[ip] / 2, (T, 1)); x = np.array([np.r_[np.zeros(N - 1), c[ig] / 2, np.maximum(cf[s] * c[iw] + c[ig] / 2 - load[s], 0) + 20] for s in range(T)]); t0 = time.time(); newton = []
val = lambda x, c, U: (cin * x).sum() + ck @ c - sum(np.log(u).sum() for u in U)
for it in range(200):
    U = slack(x, e, c); Yr = Year(*(1 / u**2 for u in U)); g = back(*(1 / u for u in U)); g = (g[0] - cin, g[1], g[2] - ck); dz = Yr.solve(g, 1e-4); dec = dot(g, dz); newton.append(Yr.its[2]); L = lin(*dz); h = min([1.] + [.95 / max(1e-9, (-i / u).max()) for i, u in zip(L, U)]); f0 = val(x, c, U)
    while val(x + h * dz[0], c + h * dz[2], slack(x + h * dz[0], e + h * dz[1], c + h * dz[2])) > f0 - .1 * h * dec and h > 1e-6: h /= 2
    x, e, c = x + h * dz[0], e + h * dz[1], c + h * dz[2]
    if dec < 1e-2: break
print(f"{N} nodes, T {T}, {S} stores of {Eh:g} steps, {d} capacities, {sum(u.size for u in U)} limits, k {k:g}, A {a}, beta x {opt('cold', '1')}, tiles {W_}, capacities {mode}{' with the levels' if joint else ''}{', gas at 1/8' if few else ''}: centre after {it + 1} Newton steps ({np.median(newton):.0f} iterations to 1e-4, at most {max(newton)}), {time.time() - t0:.0f} s", flush=True)
print(f"   cost at the centre {(val(x, c, []) + const) / bd * 24 / 1e6:.2f} MEUR")
if "lp" in sys.argv:                                                                 # the slacks as rows: unknowns (x, levels, capacities)
    from scipy.optimize import linprog
    n1, n2 = T * nin, T * S; Es = sp.csr_matrix((-np.ones(S), (sh, np.arange(S))), (r1, S)); Ip = sp.csr_matrix((np.ones(S), (np.arange(S), ip)), (S, d)); Ie = sp.identity(n2); tile = sp.vstack([Ip] * T); O1 = sp.csr_matrix((n2, n1))
    A_ = sp.vstack([sp.hstack([sp.kron(sp.identity(T), one), sp.kron(sp.identity(T), Es) @ De, sp.vstack(Hin)]), sp.hstack([O1, Ie, 0 * tile]), sp.hstack([O1, -Ie, Eh * tile]), sp.hstack([O1, De, tile]), sp.hstack([O1, -De, tile])]).tocsr()
    q = linprog(np.r_[cin.ravel(), np.zeros(n2), ck] / bd, -A_, np.r_[ain.ravel(), np.zeros(4 * n2)], bounds=[(None, None)] * (n1 + n2) + list(zip(lo, hi)), method="highs"); n_ = n1 + n2 + d; print(f"   optimum {(q.fun + const / bd) * 24 / 1e6:.2f} MEUR ({q.message[:40]}); number of variables / beta = {n_ / bd * 24 / 1e6:.2f}, limits / beta = {(A_.shape[0] + 2 * d) / bd * 24 / 1e6:.2f} MEUR")
if "spec" in sys.argv:
    U = slack(x, e, c)
    for lab in ("centre", "round"):
        rho = [1 / u for u in U] if lab == "centre" else [draw(rng.normal(size=u.shape)) / u for u in U]; kk = 1 if lab == "centre" else k; Yr = Year(*(kk * r**2 for r in rho)); n = T * S + d; A = np.empty((n, n)); B = np.empty((n, n))
        for i in range(n):
            v = np.zeros(n); v[i] = 1; q = Yr.apply(v[:T * S].reshape(T, S), v[T * S:]); A[i] = np.r_[q[0].ravel(), q[1]]; q = Yr.pre([v[:T * S].reshape(T, S), v[T * S:]]); B[i] = np.r_[q[0].ravel(), q[1]]
        A = (A + A.T) / 2; B = (B + B.T) / 2; sc = np.diag(A)**.5; A = A / sc / sc[:, None]; B = B * sc * sc[:, None]; L = np.linalg.cholesky(A + 1e-14 * np.eye(n)); ne = T * S
        w_ = np.linalg.eigvalsh(L.T @ B @ L); Ks, ps = [], []; tv = np.r_[reg, rc]; same_ = tv[:, None] == tv; tot = 0
        for q in range(T):
            w = Yr.w[q]; ny = nin; big = np.zeros((nin + S + d,) * 2); J = np.zeros((r1, S + d)); J[sh, np.arange(S)] = -1; J[:, S:] = Hin[q].toarray(); a1 = one.toarray(); F_ = (J.T * w) @ J; X = (a1.T * w) @ J; F_ = F_ - X.T @ Yr.lu[q].solve(X)
            for sg, ww in ((1, Yr.ws[2, q]), (-1, Yr.ws[3, q])): V = np.zeros((S, S + d)); V[:, :S] = sg * np.eye(S); V[np.arange(S), S + ip] = 1; F_ += (V.T * ww) @ V
            F_ = (F_ + F_.T) / 2; z = np.diag(F_)**.5; F_ = F_ / z / z[:, None]; H_ = np.where(same_, F_, 0); g_ = np.linalg.cholesky(F_ + 1e-13 * np.eye(S + d)); g2 = np.linalg.cholesky(H_ + 1e-13 * np.eye(S + d)); q1 = np.linalg.solve(g_, np.linalg.solve(g_, H_).T); q2 = np.linalg.solve(g2, np.linalg.solve(g2, F_).T); Ks.append(np.linalg.eigvalsh(q1)[-1]); ps.append(np.linalg.eigvalsh(q2)[-1])
        print(f"   {lab}: year 1/K = 1/{1 / w_[0]:.0f}, p {w_[-1]:.2f}; single steps K_t median {np.median(Ks):.0f}, 90 % {np.quantile(Ks, .9):.0f}, largest {max(Ks):.0f}; p_t median {np.median(ps):.2f}, largest {max(ps):.2f}")
        def show(nm, B):
            w = np.linalg.eigvalsh(L.T @ B @ L); print(f"   {lab}, {nm}: {w[0]:.1e} to {w[-1]:.2f}, ratio^.5 {(w[-1] / max(w[0], 1e-300))**.5:.0f}; below 0.3, 0.1, 0.01: {[int((w < z).sum()) for z in (.3, .1, .01)]}, above 3: {(w > 3).sum()}")
        def plus(W): return B + W @ np.linalg.solve(W.T @ A @ W + 1e-13 * np.eye(W.shape[1]), W.T)
        tl = np.r_[np.tile(reg, T), rc]; sm = tl[:, None] == tl; C, K = A[:ne, :ne], A[:ne, ne:]; Ch = np.where(sm[:ne, :ne], C, 0); Kh = np.where(sm[:ne, ne:], K, 0); E = np.zeros((n, d)); E[ne:] = np.eye(d)
        show("tiles", B); show("+ capacities, levels fixed", plus(E)); W = E.copy(); W[:ne] = -np.linalg.solve(Ch, Kh); show("+ capacities, levels of the tile answer", plus(W)); W = E.copy(); W[:ne] = -np.linalg.solve(C, K); show("+ capacities, all levels answer", plus(W))
        tn = np.unique(tl); Zt = np.zeros((n, T * len(tn))); 
        for q in range(T):
            for j, u in enumerate(tn): Zt[q * S:(q + 1) * S, q * len(tn) + j] = (reg == u) * sc[q * S:(q + 1) * S]
        show("+ one level per tile and step", plus(Zt)); W2 = E.copy(); W2[:ne] = -np.linalg.solve(Ch, Kh); show("+ both", plus(np.c_[W2, Zt]))
    sys.exit()

if "draws" in sys.argv:                                                              # theory/29: independent draws from centres with random weights, by primal-dual steps; iterations of conjugate gradients in each step
    def pd(w, z, s_, lam, tol, hot=10.):
        its = []; rat = []
        for it in range(1, 80):
            U = slack(*z); rp = [i - j for i, j in zip(U, s_)]; g = back(*lam); rd = (cin - g[0], -g[1], ck - g[2]); W = [i / j for i, j in zip(lam, s_)]; Yr = Year(*W); mu = min(hot, max(1., max(np.abs(i / j).max() for i, j in zip(rp, s_))))
            def direc(tc): h = back(*(t_ / j - i * q for t_, j, i, q in zip(tc, s_, W, rp))); dz = Yr.solve(tuple(i - j for i, j in zip(h, rd)), float(opt('tol', '1e-1'))); its.append(Yr.its[2:]); TOT.append(Yr.tot); ds = [i + j for i, j in zip(lin(*dz), rp)]; return dz, ds, [(t_ - i * j) / q for t_, i, j, q in zip(tc, lam, ds, s_)]
            lng = lambda v, dv: min(1., .95 / max(1e-9, max((-i / j).max() for i, j in zip(dv, v)))); tc = [mu * g_ - i * j for g_, i, j in zip(w, s_, lam)]
            D = direc(tc); ap, ad = lng(s_, D[1]), lng(lam, D[2]); cor = [np.clip((i + di) * (j + dj) - mu * g_, -.9 * mu * np.maximum(g_, .1), 3 * mu * np.maximum(g_, .1)) for i, di, j, dj, g_ in zip(s_, D[1], lam, D[2], w)]; D2 = D if 'plainstep' in sys.argv else direc([i - j for i, j in zip(tc, cor)]); b1, b2 = lng(s_, D2[1]), lng(lam, D2[2])
            if b1 + b2 > ap + ad: D, ap, ad = D2, b1, b2
            z = tuple(i + ap * j for i, j in zip(z, D[0])); s_ = [i + ap * j for i, j in zip(s_, D[1])]; lam = [i + ad * j for i, j in zip(lam, D[2])]; V = slack(*z)
            if min(v.min() for v in V) > 0 and max(np.abs(i / j - 1).max() for i, j in zip(V, s_)) < .01 and max((np.abs(i * j - g_) / np.maximum(g_, .1)).max() for i, j, g_ in zip(s_, lam, w)) < tol: return z, V, lam, it, its
        return z, V, lam, 999, its
    TOT = []; z = (x, e, c); U = slack(*z); lam = [1 / u for u in U]; w = [np.ones_like(u) for u in U]; iv, ip_, tr = [], [], []; t0 = time.time()
    for p_ in range(8):                                                                    # the averages start afresh after three passes: the geometric mean damps the first ones but makes the weights 7 % too small, and the excess cost with them
        PE = float(opt('e', '0')); mt = [np.maximum(i, 1e-9)**PE / u**2 for i, u in zip(w, U)]; Yr = Year(*mt); new = [0 * u for u in U]
        for j in range(6): dz = Yr.solve(back(*(rng.normal(size=u.shape) * u for u in [j**.5 for j in mt])), 1e-5); ip_.append(Yr.its[2:]); new = [i + v**2 * u / 6 for i, v, u in zip(new, lin(*dz), mt)]
        new = [np.maximum(i, 1e-3) for i in new]; w = new if p_ == 0 else [(i * j)**.5 for i, j in zip(w, new)] if p_ < 3 else [i + (j - i) / (p_ - 2) for i, j in zip(w, new)]; z, U, lam, n_, it_ = pd(w, z, U, lam, .3); tr.append(n_); iv += it_
    print(f"   volumetric centre: steps {tr}, weights sum {sum(i.sum() for i in w):.0f} of {T * nin + T * S + d}; {time.time() - t0:.0f} s", flush=True); sh_ = [np.minimum(1, 2 * i) for i in w]; st_, itd, co = [], [], []; TOT.clear()
    for i in range(R): g_ = [np.maximum(rng.gamma(j) * q / j, 1e-6) for j, q in zip(sh_, w)]; q1 = pd(g_, z, U, lam, .1); st_.append(q1[3]); itd += q1[4]; co.append(((cin * q1[0][0]).sum() + ck @ q1[0][2] + const) / bd * 24 / 1e6)
    print(f"   {R} draws: steps {np.mean(st_):.1f}, most {max(st_)}; iterations per draw {sum(TOT) / R:.0f}, per solve {np.mean(TOT):.0f}; cost of the draws {np.mean(co):.1f} +- {np.std(co) / R**.5:.1f}, volumetric centre {((cin * z[0]).sum() + ck @ z[2] + const) / bd * 24 / 1e6:.1f}; {time.time() - t0:.0f} s", flush=True)
U = slack(x, e, c); tt = [draw(rng.normal(size=u.shape)) for u in U]; q = (1 - a * a)**.5; its, acc, cost = [], [], []; t0 = time.time()
for it in range(R):
    tt = [draw(-a * score(v) + q * rng.normal(size=v.shape)) for v in tt]; rho = [v / u for v, u in zip(tt, U)]; Yr = Year(*(k * r**2 for r in rho)); g = back(*(k * r * (1 - r * u) for r, u in zip(rho, U))); g = (g[0] - cin, g[1], g[2] - ck); n_ = back(*(k**.5 * r * rng.normal(size=r.shape) for r in rho))
    dz = Yr.solve(tuple((1 + a) * i + q * j for i, j in zip(g, n_))); its.append(Yr.its); new = [i + j for i, j in zip((x, e, c), dz)]; V = slack(*new); ok = min(v.min() for v in V) > 0
    if ok: ok = np.log(rng.random()) < sum(np.log(-np.expm1(-2 * k * r * v)).sum() - np.log(-np.expm1(-2 * k * r * u)).sum() for r, v, u in zip(rho, V, U))
    acc.append(ok)
    if ok: x, e, c = new; U = V
    tt = [np.maximum(r * u, 1e-9) for r, u in zip(rho, U)]; dn = U[1][0].min(0), U[1][1].min(0); e = e - dn[0] + (dn[0] + dn[1]) * rng.random(S); U = slack(x, e, c); cost.append(((cin * x).sum() + ck @ c + const) / bd * 24 / 1e6)
its = np.array(its); acc = np.array(acc); q = np.array_split(np.arange(R), 4); print("   quarters of the run: iterations to 0.1 " + ", ".join(f"{np.median(its[i, 1]):.0f}" for i in q) + "; accepted " + ", ".join(f"{acc[i].mean():.2f}" for i in q)); its = its[R // 3:]; print(f"   {(time.time() - t0) / R:.2f} s per round, accepted {np.mean(acc):.2f}; iterations to an error of 1 and 0.1 in the energy norm, to 1e-4 and 1e-6 relative: median {np.median(its, 0)}, largest {its.max(0)}; cost {np.mean(cost[R // 2:]):.2f} MEUR")
