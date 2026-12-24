"""Rounds with a Gaussian second step (theory/22) on a small grid over time, with voltage law and stores. Flat density, given capacities, cyclic time.

Per step and node: angle, gas, dump; shed = load - wind - gas + dump - discharge - inflow >= 0; lines |b (th_i - th_j)| <= F; every fourth node a store with |discharge| <= P and 0 <= level <= E P.
Draws: factor of the year plus refinement by conjugate gradients in product form; damped warm-up. thin=Z kw=K: level walls that the other auxiliary variables imply by Z standard deviations get no variable (theory/26), K their k.
Between rounds, per store: one shift of the whole level; with seg also T/4 exact shifts of random level segments, balanced by gas or dump at the store's own node (chosen at random, not from the state).
  python -I theory/scripts/check_gauss_network.py M T E K ROUNDS A [seg|shift|none] [SEED] [scarce] [thin=Z kw=K] [left | right]     left, right: start at the centre of a tilted cost (stores full or empty, gas moved to one side), report the arrival; grid M x M; A over-relaxation; scarce: gas capacity near the residual load
"""
import sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ndtr, ndtri

m, T, Eh, k, R, a = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); seg = 0 if "none" in sys.argv else 1 if "shift" in sys.argv else 1 + int(sys.argv[2]) // 4; seed = int(sys.argv[8]) if len(sys.argv) > 8 else 1
g0 = np.random.default_rng(5); rng = np.random.default_rng(seed); N = m * m; idx = np.arange(N).reshape(m, m)

def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
kw = ([float(v[3:]) for v in sys.argv if v.startswith("kw=")] + [k])[0]; thin = ([float(v[5:]) for v in sys.argv if v.startswith("thin=")] + [0.])[0]; (s1, d1), (s2, d2) = noise(k), noise(kw)   # kw: k of the level walls; thin=z: walls implied by z standard deviations get no variable
def tau(X, B=16): q = len(X) // B; X = X[:q * B]; return q * X.reshape(B, q, -1).mean(1).var(0) / X.var(0)

Ed = np.r_[np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()], np.c_[idx[:-1].ravel(), idx[1:].ravel()]]; l = len(Ed); b = 10**g0.uniform(2.5, 3.5, l); st = np.sort(g0.permutation(N)[:max(2, N // 4)]); S = len(st)
load0 = 10**g0.uniform(2, 3.3, N); t = np.arange(T); load = load0[None] * (1 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .1 * g0.normal(size=(T, N))); wcap = 1.3 * load0 * 10**g0.uniform(-.7, .5, N); wind = wcap[None] * np.clip(.45 + .15 * np.cos(2 * np.pi * t / T)[:, None] + .35 * np.repeat(g0.normal(size=(T, 1)), N, 1) + .15 * g0.normal(size=(T, N)), 0, 1)
F = .5 * np.median(load0) * 10**g0.uniform(-.3, .7, l); G = load0 * (.35 if "scarce" in sys.argv else 1.2) * 10**g0.uniform(-.1, .1, N); P = .25 * load0[st]; Em = Eh * P; bd = 24 * 4e-5 * ([float(v[5:]) for v in sys.argv if v.startswith("cold=")] + [1.])[0]
Bi = sp.csr_matrix((np.r_[np.ones(l), -np.ones(l)], (np.tile(np.arange(l), 2), np.r_[Ed[:, 0], Ed[:, 1]])), (l, N))[:, 1:]; Fl = sp.diags(b) @ Bi; Inc = sp.csr_matrix((np.r_[-np.ones(l), np.ones(l)], (np.r_[Ed[:, 0], Ed[:, 1]], np.tile(np.arange(l), 2))), (N, l)); In = Inc @ Fl      # inflow from angles
nin = N - 1 + 2 * N; I = sp.identity(N); O = sp.csr_matrix((N, N - 1)); Z = sp.csr_matrix((N, N)); Zl = sp.csr_matrix((l, 2 * N))
one = sp.vstack([sp.hstack([Fl, Zl]), sp.hstack([-Fl, Zl]), sp.hstack([O, I, Z]), sp.hstack([O, -I, Z]), sp.hstack([O, Z, I]), sp.hstack([-In, -I, I])]).tocsr(); r1 = one.shape[0]
Q = sp.csr_matrix((np.ones(S), (st, np.arange(S))), (N, S)); Up = sp.csr_matrix((np.ones(T), (t, (t + 1) % T)), (T, T)); Dt = sp.identity(T) - Up                               # discharge = e_t - e_{t+1}
Ae = sp.kron(Dt, sp.vstack([sp.csr_matrix((r1 - N, S)), -Q])); Ie = sp.identity(T * S); Dd = sp.kron(Dt, sp.identity(S))
A = sp.vstack([sp.hstack([sp.kron(sp.identity(T), one), Ae]), sp.hstack([sp.csr_matrix((4 * T * S, T * nin)), sp.vstack([Ie, -Ie, Dd, -Dd])])]).tocsr(); At = A.T.tocsr(); n = A.shape[1]
a0 = np.r_[np.concatenate([np.r_[F, F, np.zeros(N), G, np.zeros(N), load[s] - wind[s]] for s in range(T)]), np.zeros(T * S), np.tile(Em, T), np.tile(P, 2 * T)]
cg, cw = g0.uniform(70, 160, N), 5.; shed = np.zeros(A.shape[0]); shed[:T * r1] = np.tile(np.r_[np.zeros(r1 - N), np.ones(N)], T); gd = np.tile(np.r_[np.zeros(N - 1), cg, np.full(N, cw)], T); c = bd * (np.r_[gd, np.zeros(T * S)] + 3000 * (At @ shed))
ig = lambda s, i: s * nin + N - 1 + i; iw = lambda s, i: s * nin + 2 * N - 1 + i; ie = T * nin
x = np.zeros(n); x[ie:] = np.tile(Em / 2, T); x[:ie] = np.concatenate([np.r_[np.zeros(N - 1), G / 2, np.maximum(wind[s] + G / 2 - load[s], 0) + 20] for s in range(T)])
side = np.where(np.arange(N) % m < m / 2, 1., -1.); tilt = ("left" in sys.argv) * 1. - ("right" in sys.argv); c0 = c - tilt * np.r_[np.tile(np.r_[np.zeros(N - 1), .3 * bd * cg * side, np.zeros(N)], T), np.tile(20 / Em, T)]
for it in range(400):
    u = A @ x + a0; g = c0 - At @ (1 / u); d = -sla.spsolve((At @ sp.diags(1 / u**2) @ A).tocsc(), g); dec = -g @ d; x = x + d / (1 + dec**.5)
    if dec < 1e-6: break
it0 = it + 1
half = np.where(t < T // 2, 1., -1.)
obs = np.array([c, np.r_[np.tile(np.r_[np.zeros(N - 1), np.ones(N), np.zeros(N)], T), np.zeros(T * S)], np.r_[np.tile(np.r_[np.zeros(N - 1), side, -side], T), np.zeros(T * S)], np.r_[np.zeros(ie), np.ones(T * S)], np.r_[np.zeros(ie), np.kron(half, np.ones(S))], np.r_[np.zeros(ie), np.kron(half, side[st])]]); names = ["cost", "gas", "left-right", "mean level", "half years", "half years x left-right"]

def segments(x, count):
    x = x.copy(); e = x[ie:].reshape(T, S)
    for j in range(S):
        i = st[j]
        for trial in range(count):
            L = int(T**rng.random()) if trial else T; s = rng.integers(T); w = np.arange(s, s + L) % T; lo, hi = -e[w, j].min(), Em[j] - e[w, j].max(); slope = 0.
            if L < T:                                                    # e on w moves by z: step s-1 discharges -z, step s+L-1 +z more
                for q, sg in ((s - 1) % T, -1.), ((s + L - 1) % T, 1.):
                    dq = e[q, j] - e[(q + 1) % T, j]; r = sorted(((-P[j] - dq) / sg, (P[j] - dq) / sg)); lo, hi = max(lo, r[0]), min(hi, r[1]); gas = rng.random() < .5; v = x[ig(q, i)] if gas else x[iw(q, i)]
                    if gas: r = sorted((v / sg, (v - G[i]) / sg)); slope += -sg * bd * cg[i]                        # gas falls by sg z
                    else: r = (-v, np.inf) if sg > 0 else (-np.inf, v); slope += sg * bd * cw                       # dump rises by sg z
                    lo, hi = max(lo, r[0]), min(hi, r[1])
                    if sg < 0: f1 = (ig(q, i) if gas else iw(q, i), 1. if gas else -1.)
                    else: f2 = (ig(q, i) if gas else iw(q, i), -1. if gas else 1.)
            y = slope * (hi - lo); v = rng.random(); z = lo + (hi - lo) * (v if abs(y) < 1e-9 else (-np.log1p(v * np.expm1(-y)) / y if y > 0 else 1 + np.log1p((1 - v) * np.expm1(y)) / -y))
            z = min(max(z, lo + 1e-12 * (hi - lo)), hi - 1e-12 * (hi - lo)); e[w, j] += z
            if L < T: x[f1[0]] += f1[1] * z; x[f2[0]] += f2[1] * z
    return x

i0 = T * r1; wall = np.zeros(len(a0), bool); wall[i0:i0 + 2 * T * S] = True; kv = np.where(wall, kw, k); score = lambda t: np.where(wall, s2(t), s1(t)); draw = lambda z: np.where(wall, d2(z), d1(z)); sq = np.array([0] + [i for h in (2**np.arange(int(np.log2(T)), -1, -1)) for i in range(h, T, 2 * h)]); assert sorted(sq) == list(range(T))
def moments(k):                                                                     # mean and deviation of 1/t, and of the estimate of a step made from its two power limits, as functions of the step
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 4001); q = np.exp(y); w = np.exp(-k * (1 - q)**2 / 2) * -np.expm1(-2 * k * q); w /= w.sum(); s = q > .15; q, w = q[s][::4], w[s][::4] / w[s][::4].sum(); i1 = w @ (1 / q); A0, A1 = np.meshgrid(q, q, indexing="ij"); W2 = np.outer(w, w); d = np.linspace(-.999, .999, 81); est, sd = [], []
    for v in d: a_, b_ = A0 / (1 - v), A1 / (1 + v); z = (a_**2 * (1 - 1 / a_) + b_**2 * (1 / b_ - 1)) / (a_**2 + b_**2); est.append((W2 * z).sum()); sd.append((W2 * (z - est[-1])**2).sum()**.5)
    return i1, (w @ (1 / q - i1)**2)**.5 / i1, d, np.array(est), np.array(sd) / np.gradient(np.array(est), d)
i1, rel, dg, eg, sg_ = (*moments(kw)[:2], *moments(k)[2:])
def needed(rho):                                                                    # which level walls get a variable? decided from rho only, wall after wall
    rl, ru, r0, r1_ = (rho[i0 + i * T * S:i0 + (i + 1) * T * S].reshape(T, S) for i in range(4)); w = r0**2 + r1_**2; step = (r0**2 * (P - 1 / r0) + r1_**2 * (1 / r1_ - P)) / w; step = np.interp(step / P, eg, dg); sd = np.interp(step, dg, sg_) * P; step = step * P      # estimate of e_{t+1} - e_t from its two power limits
    D = np.r_[np.zeros((1, S)), np.cumsum(step, 0)]; V = np.r_[np.zeros((1, S)), np.cumsum(sd**2, 0)]; need = np.zeros((2, T, S), bool); guess = np.array([1 / rl / i1, Em - 1 / ru / i1]); var = (rel / i1 / np.array([rl, ru]))**2; shift = rng.integers(T); tt_ = np.arange(T)[:, None]
    for q in (sq + shift) % T:
        ga = D[q] - D[:T]; va = np.abs(V[q] - V[:T]); gb = ga + np.where(tt_ <= q, -1, 1) * D[T]; vb = V[T] - va
        for f in (0, 1):
            ok = np.zeros(S, bool)
            for g, v in ((ga, va), (gb, vb)):
                est = guess + g; dist = est if f == 0 else Em - est; ok |= (need & (dist > thin * np.sqrt(var + v))).any((0, 1))
            need[f, q] = ~ok
    out = np.ones(len(rho), bool); out[wall] = need.reshape(-1); return out

def solve(rhs, lu, W):                                                              # factor, then conjugate gradients with the matrix in product form: a limit with u ~ 1e-8 has W ~ 1e16 and hides the small stiffness of a whole level from the factor
    z = lu.solve(rhs); r = rhs - At @ (W * (A @ z)); p = h = lu.solve(r); g = r @ h; its.append(0)
    while g > 1e-6 and its[-1] < 40: Ap = At @ (W * (A @ p)); al = g / (p @ Ap); z = z + al * p; r = r - al * Ap; h = lu.solve(r); g, g0_ = r @ h, g; p = h + g / g0_ * p; its[-1] += 1
    return z
its = []; used = []; quiet = 0; warm = 0; xs = x; u = A @ x + a0; tt = draw(rng.normal(size=len(a0))); X, acc = [], []; t0 = time.time()
for it in range(R):
    tt = draw(-a * score(tt) + (1 - a * a)**.5 * rng.normal(size=len(u))); rho = tt / u; on = needed(rho) if thin else np.ones(len(u), bool); used.append(on[wall].mean()); keep = tt; rho = np.where(on, rho, 0); W = kv * rho**2
    M = (At @ sp.diags(W) @ A).tocsc(); splu = lambda M: sla.splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True))
    try: lu = splu(M)
    except RuntimeError: lu = splu((M + 1e-13 * sp.diags(M.diagonal())).tocsc())                                    # singular by round-off: the refinement repairs the shift
    mean = (1 + a) * (At @ (kv * rho * (1 - rho * u)) - c); nu = (1 - a * a)**.5 * (At @ (W**.5 * rng.normal(size=len(u)))); y = x + solve(mean + nu, lu, W) if quiet > 4 else x; v = A @ y + a0
    if quiet <= 4:                                                                    # damped warm-up (theory/22 par. 22.5): shorten the way to the mean until five rounds running need no shortening
        d = solve(mean, lu, W); far = (-(A @ d) / u).max(); th = min(1., .9 / far) if far > 0 else 1.; y = x + th * d + solve(nu, lu, W); v = A @ y + a0; quiet = quiet + 1 if th == 1 else 0; warm = it + 1
    ur = rng.random(); ok = v.min() > 0 and (quiet <= 4 or np.log(ur) < np.log(-np.expm1(-2 * (kv * rho * v)[on])).sum() - np.log(-np.expm1(-2 * (kv * rho * u)[on])).sum()); acc.append(ok)
    if ok: x, u = y, v
    tt = np.where(on, np.clip(rho * u, 1e-9, 1 + 9 / k**.5), keep)
    if seg: x = segments(x, seg); u = A @ x + a0; assert u.min() > 0, u.min()
    X.append(obs @ x)
X0 = np.array(X); X = X0[R // 5:]; late = max(warm, R // 5); X = X0[late:]; ta = tau(X); first = obs @ xs
print(f"{N} nodes, {S} stores of {Eh:g} steps, T {T}, n {n}, limits {len(a0)}, k {k:g}, A {a}, {seg} level moves per store{', scarce' if 'scarce' in sys.argv else ''}: accepted {np.mean(acc[late:]):.2f}, {(time.time() - t0) / R * 1e3:.0f} ms per round, level walls with a variable {np.mean(used):.3f}, refinement steps {np.mean(its):.1f} (at most {max(its)}), warm-up {warm} rounds\n   " + "; ".join(f"{nm} tau {ti:.0f}, {xi.mean():.5g} +- {xi.std() * (ti / len(xi))**.5:.2g}" for nm, ti, xi in zip(names, ta, X.T)))
if tilt: print("   start, in standard deviations from the mean: " + ", ".join(f"{nm} {(f - xi.mean()) / xi.std():.0f}" for nm, f, xi in zip(names, first, X.T)) + "; rounds until within two: " + ", ".join(str(int(np.argmax(np.abs(X0[:, i] - X[:, i].mean()) < 2 * X[:, i].std())) + 1) for i in range(len(names))) + f"; accepted in the first 20 rounds {np.mean(acc[:20]):.2f}; Newton steps {it0}")
