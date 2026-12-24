"""Independent draws for a store that cannot charge and release at once (theory/29 par. 29.10). One store, T steps, one gas unit, dump; everything exact by a transfer matrix on the level.

Law of the target form: levels E_0..E_T in [0, Em], d_t = E_{t+1} - E_t in [-P, P], gas g_t >= 0, dump v_t = g_t + s_t - max(d/eta, eta d) >= 0, density exp(-cg g - cv v): linear limits (one per sign of d), linear cost and a
factor exp(a|d|), a = cv (1/eta - eta)/2. Starts compared with the exact means, in spreads:
  project    draws of the form that can burn (charge c, release r), then the smaller of c and r set to 0
  walls i    from there i times: walls of the kink given the state (22, Prop. 18), then a draw of the flat law between these walls by a centre with random weights
  rounds     the exact rounds of 22 from the better start
  python -I theory/scripts/check_kink_draws.py T CHAINS CV [CG] [EM] [E=exponent] [ROUNDS] [WEIGHTS]     half a minute, with 300 rounds two
WEIGHTS: own (leverages of every chain, exact, 6 passes; default), own1 (one pass), sharedN (one set for all chains: mean over the chains of N random solves each, one pass)
"""
import sys, time
import numpy as np
from scipy.special import ndtr, ndtri
T, K = int(sys.argv[1]), int(sys.argv[2]); cv = float(sys.argv[3]); cg = float(sys.argv[4]) if len(sys.argv) > 4 else 20.; Em = float(sys.argv[5]) if len(sys.argv) > 5 else 20.
ex = float(sys.argv[6]) if len(sys.argv) > 6 else .5; NR = int(sys.argv[7]) if len(sys.argv) > 7 else 0; WAY = sys.argv[8] if len(sys.argv) > 8 else 'own'
P, eta = 1., .87; rng = np.random.default_rng(1); a = cv * (1 / eta - eta) / 2; b1 = cv * (1 / eta + eta) / 2; S = .8 * np.cos(2 * np.pi * np.arange(T) / T) + .6 * rng.normal(size=T)
phi = lambda d: np.maximum(d / eta, eta * d); tt_ = np.arange(T + 1); con = np.cos(2 * np.pi * (tt_ - T / 8) / T); con -= con.mean()

# exact: f_t(d) = int_{g > max(0, phi - s)} exp(-cg g - cv (g + s - phi)) dg
G = int(40 * Em) + 1; e = np.linspace(0, Em, G); D = e[None] - e[:, None]; band = np.abs(D) <= P + 1e-9; logf = lambda t: -cv * (S[t] - phi(D)) - (cg + cv) * np.maximum(phi(D) - S[t], 0)
F = []; f = np.ones(G)
wt = np.ones(G); wt[[0, -1]] = .5                                                                   # trapezoid
for t in range(T): L = np.where(band, np.exp(logf(t) - cv * 1.2), 0) * np.where(np.abs(np.abs(D) - P) < 1e-9, .5, 1.); F.append(L)
fw = [wt.copy()]
for t in range(T): v = (fw[-1] @ F[t]) * wt; fw.append(v / v.sum())
bw = np.ones(G); mE = np.zeros(T + 1); vE = np.zeros(T + 1); mE[T] = fw[T] @ e / fw[T].sum(); exact = {}
n_ex = 20000; pick = lambda W, r: np.minimum((np.cumsum(W, -1) < r[:, None] * W.sum(-1, keepdims=True)).sum(-1), G - 1); I = np.zeros((T + 1, n_ex), int); I[T] = pick(np.tile(fw[T], (n_ex, 1)), rng.random(n_ex))
for t in range(T - 1, -1, -1): W = fw[t][None] * F[t][:, I[t + 1]].T; I[t] = pick(W, rng.random(n_ex))     # exact draws, backwards
Ex = e[I].T; dx = np.diff(Ex); lo = np.maximum(0, phi(dx) - S); gx = lo + rng.exponential(size=dx.shape) / (cg + cv)
def stats(E, g): d = np.diff(E); c_ = cg * g + cv * (g + S - phi(d)); return np.c_[E @ con / T, E.mean(1), c_.sum(1), np.abs(d).sum(1), g.sum(1)]
names = ["contrast", "mean level", "total cost", "sum |d|", "gas"]; ref = stats(Ex, gx); mu, sd = ref.mean(0), ref.std(0)

# limits per step: rows on (d, z); level limits apart. Chains in parallel, the chain of levels by a tridiagonal factor
class Form:
    def __init__(s, burn):
        s.burn = burn
        if burn: s.R = np.array([[1., 1, 0], [-1, -1, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [-1 / eta, eta - 1 / eta, 1]]); s.B = np.tile(np.array([0, P, 0, P, 0, 0.]), (T, 1)); s.B[:, 5] = S; s.c = np.array([-cv / eta, cv * (eta - 1 / eta), cg + cv])
        else: s.R = np.array([[1., 0], [-1, 0], [0, 1], [-1 / eta, 1], [-eta, 1]]); s.B = np.tile(np.array([P, P, 0, 0, 0.]), (T, 1)); s.B[:, 3] = S; s.B[:, 4] = S; s.c = np.array([-b1, cg + cv])
def solve(H, h, ql, gl, want=False):
    """minimise 1/2 x M x - x r for M = sum_t (d_t, z_t) H_t (d_t, z_t)' + diag ql, r from h (K, T, 1 + q) and gl (K, T + 1); want: also the covariances of (d, z) and E"""
    Hzz = np.linalg.inv(H[..., 1:, 1:]); Kz = np.einsum("...ij,...j->...i", Hzz, H[..., 1:, 0]); s = H[..., 0, 0] - (H[..., 0, 1:] * Kz).sum(-1); rd = h[..., 0] - (Kz * h[..., 1:]).sum(-1)
    dg = ql.copy(); dg[:, :-1] += s; dg[:, 1:] += s; r = gl.copy(); r[:, :-1] -= rd; r[:, 1:] += rd; w = np.zeros_like(dg); y = r.copy(); w[:, 0] = dg[:, 0]
    for t in range(1, T + 1): m_ = s[:, t - 1] / w[:, t - 1]; w[:, t] = dg[:, t] - m_ * s[:, t - 1]; y[:, t] += m_ * y[:, t - 1]
    x = y / w
    for t in range(T - 1, -1, -1): x[:, t] += s[:, t] / w[:, t] * x[:, t + 1]
    d = np.diff(x); z = np.einsum("...ij,...j->...i", Hzz, h[..., 1:]) - Kz * d[..., None]
    if not want: return x, d, z, (s, w, Hzz, Kz)
    V = np.zeros_like(w); C = np.zeros_like(s); V[:, T] = 1 / w[:, T]
    for t in range(T - 1, -1, -1): l_ = s[:, t] / w[:, t]; C[:, t] = l_ * V[:, t + 1]; V[:, t] = 1 / w[:, t] + l_**2 * V[:, t + 1]
    vd = V[:, 1:] + V[:, :-1] - 2 * C; q = Kz.shape[-1]; Cv = np.zeros(H.shape); Cv[..., 0, 0] = vd; Cv[..., 0, 1:] = Cv[..., 1:, 0] = -Kz * vd[..., None]; Cv[..., 1:, 1:] = Hzz + Kz[..., :, None] * Kz[..., None, :] * vd[..., None, None]
    return V, Cv
class Chains:
    """state: E (K, T + 1), z (K, T, q); limits ul (K, T + 1, 2) and u (K, T, nr), walls as a further row sg d - w with mask on"""
    def __init__(s, form, E, z): s.F, s.E, s.z = form, E, z; s.sg = np.zeros((K, T)); s.w = np.full((K, T), -1e9)
    def rows(s): R = np.broadcast_to(s.F.R, (K, T) + s.F.R.shape); W = np.zeros((K, T, 1, R.shape[-1])); W[..., 0, 0] = s.sg; return np.concatenate([R, W], 2)
    def dist(s, E, z): v = np.concatenate([np.diff(E)[..., None], z], -1); return np.concatenate([E[..., None], Em - E[..., None]], -1), np.concatenate([v @ s.F.R.T + s.F.B, (s.sg * v[..., 0] - s.w)[..., None]], -1)
    def on(s): m = np.ones((K, T, s.F.R.shape[0] + 1)); m[..., -1] = s.sg != 0; return m
    def lever(s, w, wl, ul, u, passes):
        R = s.rows(); on = s.on()
        for i in range(passes):
            q = on * w**ex / u**2; ql = wl**ex / ul**2; H = np.einsum("...i,...ij,...ik->...jk", q, R, R); V, C = solve(H, np.zeros((K, T, R.shape[-1])), ql.sum(-1), np.zeros((K, T + 1)), True)
            nw = q * np.einsum("...ij,...jk,...ik->...i", R, C, R); nl = ql * V[..., None]; w, wl = (np.maximum(w * nw, 1e-14))**.5, (np.maximum(wl * nl, 1e-14))**.5; w = np.where(on > 0, w, 1e-9)
        return w, wl
    def centre(s, w, wl, tol=.1, most=80):
        E, z = s.E.copy(), s.z.copy(); R = s.rows(); on = s.on(); ul, u = s.dist(E, z); la, ll = s.la, s.ll; c0 = np.broadcast_to(s.F.c, (K, T, len(s.F.c))); steps = np.zeros(K); done = np.zeros(K, bool)
        for it in range(most):
            W = on * la / u; Wl = ll / ul; H = np.einsum("...i,...ij,...ik->...jk", W, R, R); g = np.einsum("...i,...ij->...j", on * w / u, R) - c0; dE, dd, dz, _ = solve(H, g, Wl.sum(-1), wl[..., 0] / ul[..., 0] - wl[..., 1] / ul[..., 1])
            v = np.concatenate([dd[..., None], dz], -1); du = np.einsum("...ij,...j->...i", R, v); dul = np.stack([dE, -dE], -1); dl = (w - la * u - la * du) / u * on; dll = (wl - ll * ul - ll * dul) / ul
            lng = lambda x, dx_, y, dy: np.minimum(1., .95 / np.maximum(1e-9, np.maximum((-dx_ / x).reshape(K, -1).max(1), (-dy / y).reshape(K, -1).max(1)))); hp = np.where(done, 0, lng(u, du * on, ul, dul)); hd = np.where(done, 0, lng(la, dl, ll, dll)); steps += ~done
            x1 = lambda h, n_: h.reshape((K,) + (1,) * n_); E = E + x1(hp, 1) * dE; z = z + x1(hp, 2) * dz; la = la + x1(hd, 2) * dl; ll = ll + x1(hd, 2) * dll; ul, u = s.dist(E, z)
            err = np.maximum((on * np.abs(u * la - w) / np.maximum(w, .1)).reshape(K, -1).max(1), (np.abs(ul * ll - wl) / np.maximum(wl, .1)).reshape(K, -1).max(1)); done |= (err < tol) & (hp > .5) & (hd > .5)
            if done.all(): break
        s.E, s.z, s.la, s.ll = E, z, la, ll; s.steps = steps; s.bad = (~done).sum()
    def draw(s, passes=6, lo=1e-6):
        """leverages at the present centre (exponent ex), centre with them, random weights with their mean and shape min(1, 2w), centre with those"""
        for j in range(passes):
            ul, u = s.dist(s.E, s.z); s.wt, s.wlt = s.lever(s.wt, s.wlt, ul, u, 3); s.centre(s.wt, s.wlt)
        s.cE, s.cz = s.E.copy(), s.z.copy(); gam = lambda w: np.maximum(rng.gamma(np.minimum(1, 2 * w)) * np.maximum(w, .5), lo); s.centre(gam(s.wt), gam(s.wlt))
def start(form, E, z): c = Chains(form, E, z); ul, u = c.dist(E, z); c.wt, c.wlt = np.ones(u.shape) * .5, np.ones(ul.shape) * .5; c.la, c.ll = c.wt / u, c.wlt / ul; c.centre(c.wt, c.wlt); return c
def show(lab, E, g, extra=""): X = stats(E, g); print(f"  {lab:34s} " + "  ".join(f"{(X[:, i].mean() - mu[i]) / sd[i]:6.2f} ({X[:, i].std() / sd[i]:4.2f})" for i in range(len(names))) + "  " + extra, flush=True)

d_ = np.diff(ref[:1]) if False else dx; print(f"T {T}, {K} chains, dump {cv:g}, gas {cg:g}, a = {a:.2f} per unit of power, exponent {ex}; a|d| mean {a * np.abs(dx).mean():.2f}; exact relaxation from draws")
print("  offset in spreads (spread / exact); one error of an offset " + f"{K**-.5:.2f};  " + ", ".join(names)); t0 = time.time()
E0 = np.full((K, T + 1), Em / 2); zb = np.zeros((K, T, 2)); zb[..., 0] = .3 * P; zb[..., 1] = np.maximum(0, .3 * P * (1 / eta - eta) - S) + .3
B = start(Form(True), E0, zb); B.draw(); show("centre of the burning form", B.cE[:1].repeat(2, 0), np.maximum(np.maximum(0, phi(np.diff(B.cE[:1])) - S), B.cz[:1, :, 1]).repeat(2, 0))
E, r, g = B.E.copy(), B.z[..., 0], B.z[..., 1]; burnt = np.minimum(r, np.diff(E) + r); show("project", E, g, f"burnt per step {burnt.mean():.3f}, steps {B.steps.mean():.1f}, not reached {B.bad}")
def walls(c):                                                                                       # Prop. 18
    d = np.diff(c.E); v = np.log(rng.random(d.shape)) + a * np.abs(d); c.sg = np.where(v > 0, np.sign(d), 0.); c.w = np.where(v > 0, v / a, -1e9)
g = np.maximum(g, np.maximum(0, phi(np.diff(E)) - S) + 1e-9); C = Chains(Form(False), E.copy(), g[..., None].copy()); X0 = (E.copy(), g[..., None].copy())
cw, cwl = np.full((T, C.F.R.shape[0] + 1), .4), np.full((T + 1, 2), .2); tot = 0
def shared(c, w, wl, N):                                                                            # mean leverages of all chains from N random solves each at their centres; a wall has the mean over the chains that have one there
    ul, u = c.dist(c.E, c.z); R = c.rows(); on = c.on(); q = on * w**ex / u**2; ql = wl**ex / ul**2; H = np.einsum("...i,...ij,...ik->...jk", q, R, R); n1 = np.zeros_like(cw); n2 = np.zeros_like(cwl)
    for j in range(N):
        x, d, z, _ = solve(H, np.einsum("...i,...ij->...j", q**.5 * rng.normal(size=u.shape), R), ql.sum(-1), (ql**.5 * rng.normal(size=ul.shape) * [1, -1]).sum(-1)); v = np.concatenate([d[..., None], z], -1)
        n1 += (q * np.einsum("...ij,...j->...i", R, v)**2).sum(0) / np.maximum(on.sum(0), 1) / N; n2 += (ql * x[..., None]**2).mean(0) / N
    return np.where(on.sum(0) > 0, n1, .4), n2
for i in range(1, (33 if WAY.startswith("shared") else 9)):
    walls(C); ul, u = C.dist(C.E, C.z); on = C.on()
    if WAY.startswith("shared"):
        C.wt, C.wlt = np.where(on > 0, cw, 1e-9), np.broadcast_to(cwl, ul.shape) + 0; C.la, C.ll = C.wt / u, C.wlt / ul; C.centre(C.wt, C.wlt); st = C.steps.mean(); n1, n2 = shared(C, C.wt, C.wlt, int(WAY[6:])); f_ = 1. if i < 9 else 3 / (i - 5)
        cw, cwl = np.maximum(cw * (1 - f_) + f_ * n1, 1e-7), np.maximum(cwl * (1 - f_) + f_ * n2, 1e-7); gam = lambda w: np.maximum(rng.gamma(np.minimum(1, 2 * w)) * np.maximum(w, .5), 1e-6); C.centre(gam(np.where(on > 0, cw, 1e-9)), gam(np.broadcast_to(cwl, ul.shape))); tot += st + C.steps.mean()
    else: C.wt, C.wlt = np.full(u.shape, .4), np.full(ul.shape, .2); C.la, C.ll = C.wt / u, C.wlt / ul; C.centre(C.wt, C.wlt); C.draw(6 if WAY == "own" else 1)
    if i in (1, 2, 4, 8, 16, 32): show(f"walls {i}", C.E, C.z[..., 0], f"with a wall {(C.sg != 0).mean():.2f}, steps {C.steps.mean():.1f}, not reached {C.bad}" + (f"; steps in all {tot:.0f}, sum of the weights {cw.sum() + cwl.sum() - cw[:, -1].sum() + (on[..., -1] * cw[:, -1]).sum(1).mean():.0f} of {2 * T + 1}" if tot else ""))
print(f"  {time.time() - t0:.0f} s")
if NR:                                                                                              # exact rounds of 22 with walls, k and alpha as on the real system
    k, al = 30., .85; y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 20001); t = np.exp(y); de = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); cu = np.r_[0, np.cumsum((de[1:] + de[:-1]) / 2)]; cu /= cu[-1]; keep = np.r_[True, np.diff(cu) > 1e-17]
    dr = lambda z: np.exp(np.interp(ndtr(z), cu[keep], y[keep])); sc = lambda t: ndtri(np.clip(np.interp(np.log(np.maximum(t, 1e-300)), y[keep], cu[keep]), 1e-15, 1 - 1e-15)); lw = lambda t: np.log(-np.expm1(-2 * k * np.maximum(t, 1e-300)))
    for lab, (E1, z1) in (("project", X0), ("walls 8", (C.E.copy(), C.z.copy()))):
        c = Chains(Form(False), E1.copy(), z1.copy()); n1 = rng.normal(size=(K, T, c.F.R.shape[0] + 1)); n2 = rng.normal(size=(K, T + 1, 2)); acc = []
        for it in range(1, NR + 1):
            n1[..., -1] = rng.normal(size=(K, T)); walls(c); on = c.on(); R = c.rows(); ul, u = c.dist(c.E, c.z); t1, t2 = dr(n1), dr(n2); rh, rl = on * t1 / u, t2 / ul; H = k * np.einsum("...i,...ij,...ik->...jk", rh**2, R, R)
            h = np.einsum("...i,...ij->...j", k * rh * (1 - t1), R) - c.F.c; gl = k * rl * (1 - t2); no = np.einsum("...i,...ij->...j", k**.5 * rh * rng.normal(size=u.shape), R); nl = k**.5 * rl * rng.normal(size=ul.shape); q = (1 - al**2)**.5
            dE, dd, dz, _ = solve(H, (1 + al) * h + q * no, k * (rl**2).sum(-1), (1 + al) * (gl[..., 0] - gl[..., 1]) + q * (nl[..., 0] - nl[..., 1])); E2, z2 = c.E + dE, c.z + dz; vl, v = c.dist(E2, z2)
            ok = ((v > 0) | (on == 0)).reshape(K, -1).all(1) & (vl > 0).reshape(K, -1).all(1); lr = (on * (lw(rh * v) - lw(rh * u))).reshape(K, -1).sum(1) + (lw(rl * vl) - lw(rl * ul)).reshape(K, -1).sum(1); ok &= np.log(rng.random(K)) < np.where(ok, lr, 0); acc.append(ok.mean())
            c.E[ok], c.z[ok] = E2[ok], z2[ok]; ul, u = c.dist(c.E, c.z); n1 = -al * sc(np.maximum(rh * u, 1e-9)) + q * rng.normal(size=u.shape); n2 = -al * sc(rl * ul) + q * rng.normal(size=ul.shape)
            if it in (1, 3, 10, 30, 100, 300, 1000): show(f"{lab}, {it} rounds", c.E, c.z[..., 0], f"accepted {np.mean(acc):.2f}")
    print(f"  {time.time() - t0:.0f} s")
