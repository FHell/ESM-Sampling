"""Long capacity steps at two temperatures against a law known by quadrature (theory/27): one node, T hours with loads L, two units with capacities kappa_1 (base) and kappa_2 (peak), shortage at 3000 EUR/MWh; no stores.
Law of the capacities: exp(-r (beta capital - log Z)), Z = product over the hours of a two-dimensional integral. Per capacity step: the dispatch is dragged along by damped rounds, then RELAX exact rounds give the prices; splitting BAOAB in the capacities. Widths: (spread / spread of the force)^(1/2); 'spread': the spread itself (heats the chain).
  python -I theory/scripts/check_long_steps.py R EPS [relax=3] [T=48] [chains=64] [steps=3000] [gamma=1] [dense] [spread] [k=20] [A=.8]     seconds to a minute
"""
import sys, time
import numpy as np
from scipy.special import ndtr, ndtri
o_ = lambda nm, v: type(v)(([float(w[len(nm) + 1:]) for w in sys.argv if w.startswith(nm + "=")] + [v])[0])
r, eps = float(sys.argv[1]), float(sys.argv[2]); relax, T, C, M, gam, k, a = o_("relax", 3), o_("T", 48), o_("chains", 64), o_("steps", 3000), o_("gamma", 1.), o_("k", 20.), o_("A", .8); q = (1 - a * a)**.5
rng = np.random.default_rng(1); t = np.arange(T); L = 1000 * (1 + .25 * np.cos(2 * np.pi * t / 24) + .15 * np.random.default_rng(5).normal(size=T)); bd = 24 * 4e-5; co = bd * np.array([10., 90.]); sh = bd * 3000.; ck = bd * np.array([250e3, 45e3]) / 365 / 24 * T; lo, hi = np.array([10., 10.]), np.array([3000., 3000.])
def logz(K1, K2):                                                               # log of the integral over p1 in [0, K1], p2 in [0, min(K2, L - p1)]; the second integral in closed form, the first by Gauss points on pieces, all in logarithms
    y, w = np.polynomial.legendre.leggauss(24); y, w = (y + 1) / 2, w / 2; out = np.zeros_like(K1); e = sh - co[1]
    for l in L:
        top = np.minimum(K1, l); mid = np.clip(l - K2, 0, top); E = []
        for a_, b_ in ((np.zeros_like(top), mid), (mid, top)):                     # split at the kink; the integrand is an exponential on each side, so pieces that shrink towards both ends
            for f0, f1 in zip(CUT[:-1], CUT[1:]): h = ((b_ - a_) * (f1 - f0)).clip(1e-300); p = (a_ + (b_ - a_) * f0)[..., None] + h[..., None] * y; m2 = np.minimum(K2[..., None], l - p).clip(1e-300); E.append((sh - co[0]) * p - sh * l + e * m2 + np.log(-np.expm1(-e * m2) / e) + np.log(h)[..., None] + np.log(w))
        E = np.concatenate(E, -1); mx = E.max(-1); out += mx + np.log(np.exp(E - mx[..., None]).sum(-1))
    return out
CUT = np.r_[0, 1e-4, 1e-3, .01, .04, .15, .5, .85, .96, .99, 1 - 1e-3, 1 - 1e-4, 1]
g1 = np.linspace(lo[0], hi[0], 500); g2 = np.linspace(lo[1], hi[1], 500); G1, G2 = np.meshgrid(g1, g2, indexing="ij"); lp = -r * (ck[0] * G1 + ck[1] * G2 - logz(G1, G2)); lp -= lp.max(); P = np.exp(lp); P /= P.sum(); ex = lambda f: (P * f).sum()
mu = np.array([ex(G1), ex(G2)]); sd = np.array([ex((G1 - mu[0])**2), ex((G2 - mu[1])**2)])**.5; cr = ex((G1 - mu[0]) * (G2 - mu[1])) / sd.prod(); mt, st = ex(G1 + G2), ex((G1 + G2 - mu.sum())**2)**.5
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
score, draw = noise(k)
B = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [-1, -1.]]); c = np.array([co[0] - sh, co[1] - sh]); big = 20 * 160 * bd                  # distances u = B p + b0; b0 = (0, 0, K1, K2, L)
kap = np.clip(mu + sd * rng.normal(size=(C, 2)), 1.2 * lo, hi * .95); p1 = np.minimum(kap[:, :1], L) * .5; p2 = np.minimum(kap[:, 1:], L - p1) * .5; x = np.stack([p1, p2], -1)
def b_(kap): b = np.zeros((C, T, 5)); b[..., 2] = kap[:, :1]; b[..., 3] = kap[:, 1:]; b[..., 4] = L; return b
u = x @ B.T + b_(kap); tt = draw(rng.normal(size=u.shape)); acc = []; used = 0
def turn(rem=None):
    global x, u, tt, kap
    tt = draw(-a * score(tt) + q * rng.normal(size=u.shape)); rho = tt / u; W = k * rho**2; Q = np.einsum("cta,ai,aj->ctij", W, B, B); g = (k * rho * (1 - rho * u)) @ B - c; Lc = np.linalg.cholesky(Q); sol = lambda v: np.linalg.solve(Q, v[..., None])[..., 0]; nu = q * np.linalg.solve(np.swapaxes(Lc, -1, -2), rng.normal(size=x.shape)[..., None])[..., 0]; dx = sol(g)
    if rem is None:
        lam = np.clip(k * rho * (1 - rho * (u + dx @ B.T)), -big, sh + big); y = x + (1 + a) * dx + nu; v = y @ B.T + b_(kap); ok = v.min((1, 2)) > 0; vs = v.clip(1e-300); ok &= np.log(rng.random(C)) < (np.log(-np.expm1(-2 * k * rho * vs)) - np.log(-np.expm1(-2 * k * rho * u))).sum((1, 2)); acc.append(ok.mean()); x = np.where(ok[:, None, None], y, x); u = x @ B.T + b_(kap); sc = lam[..., 2:4].sum(1); f = None
    else:
        da = dx @ B.T; fc = np.minimum(1, .7 / np.maximum(1e-9, (-da / u).max((1, 2)))); bk = b_(rem) - b_(0 * rem); fo = sol(-(W * bk) @ B); df = fo @ B.T + bk; f = np.where(df < 0, (.7 * u + da) / np.maximum(-df, 1e-300), 9.).min((1, 2)); f = np.where(fc == 1, np.minimum(1, f), 0.)
        way = fc[:, None, None] * dx + f[:, None, None] * fo; kap = kap + f[:, None] * rem; y = x + way + nu; v = y @ B.T + b_(kap); bad = v.min((1, 2)) <= 0; x = np.where(bad[:, None, None], x + way, y); u = x @ B.T + b_(kap); sc = None
    u = np.maximum(u, 1e-9); tt = np.clip(rho * u, 1e-9, 1 + 9 / k**.5); return sc, f
def force(step):
    global used, tt
    rem = step.copy(); full = np.zeros(C, int); n = 0
    while full.min() < 2 and n < 300: _, f = turn(rem); rem = rem * (1 - f)[:, None]; full = np.where(f == 1, full + 1, 0); n += 1
    used += n; return r * (np.mean([turn()[0] for _ in range(relax)], 0) - ck)
U1, U2 = np.gradient(lp, g1, g2); fs = np.array([ex(U1**2), ex(U2**2)])**.5; wd = sd if 'spread' in sys.argv else (sd / fs)**.5; Sg = np.diag(wd) if "dense" not in sys.argv else np.linalg.cholesky(np.array([[sd[0]**2, cr * sd.prod()], [cr * sd.prod(), sd[1]**2]])); p = rng.normal(size=(C, 2)); g = force(np.zeros((C, 2))); KP, VV, FF = [], [], []; o = np.exp(-gam * eps); t0 = time.time()
for it in range(M):
    p = p + eps / 2 * g @ Sg; n1 = kap + eps / 2 * p @ Sg.T; p = o * p + (1 - o * o)**.5 * rng.normal(size=p.shape); n1 = n1 + eps / 2 * p @ Sg.T
    for lim, sgn in ((lo, 1), (hi, -1)): out = sgn * (n1 - lim) < 0; n1 = np.where(out, 2 * lim - n1, n1); p = np.where(out, -p, p)
    g = force(np.clip(n1, 1.0001 * lo, .9999 * hi) - kap); p = p + eps / 2 * g @ Sg
    KP.append(kap.copy()); VV.append((p**2).mean(0)); FF.append(np.abs(g @ Sg).max())
KP = np.array(KP)[M // 5:]; n = len(KP); X = np.concatenate([KP, KP.sum(-1, keepdims=True)], -1); m = X.mean((0, 1)); e = X.mean(0).std(0, ddof=1) / C**.5; s = X.std((0, 1)); s2 = ((X - m)**2).mean(0); es = s2.std(0, ddof=1) / C**.5 / 2 / s; ta = X.mean(0).var(0, ddof=1) * n / X.var((0, 1)); E = np.r_[mu, mt]; Es = np.r_[sd, st]
print('   widths', wd.round(1), 'spreads', sd.round(1)); print(f"r {r:g} eps {eps:g} relax {relax} T {T} {'dense' if 'dense' in sys.argv else 'diagonal'}: accepted {np.mean(acc):.2f}, rounds per step {used / M + relax:.1f} (slowest of {C} chains), {time.time() - t0:.0f} s; mean squared velocity (1 if right) {np.mean(VV[M // 5:], 0).round(3)}, largest force {max(FF):.1f}")
for i, nm in enumerate(("base", "peak", "sum")): print(f"   {nm}: mean {m[i]:7.1f} +- {e[i]:.1f}, exact {E[i]:7.1f} (off by {(m[i] - E[i]) / Es[i]:+.3f} spreads); spread {s[i]:6.1f} +- {es[i]:.1f}, exact {Es[i]:6.1f}; tau {ta[i]:.1f} steps")
