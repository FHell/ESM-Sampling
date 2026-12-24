"""Two chains with equal random numbers, one store of size 1, T steps (year closed), levels e_t in [0, 1], cost c_t e_t, and the factor exp(a |e_t+1 - e_t|) of the form without burning, drawn as walls (theory/22, Prop. 18).
a = 0: the law is log-concave. Distances over the spread of the levels.
  python -I theory/scripts/check_coupled_kink.py       about a minute"""
import numpy as np
from scipy.special import ndtr, ndtri
rng = np.random.default_rng(1); LAST = []
def noise(k):
    y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 40001); t = np.exp(y); d = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; c = c / c[-1]; keep = np.r_[True, np.diff(c) > 1e-17]
    return (lambda t: ndtri(np.clip(np.interp(np.log(t), y[keep], c[keep]), 1e-15, 1 - 1e-15))), (lambda z: np.exp(np.interp(ndtr(z), c[keep], y[keep])))
def pair(T, a, k, al, force, C=32, R=600):
    score, draw = noise(k); q = (1 - al * al)**.5; I = np.eye(T); B = np.r_[I, -I]; D = np.roll(I, 1, 1) - I; b = np.r_[np.zeros(T), np.ones(T)]; c = force * np.random.default_rng(3).normal(size=T)
    x = rng.random((2, C, T)) * .9 + .05; u = x @ B.T + b; t = np.tile(draw(rng.normal(size=(C, 2 * T))), (2, 1, 1)); H, X, one, sg = [], [], 0, []; LAST.clear()
    for _ in range(R):
        z, xi, U = rng.normal(size=(C, 2 * T)), rng.normal(size=(C, 2 * T)), rng.random(C); ex, zw, xw = rng.exponential(size=(C, T)), rng.normal(size=(C, T)), rng.normal(size=(C, T))
        t = draw(-al * score(t) + q * z); rho = t / u; W = k * rho**2; d = x @ D.T; h = 0 * d
        if a > 0: w = ex / a; on = w < np.abs(d); tw = draw(zw)[None]; h = np.where(on, np.sign(d) * tw / w, 0.)                               # wall at the distance w from |d|, on the side of its sign
        P = np.einsum("pct,ti,tj->pcij", W, B, B) + np.einsum("pct,ti,tj->pcij", k * h**2, D, D); g = (k * rho * (1 - rho * u)) @ B - c + ((k * h * (1 - tw)) @ D if a > 0 else 0); n_ = (k**.5 * rho * xi) @ B + (k**.5 * h * xw) @ D
        y = x + np.linalg.solve(P, ((1 + al) * g + q * n_)[..., None])[..., 0]; v = y @ B.T + b; tv = tw + h * ((y - x) @ D.T) if a > 0 else np.ones_like(d); ok = (v.min(-1) > 0) & (np.where(h != 0, tv, 1).min(-1) > 0); vs = v.clip(1e-300); lw = lambda s: np.log(-np.expm1(-2 * k * s.clip(1e-300)))
        r_ = (lw(rho * vs) - lw(rho * u)).sum(-1) + (np.where(h != 0, lw(tv) - lw(tw * np.ones_like(d)), 0).sum(-1) if a > 0 else 0)
        ok &= np.log(U) < r_; x = np.where(ok[..., None], y, x); u = x @ B.T + b; t = np.clip(rho * u, 1e-9, 1 + 9 / k**.5); H.append(np.abs(x[0] - x[1])); X.append(x[0]); one += (ok[0] != ok[1]).mean() / R; d2 = x @ D.T; op = np.sign(d2[0]) != np.sign(d2[1]); sg.append(op.mean()); LAST.append((np.maximum(H[-1], np.roll(H[-1], -1, 1)), op)); LAST[:-20] = []
    H = np.array(H) / np.std(X[R // 2:], (0, 1)); f = lambda i: (H[max(0, i - 10):i]**2).mean()**.5; return [f(i) for i in (30, 100, 300, 600)], np.median(H[-10:]), one, np.mean(sg[-50:])
def signs():                                                                       # late rounds: opposite signs among the 5 % largest differences, in the smaller half; share of the squared distance in these steps; root mean square where the signs agree, over the overall one
    D = np.concatenate([v.ravel() for v, _ in LAST]); o = np.concatenate([v.ravel() for _, v in LAST])
    if (D**2).mean() < 1e-6: return ""
    return f"   signs: {o[D >= np.quantile(D, .95)].mean():.2f} {o[D <= np.median(D)].mean():.2f}, {(D**2)[o].sum() / (D**2).sum():.2f}, {((D**2)[~o].mean() / (D**2).mean())**.5:.2f}"
print("   T   a  force  k  alpha   rms distance at 30, 100, 300, 600 rounds; median at the end; rounds with one refusal; share of steps with opposite signs at the end")
for T in (12, 48):
    for a, force, k, al in ((0, 3, 34, .85), (1, 3, 34, .85), (3, 3, 34, .85), (6, 3, 34, .85), (3, 3, 34, 0.), (3, 0, 34, .85), (3, 10, 34, .85)):
        r, md, one, sg = pair(T, a, k, al, force); print(f"{T:4d} {a:3g} {force:5g} {k:4d} {al:5.2f}     " + " ".join(f"{v:.1e}" for v in r) + f"   {md:.1e}   {one:.1e}   {sg:.3f}" + signs(), flush=True)
