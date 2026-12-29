"""Theorem 30 (theory/30 par. 30.3) on a polytope in the plane with one kink, against quadrature: steps 3 and 4 of the round in the form of barrier/src/cg.jl (noise per limit,
walls for the kink, f from a few steps of steepest descent, the residual in the test). Every chain starts from a draw of the
exact law, so any drift is an error of the round. Then, controls: the solver started from the state (not allowed), and the residual left out.
Cases 6 to 8, the floor of 22 par. 22.13: t <= u/delta for the four limits (delta CAP, far larger than anyone would take), against quadrature of its own law; the same without the refusal in step 3, and against the law without the floor: both must fail.
  python -I theory/scripts/check_round_exact.py [CHAINS] [ROUNDS] [CASE]        half a minute per case; no CASE: all nine
"""
import sys
import numpy as np
CAP = np.array([.25, .3, .3, .2])
C, R = (int(sys.argv[1]) if len(sys.argv) > 1 else 100000), (int(sys.argv[2]) if len(sys.argv) > 2 else 40)
A0 = np.array([[1., 0], [0, 1], [-1, -.7], [.4, -1]]); b0 = np.array([0., 0, 1.6, .9]); c = np.array([1.3, -.8]); dv = np.array([1., -1]); d0 = -.15; eta = 1.5      # limits A x + b >= 0; density exp(-c.x + eta |d|), d = x1 - x2 + d0
F = lambda x: np.stack([x[..., 0], x[..., 1], x[..., 0]**2, x[..., 1]**2, np.abs(x @ dv + d0), (x @ dv + d0 > 0) * 1.], -1); names = "x1 x2 x1^2 x2^2 |d| P(d>0)".split()
g = (np.arange(2000) + .5) / 2000 * 2; X = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2); X = X[(X @ A0.T + b0 > 0).all(1)]; p = np.exp(-X @ c + eta * np.abs(X @ dv + d0)); exact = (F(X) * p[:, None]).sum(0) / p.sum()
def table(k):
    y = np.linspace(np.log(1e-12), np.log(1 + 10 / np.sqrt(k)), 200001); t = np.exp(y); f = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); F_ = np.cumsum(f); F_ = (F_ - .5 * f) / F_[-1]; return y, F_
from math import erf
zz = np.linspace(-8, 8, 4001); Phi = np.array([.5 * (1 + erf(z / 2**.5)) for z in zz])
def capped(k, al=0, steps=0): y, F_ = table(k); q = p * np.prod(np.interp(np.log((X @ A0.T + b0) / CAP), y, F_), 1); return q, (F(X) * q[:, None]).sum(0) / q.sum()
def run(k, al, steps, seed, start_at_state=False, no_residual=False, cap=False, refuse=True, against=True):
    rng = np.random.default_rng(seed); y, F_ = table(k); from_z = lambda z: np.exp(np.interp(np.interp(z, zz, Phi), F_, y)); to_z = lambda t: np.interp(np.interp(np.log(t), y, F_), Phi, zz); p0 = capped(k)[0] if cap else p
    x = X[rng.choice(len(X), C, p=p0 / p0.sum())] + (rng.random((C, 2)) - .5) * .001; x = np.where((x @ A0.T + b0 > 0).all(1)[:, None], x, [.3, .35]); z = rng.standard_normal((C, 4)); top = lambda u: to_z(np.maximum(u / CAP, 1e-12)); z = np.where(z > top(x @ A0.T + b0), zz[np.minimum(np.searchsorted(Phi, Phi[np.searchsorted(zz, np.clip(top(x @ A0.T + b0), -8, 8)).clip(0, 4000)] * rng.random((C, 4))), 4000)], z) if cap else z; kap = (1 + al) / (1 - al); ck = 1 + 1 / kap; acc = 0; S = np.zeros((R, 6)); s2 = np.sqrt(1 - al * al); its = 0
    for r in range(R):
        u = x @ A0.T + b0; z0, z = z, s2 * rng.standard_normal((C, 4)) - al * z; z = np.where(from_z(z) * CAP > u, z0, z) if cap and refuse else z; t = from_z(z); d = x @ dv + d0
        v = -rng.exponential(size=C) / eta + np.abs(d); wall = v > 0; sg = np.sign(d); tw = from_z(rng.standard_normal(C))                                                           # wall sg d >= v
        A = np.concatenate([np.broadcast_to(A0, (C, 4, 2)), (sg * wall)[:, None, None] * dv], 1); b = np.concatenate([np.broadcast_to(b0, (C, 4)), np.where(wall, sg * d0 - v, 1.)[:, None]], 1)
        U = np.concatenate([u, np.where(wall, np.abs(d) - v, 1.)[:, None]], 1); T = np.concatenate([t, tw[:, None]], 1); rho = T / U; rho[~wall, 4] = 0; sig = np.sqrt(k) * rho
        s = sig * U + np.sqrt(kap) * rng.standard_normal((C, 5)); f = np.tile([.8, .7], (C, 1)) if not start_at_state else x + .5
        def residual(f): e = sig * (2 * np.sqrt(k) + 2 * s / kap - ck * sig * (np.einsum("nij,nj->ni", A, f) + 2 * b)); return np.einsum("nij,ni->nj", A, e) - 2 * c, e
        P = 1 / np.einsum("nij,ni->nj", A**2, sig**2)
        for _ in range(steps):                                                                                                                                                       # steepest descent, scaled
            q, _e = residual(f); h = P * q; Ah = np.einsum("nij,nj->ni", A, h); f = f + ((q * h).sum(1) / (ck * (sig**2 * Ah**2).sum(1)))[:, None] * h
        q, _e = residual(f); yn = f - x; w = yn - x; Un = U + np.einsum("nij,nj->ni", A, w); ok = (Un > 0).all(1)
        with np.errstate(all="ignore"): lw = np.where(rho > 0, np.log(-np.expm1(-2 * k * rho * Un)) - np.log(-np.expm1(-2 * k * rho * U)), 0).sum(1)
        ok &= -rng.exponential(size=C) < np.where(ok, lw, -np.inf) + (0 if no_residual else .5 * (w * q).sum(1)); x = np.where(ok[:, None], yn, x); z = np.where(ok[:, None], to_z(np.maximum(rho * Un, 1e-12)[:, :4]), to_z(t)); acc += ok.mean(); S[r] = F(x).mean(0)
    return acc / R, S[R // 2:].mean(0), F(x).std(0) / np.sqrt(C)                                                                                                                     # one chain's spread / sqrt(chains): an upper bound of the error
print("exact       ", " ".join(f"{n} {e:.4f}" for n, e in zip(names, exact)))
cases = [("k 6, alpha 0, 1 step", (6, 0., 1), {}), ("k 6, alpha 0.6, 2 steps", (6, .6, 2), {}), ("k 20, alpha 0.85, 2 steps", (20, .85, 2), {}), ("k 20, alpha 0.85, 12 steps", (20, .85, 12), {}),
         ("control: started from x", (6, .6, 2), dict(start_at_state=True)), ("control: no residual", (6, .6, 2), dict(no_residual=True)),
         ("floor: k 20, alpha 0.85", (20, .85, 2), dict(cap=True)), ("floor, step 3 not refused", (20, .85, 2), dict(cap=True, refuse=False)), ("floor against the flat law", (20, .85, 2), dict(cap=True, against=False))]
for lab, a, kw in (cases if len(sys.argv) < 4 else [cases[int(sys.argv[3])]]):
    ac, m, e = run(*a, seed=1, **kw); exact_ = capped(*a)[1] if kw.get("cap") and kw.get("against", True) else exact; print(f"{lab:28s} accepted {ac:.2f}; mean of the later half less exact, in standard errors of independent draws: " + " ".join(f"{v:+.1f}" for v in (m - exact_) / e) + f"; largest {np.abs(m - exact_).max():.4f}")
