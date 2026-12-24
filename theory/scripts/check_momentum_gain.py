"""How much the reflections of the rounds gain for a slow store (theory/22 par. 22.11). The one-store system of check_kink_draws.py, started from exact draws; seasonal contrast of the level.
Prints per alpha: relaxation time of contrast, mean level, gas; R = spread^2 over the variance C of one draw of the contrast given the variables of the limits; correlation of successive steps of the contrast.
  python -I theory/scripts/check_momentum_gain.py T CHAINS CV CG EM ROUNDS K [ALPHA,ALPHA,...]     90 100 .05 25 5 2500 34 .75,.8,.85,.9: three minutes
"""
import sys, os
import numpy as np
T_, K_, cv_, cg_, Em_, NR_, k_ = sys.argv[1:8]; AL = [float(v) for v in (sys.argv[8] if len(sys.argv) > 8 else "0,.7,.85,.95").split(",")]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_kink_draws.py")).read(); sys.argv = ["x", T_, K_, cv_, cg_, Em_]; exec(src[src.index("import sys, time"):src.index("d_ = np.diff(ref[:1])")])      # model, exact draws, solver
def walls(c): d = np.diff(c.E); v = np.log(rng.random(d.shape)) + a * np.abs(d); c.sg = np.where(v > 0, np.sign(d), 0.); c.w = np.where(v > 0, v / a, -1e9)
k = float(k_); y = np.linspace(np.log(1e-9), np.log(1 + 9 / k**.5), 20001); t = np.exp(y); de = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t); cu = np.r_[0, np.cumsum((de[1:] + de[:-1]) / 2)]; cu /= cu[-1]; keep = np.r_[True, np.diff(cu) > 1e-17]
dr = lambda z: np.exp(np.interp(ndtr(z), cu[keep], y[keep])); sc = lambda t: ndtri(np.clip(np.interp(np.log(np.maximum(t, 1e-300)), y[keep], cu[keep]), 1e-15, 1 - 1e-15)); lw = lambda t: np.log(-np.expm1(-2 * k * np.maximum(t, 1e-300)))
Es = Ex[:K] * .995 + .005 * Em / 2; gs = np.maximum(0, phi(np.diff(Es)) - S) + (gx - np.maximum(0, phi(dx) - S))[:K] + 1e-6                                  # exact draws lie on the grid, hence on limits: moved inside a little
vE = con / T; sdc = (Ex @ vE).std(); print(f"T {T}, a {a:.2f}, Em {Em}, k {k:g}: spread of the contrast {sdc:.3f}, of one level {Ex.std(0).mean():.2f}")
def tau(x):
    x = np.array(x); x = x - x.mean(); v = (x * x).mean(); s = 1.
    for l in range(1, len(x) // 2):
        s += 2 * (x[l:] * x[:-l]).mean() / v
        if l > 5 * s: break
    return s
for al in AL:
    c = Chains(Form(False), Es.copy(), gs[:, :, None].copy()); n1 = rng.normal(size=(K, T, c.F.R.shape[0] + 1)); n2 = rng.normal(size=(K, T + 1, 2)); acc = []; tr, tm, tg, Cs = [c.E @ vE], [c.E.mean(1)], [c.z[..., 0].sum(1)], []; q = (1 - al**2)**.5
    for it in range(int(NR_)):
        n1[..., -1] = rng.normal(size=(K, T)); walls(c); on = c.on(); R = c.rows(); ul, u = c.dist(c.E, c.z); t1, t2 = dr(n1), dr(n2); rh, rl = on * t1 / u, t2 / ul; H = k * np.einsum("...i,...ij,...ik->...jk", rh**2, R, R); ql = k * (rl**2).sum(-1)
        if it % 20 == 0: Cs.append(solve(H, np.zeros((K, T, R.shape[-1])), ql, np.tile(vE, (K, 1)))[0] @ vE)
        h = np.einsum("...i,...ij->...j", k * rh * (1 - t1), R) - c.F.c; gl = k * rl * (1 - t2); no = np.einsum("...i,...ij->...j", k**.5 * rh * rng.normal(size=u.shape), R); nl = k**.5 * rl * rng.normal(size=ul.shape)
        dE, dd, dz, _ = solve(H, (1 + al) * h + q * no, ql, (1 + al) * (gl[..., 0] - gl[..., 1]) + q * (nl[..., 0] - nl[..., 1])); E2, z2 = c.E + dE, c.z + dz; vl, v = c.dist(E2, z2)
        ok = ((v > 0) | (on == 0)).reshape(K, -1).all(1) & (vl > 0).reshape(K, -1).all(1); lr = (on * (lw(rh * v) - lw(rh * u))).reshape(K, -1).sum(1) + (lw(rl * vl) - lw(rl * ul)).reshape(K, -1).sum(1); ok &= np.log(rng.random(K)) < np.where(ok, lr, 0); acc.append(ok.mean())
        c.E[ok], c.z[ok] = E2[ok], z2[ok]; ul, u = c.dist(c.E, c.z); n1 = -al * sc(np.maximum(rh * u, 1e-9)) + q * rng.normal(size=u.shape); n2 = -al * sc(rl * ul) + q * rng.normal(size=ul.shape); tr.append(c.E @ vE); tm.append(c.E.mean(1)); tg.append(c.z[..., 0].sum(1))
    C = np.mean(Cs); D = np.diff(np.array(tr), axis=0); cc = [(D[l:] * D[:len(D) - l]).mean() / (D * D).mean() for l in (1, 2, 3, 5, 8, 12)]
    print(f"  alpha {al:5.3f}: accepted {np.mean(acc):.2f}; tau contrast {tau(tr):6.1f}, mean level {tau(tm):6.1f}, gas {tau(tg):5.1f}; R {sdc**2 / C:.0f}; tau sqrt(k) / R {tau(tr) * k**.5 / (sdc**2 / C):.2f}; spread^2 / step^2 {sdc**2 / (D * D).mean():.0f}; steps, correlation at lag 1 2 3 5 8 12: " + " ".join(f"{v:.2f}" for v in cc), flush=True)
