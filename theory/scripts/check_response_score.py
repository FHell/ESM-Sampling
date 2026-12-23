"""Check of theory/15_lag_theorem.md, Proposition 14: the score along the response (quadrature, no sampling).

One node, one unit with capacity k (cost c1), a dearer partner (cost c2, capacity k2), load D, residual R = D - p1 - p2 priced at
3000 (shed) and 5 EUR/MWh (dump); steps of 24 h, beta_v = 4e-5 per EUR. Four estimators of d/dk log Z of a step:
  utilisation: p1 = u k moves with k, the residual takes the difference (the score in use, with its Jacobian 1/k)
  own chord  : p1 redrawn at fixed p2 (the residual reacts):       density of that law at p1 = k
  pair chord : p1 up, partner down at fixed residual:              density of that law at p1 = k
  half, half : a coin decides between the two chords
  the better : for every step the chord with the smaller variance (a choice per step, not per state)
All must have the same mean; printed are mean and standard deviation, per step and for a year of 365 steps.
"""
import numpy as np

B, C1, C2, K1, K2 = 4e-5 * 24, 120., 150., 2000., 1500.


def step(D, k=K1, moments=True):
    """grid over (R, p1): cells fine at every kink in R and towards the upper end in p1"""
    a = np.r_[0, np.geomspace(1e-4, 3 * K1, 260)]; e = np.unique(np.concatenate([c + s * a for c in (0, D - k - K2, D - k, D - K2) for s in (-1, 1)]))
    e = e[abs(e) < 3 * K1]; R, wR = (e[1:] + e[:-1]) / 2, np.diff(e)
    M = 1500; xe = 1 - (1 - np.linspace(0, 1, M + 1))**4; x, wx = (xe[1:] + xe[:-1]) / 2, np.diff(xe)
    lo, hi = np.maximum(0, D - R - K2), np.minimum(k, D - R); ok = hi > lo; R, wR, lo, hi = R[ok], wR[ok], lo[ok], hi[ok]
    p = lo[:, None] + (hi - lo)[:, None] * x; p2 = D - R[:, None] - p
    lw = -B * (C1 * p + C2 * p2 + np.where(R > 0, 3000 * R, -5 * R)[:, None]) + np.log(wR * (hi - lo))[:, None] + np.log(wx)
    top = lw.max(); w = np.exp(lw - top); Z = w.sum(); w /= Z; lZ = top + np.log(Z)
    if not moments: return lZ
    price = np.where(R > 0, 3000., -5.)[:, None]
    util = -B * p / k * (C1 - price) + 1 / k
    # pair chord: rate B (C2 - C1) upwards in p1 on [lo, hi]; its end is the capacity only if hi = k
    q = B * (C2 - C1); pair = np.where(hi >= k - 1e-9, q / -np.expm1(-q * (hi - lo)), 0.)[:, None] * np.ones(M)
    # own chord: p1 in [0, k] at fixed p2: up to e = D - p2 at rate B (3000 - C1) upwards, beyond at rate B (C1 + 5) downwards
    e = np.clip(D - p2, 0, k); u, v = B * (3000 - C1), B * (C1 + 5)
    own = np.where(e >= k, u / -np.expm1(-u * k), np.exp(-v * (k - e)) / (-np.expm1(-u * e) / u - np.expm1(-v * (k - e)) / v))
    out = [lZ]                                                           # then mean and variance of each
    for s in (util, own, pair): m = (w * s).sum(); out += [m, (w * s * s).sum() - m * m]
    m = .5 * (out[3] + out[5]); return np.array(out + [m, .5 * (out[4] + out[3]**2 + out[6] + out[5]**2) - m * m, min(out[4], out[6])]).clip(0)


print("load MW | d/dk log Z   | mean: utilisation, own chord, pair chord | standard deviation: utilisation, own, pair, half/half   (per MW)")
tot = np.zeros(10)
days = {1200.: 160, 1900.: 60, 2000.: 40, 2300.: 85, 3300.: 15, 3490.: 2, 3500.: 1, 3600.: 2}
for D, n in days.items():
    z = step(D); d = (step(D, K1 + .5, False) - step(D, K1 - .5, False)); tot += n * z
    print(f"{D:7.0f} | {d:10.3e}   | {z[1]:10.3e} {z[3]:10.3e} {z[5]:10.3e}        | {z[2]**.5:9.2e} {z[4]**.5:9.2e} {z[6]**.5:9.2e} {z[8]**.5:9.2e}")
print(f"year: mean {tot[1]:.4f} {tot[3]:.4f} {tot[5]:.4f} per MW; sd {tot[2]**.5:.4f} {tot[4]**.5:.4f} {tot[6]**.5:.4f}, half/half {tot[8]**.5:.4f}, the better one per step {tot[9]**.5:.4f};"
      f" variance against utilisation: own 1/{tot[2] / tot[4]:.1f}, pair 1/{tot[2] / tot[6]:.0f}, half/half 1/{tot[2] / tot[8]:.1f}, the better one 1/{tot[2] / tot[9]:.0f}")

# ---- the gas units of the 40-node model, on four recorded states (H31; read only) ----
import os, h5py
F = "results/diag76/steps.h5"
if os.path.exists(F):
    d = h5py.File(F)["n40_last"]; g = [i for i, c in enumerate(d["unit_carrier"][:]) if c == b"gas"]; n = d["unit_node"][:][g] - 1
    p, k, c = d["sampled_output_MW"][:][g], d["unit_capacity_MW"][:][g][:, None, :], d["unit_marginal_cost_EUR_MWh"][:][g][:, None, None]
    e0 = p + (d["sampled_shed_MWh"][:][n] - d["sampled_dump_MWh"][:][n]) / 24; e = np.clip(e0, 0, k)          # output that balances the node
    u, v = B * (3000 - c), B * (c + 5)
    lo, hi = -np.expm1(-u * e) / u, -np.expm1(-v * (k - e)) / v; Z = lo + hi                                   # below and above the balance
    own = np.where(e0 >= k, u / -np.expm1(-u * k), np.exp(-v * (k - e)) / Z)
    # utilisation score of a step on the chord: 1/k + u p/k below the balance, 1/k - v p/k above; its two first moments given the chord
    a, w, wl = e[..., None], *[np.polynomial.legendre.leggauss(60)[i] for i in (1, 0)]
    def part(L, rate, up):                                                                                    # y = distance from the balance
        ymax = np.minimum(L, 40 / rate)[..., None]; y = ymax * (wl + 1) / 2; f = np.exp(-rate[..., None] * y) * w * ymax / 2
        q = (a + y if up else a - y); s = 1 / k[..., None] + (-v if up else u)[..., None] * q / k[..., None]; return f.sum(-1), (f * s).sum(-1), (f * s * s).sum(-1)
    A, C = part(e, u, False), part(k - e, v, True); m0, m1, m2 = (x + y for x, y in zip(A, C)); m1, m2 = m1 / m0, m2 / m0
    inner = (m2 - m1**2).sum(1).mean(1); year = own.sum(1); outer = year.var(1, ddof=1); mean = year.mean(1)
    util = ((np.where(e0 > p, u, -v)) * p / k + 1 / k).sum(1)
    m = h5py.File("data/processed/model.h5")["generators"]; capex = m["capex"][:][m["carrier"][:].astype("S") == b"gas"].mean(); cap = 4e-5 * capex   # EUR per MW and year, times beta_v
    print(f"\n40-node states, {len(g)} gas units, 4 chains, a year; chord mean of the utilisation score = chord score to {abs(m1 - own).max():.0e}")
    print(f"in units of the capital cost ({capex:.0f} EUR/MW/a, times beta_v {cap:.2f}); quantiles over the units 10/50/90 %, largest:")
    for name, x in (("mean chord score of the year", mean), ("sd of the utilisation score given the chords", inner**.5),
                    ("sd of the utilisation score between the chains", util.std(1, ddof=1)), ("sd of the chord score between the chains", outer**.5)):
        print(f"  {name:50s}", *[f"{q:9.2g}" for q in np.quantile(x / cap, (.1, .5, .9, 1))])
    near = (own > .1 * u).sum(1).mean(1); print("  steps a year with a chord score above a tenth of its largest value, per unit:", *[f"{q:.1f}" for q in np.quantile(near, (.1, .5, .9, 1))])
