#!/usr/bin/env python3
"""What limits a pair move in time (:upair, device/src/upair.jl), read off sampled states (theory/09_stores.md).

For every long store with a gas unit at its node, random steps a, b (uniform, as in the sampler): the exact conditional on
the line, for three rules of who takes the store's change of power at the steps a and b:
  own     the gas unit of the own node, inside [0, capacity] (what :upair does: beyond, the wall cost of the raw
          coordinate stops the line, so the pair itself never touches a surplus or a shortage)
  region  the nodes with the same price in the one-step optimum (no binding line between them): their surplus, their gas
  bus     all nodes (no network): the surplus and the gas of the whole system
Per class of the cyclic distance: mean fall of the cost per draw, spread of the move, fall of the cost to the best point.
Exact: the cost is piecewise linear on the line; breakpoints, then closed-form integrals. A few seconds.

  OPENBLAS_NUM_THREADS=1 nice -n 19 python -I theory/scripts/check_pairs.py 76|40|76late
"""
import sys
import h5py
import numpy as np

BETA, DT, T, MC, SHED, DUMP, WALL = 4e-5, 24.0, 365, 120.5, 3000.0, 5.0, 3000.0
RUNS = "/p/tmp/hellmann/esm/runs/H31/"
CASES = {
    "76": ("data/processed/model76.h5", "results/gcomb/start_H31FG76_late.h5", "n76_s562"),
    "76late": ("data/processed/model76.h5", RUNS + "H31-n76_t24-4134016_6/snapshot.h5", "n76_s2000"),
    "40": ("data/processed/model.h5", RUNS + "H31-n40_t24-4134014_2/snapshot.h5", "n40_last"),
}
EDGES = np.array([0, 3, 8, 22, 60, 120, 183])
txt = lambda a: np.array([c.decode() if isinstance(c, bytes) else c for c in a])


def load_case(name):
    """Stores in the order of the state, gas units, one-step optima; powers in MW."""
    model, state, group = CASES[name]
    M, S, D = h5py.File(model), h5py.File(state), h5py.File("results/diag76/steps.h5")[group]
    car, node = txt(M["storage/carrier"][:]), M["storage/bus"][:].astype(int)
    key = {(car[i], node[i]): i for i in range(len(car))}
    dc, sn = txt(D["storage_carrier"][:]), D["storage_node"][:] - 1
    P = np.array([key[(dc[i], sn[i])] for i in range(len(dc))])
    assert len(key) == len(car) and len(set(P)) == len(P)
    s = {k: M["storage/" + n][:][P] for k, n in (("h", "hours"), ("q", "inflow"), ("ei", "eta_in"), ("eo", "eta_out"), ("k", "k"))}
    u = S["unit_column"][:] - 1
    s["k"][u] = S["unit_E_TWh"][:] * 1e6 / s["h"][u]              # the capacities of the run
    ucar, un = txt(D["unit_carrier"][:]), D["unit_node"][:] - 1
    gas = {un[i]: i for i in np.where(ucar == "gas")[0]}
    c = dict(s, e=S["e"][:], car=dc, sn=sn, gas=gas, cap=D["unit_capacity_MW"][:], out=D["sampled_output_MW"][:],
             r=(D["sampled_shed_MWh"][:] - D["sampled_dump_MWh"][:]) / DT, price=D["lp_price_EUR_MWh"][:],
             dump=D["lp_dump_MWh"][:] / DT, gasn=D["lp_gas_MWh"][:] / DT, sweeps=int(S["counters/sweeps"][()]))
    c["units"] = [q for q in range(len(dc)) if dc[q] in ("hydro", "PHS") and s["h"][q] >= 100 and sn[q] in gas
                  and s["k"][q] * s["h"][q] / DT >= 1 and c["cap"][gas[sn[q]]].min() >= 1]
    kn = np.zeros((c["price"].shape[0], 4))
    for n, i in gas.items():
        kn[n] = c["cap"][i]
    c["RD"], c["RG"], c["RK"] = (np.zeros_like(c["price"]) for _ in range(3))
    for n in range(kn.shape[0]):                                 # the price region of node n at every step and chain
        same = np.abs(c["price"] - c["price"][n][None]) < 0.01
        c["RD"][n], c["RG"][n] = (c["dump"] * same).sum(0), (c["gasn"] * same).sum(0)
        c["RK"][n] = (kn[:, None, :] * same).sum(0) - c["RG"][n]
    return c


def merit(x, D0, G0, K0):
    """Cost (EUR/h) of an additional demand x met by the surplus D0, then gas up to K0 more; less demand cuts gas G0 first."""
    up, dn = np.maximum(x, 0), np.maximum(-x, 0)
    ud = np.minimum(up, D0); ug = np.minimum(up - ud, K0); gd = np.minimum(dn, G0)
    return -DUMP * ud + MC * ug + SHED * (up - ud - ug) - MC * gd + DUMP * (dn - gd)


def draw_stats(t, F, F0):
    """Exact mean of F and of t², and min F, under exp(-βF) with F linear between the sorted points t (rows: lines)."""
    w, f0, f1 = np.diff(t, axis=1), F[:, :-1], F[:, 1:]
    m = F.min(1, keepdims=True)
    # Gauss–Legendre on pieces no longer than half a unit of β F would do; closed form with x = β (f1 − f0) instead
    x = BETA * (f1 - f0); small = np.abs(x) < 1e-3; xs = np.where(small, 1.0, x); ex = np.exp(-np.clip(xs, -600, 600))
    i0 = np.where(small, 1 - x / 2 + x**2 / 6, (1 - ex) / xs)                                    # ∫ e^{-xs} ds on (0, 1)
    i1 = np.where(small, 0.5 - x / 3 + x**2 / 8, (1 - ex * (1 + xs)) / xs**2)                    # ∫ s e^{-xs} ds
    i2 = np.where(small, 1 / 3 - x / 4 + x**2 / 10, (2 - ex * (2 + 2 * xs + xs**2)) / xs**3)      # ∫ s² e^{-xs} ds
    lg = -BETA * (f0 - m)
    W = w * np.exp(np.clip(lg, -700, 700))
    Z = np.maximum((W * i0).sum(1), 1e-300)
    EF = (W * (f0 * i0 + (f1 - f0) * i1)).sum(1) / Z
    Et2 = (W * (t[:, :-1]**2 * i0 + 2 * t[:, :-1] * w * i1 + w**2 * i2)).sum(1) / Z
    return F0 - EF, Et2, F0 - m[:, 0], (W * i0 * (t[:, 1:] <= 0)).sum(1) / Z


def analyse(c, K=300, seed=1):
    rng = np.random.default_rng(seed)
    nb = len(EDGES) - 1
    acc = {k: np.zeros((nb, 6)) for k in ("own", "region", "bus")}
    cnt, lim = np.zeros(nb), np.zeros((nb, 2))
    by_unit, ranks = {k: [] for k in acc}, []
    for q in c["units"]:
        n, gi, k, h, qt, ei, eo = c["sn"][q], c["gas"][c["sn"][q]], c["k"][q], c["h"][q], c["q"][q], c["ei"][q], c["eo"][q]
        EM, tot = k * h, {m: [] for m in acc}
        d2j = lambda d: k * ((np.maximum(d, 0) / ei if ei > 0 else 0.0) - np.minimum(np.maximum(-d, 0) * eo, 1.0))
        j2d = lambda j: np.where(j > 0, j / k * ei, j / (k * eo))
        for ch in range(4):
            E = c["e"][q, :, ch]
            a, L = rng.integers(0, T, K), rng.integers(1, T, K); b = (a + L) % T
            v = np.concatenate([E, E, E])[a[:, None] + 1 + np.arange(T)[None]]
            on = np.arange(T)[None] < L[:, None]
            lo, hi = -np.where(on, v, np.inf).min(1), 1 - np.where(on, v, -np.inf).max(1)         # full or empty in between
            d = lambda s: h * (E[(s + 1) % T] - E[s]) / DT - qt
            da, db, f = d(a), d(b), h / DT
            dmax, dmin = (ei if ei > 0 else 0.0), (-1 / eo if qt <= 0 else -1e9)                  # with inflow: spill
            tl, tu = np.maximum(dmin - da, db - dmax) / f, np.minimum(dmax - da, db - dmin) / f
            LO, HI = np.minimum(np.maximum(lo, tl), 0), np.maximum(np.minimum(hi, tu), 0)
            ja, jb = d2j(da), d2j(db)
            y = lambda s: c["out"][gi, s, ch]
            cap = c["cap"][gi, ch]

            own = lambda s, x: DT * (MC * x + WALL * (np.maximum(-y(s)[:, None] - x, 0) + np.maximum(y(s)[:, None] + x - cap, 0)))

            rule = {"own": (own, lambda s: (-y(s), cap - y(s)))}
            for name, D0, G0, K0 in (("region", c["RD"][n, :, ch], c["RG"][n, :, ch], c["RK"][n, :, ch]),
                                     ("bus", c["dump"][:, :, ch].sum(0), c["gasn"][:, :, ch].sum(0), np.full(T, 1e9))):
                rule[name] = ((lambda s, x, D0=D0, G0=G0, K0=K0: DT * merit(x, D0[s][:, None], G0[s][:, None], K0[s][:, None])),
                              (lambda s, D0=D0, G0=G0, K0=K0: (D0[s], D0[s] + K0[s], -G0[s])))
            cls = np.digitize(np.minimum(L, T - L), EDGES[1:-1], right=True)
            for name, (fun, kinks) in rule.items():
                pts = [LO, HI, np.zeros(K), -da / f, db / f, (-1 / eo - da) / f, (db + 1 / eo) / f]
                pts += [(j2d(ja + x) - da) / f for x in kinks(a)] + [(db - j2d(jb + x)) / f for x in kinks(b)]
                t = np.sort(np.clip(np.stack(pts, 1), LO[:, None], HI[:, None]), axis=1)
                F = fun(a, d2j(da[:, None] + f * t) - ja[:, None]) + fun(b, d2j(db[:, None] - f * t) - jb[:, None])
                gain, m2, best, rank = draw_stats(t, F, np.zeros(K))
                gain, m2, best = (np.where(HI - LO > 1e-12, z, 0.0) for z in (gain, m2, best))
                for i, z in enumerate((gain, m2 * EM**2, best, gain**2, (HI - LO) * EM)):
                    np.add.at(acc[name][:, i], cls, z)
                tot[name].append((gain.mean(), m2.mean() * EM**2))
                if name == "own":
                    ranks.append(rank[HI - LO > 1e-12])
            np.add.at(cnt, cls, 1); np.add.at(lim[:, 0], cls, hi - lo < tu - tl); np.add.at(lim[:, 1], cls, (hi - lo) * EM < 200)
        for m in acc:
            by_unit[m].append(np.mean(tot[m], axis=0))
    return acc, cnt, lim, by_unit, np.concatenate(ranks)


def main(name):
    c = load_case(name)
    U = c["units"]
    print(f"== {name}: sweep {c['sweeps']}, {len(U)} long stores with gas at their node, "
          f"{c['k'][U].sum() / 1e3:.1f} GW, {(c['k'] * c['h'])[U].sum() / 1e6:.1f} TWh, {len(U) * T} pair draws per sweep")
    acc, cnt, lim, bu, rk = analyse(c)
    print("days apart, share of draws, share where full/empty is tighter than the rating, share with < 200 MWh room")
    for i in range(len(cnt)):
        print(f"  {EDGES[i] + 1:3d}-{EDGES[i + 1]:3d}  {cnt[i] / cnt.sum():.3f}  {lim[i, 0] / cnt[i]:.3f}  {lim[i, 1] / cnt[i]:.3f}")
    for m, A in acc.items():
        print(f"{m}: per draw mean fall of cost EUR (± se), rms move MWh, room MWh, fall to the best point EUR | all draws of a sweep, MEUR")
        for i in range(len(cnt)):
            x = A[i] / cnt[i]; se = np.sqrt(max(x[3] - x[0]**2, 0) / cnt[i])
            print(f"  {EDGES[i] + 1:3d}-{EDGES[i + 1]:3d}  {x[0]:9.0f} ± {se:6.0f}  {np.sqrt(x[1]):7.0f}  {x[4]:7.0f}  {x[2]:9.0f} | {x[0] * len(U) * T * cnt[i] / cnt.sum() / 1e6:8.2f}")
    print("own: rank of the present point in its conditional law (stationary: uniform), ten classes:", (np.histogram(rk, 10, (0, 1))[0] / len(rk) * 10).round(2))
    # sweeps to redraw the power of a store at one step: Var f / E t² (05, Prop. 1; every step is in two draws per sweep),
    # with the variance of a uniform law over the rating as the yardstick
    k = c["k"][U]; own_gas = np.array([np.median(c["out"][c["gas"][c["sn"][q]]][c["price"][c["sn"][q]] > 0]) for q in U])
    tau = {m: (DT * k)**2 / 12 / np.maximum(np.array(bu[m])[:, 1], 1e-9) for m in ("own", "region")}
    big = k > 100; w = k[big] / k[big].sum()
    def wq(v, p):
        o = np.argsort(v); return v[o][np.searchsorted(np.cumsum(w[o]), p)]
    print(f"sweeps per redraw of a store's power at one step, {big.sum()} stores above 100 MW, weighted by power (25 %, median, 75 %, 90 %):")
    for m in tau:
        print(f"  {m:7s}", *[f"{wq(tau[m][big], p):8.1f}" for p in (.25, .5, .75, .9)])
    print("  own gas at steps with a positive price, MW: median by power %.0f; as a share of the store's power %.3f" % (wq(own_gas[big], .5), wq((own_gas / k)[big], .5)))
    o = np.argsort(-tau["own"] * big)
    print("  slowest: node, carrier, GW, own gas MW, sweeps own, region:", *[f"\n    {c['sn'][U[i]]:3d} {c['car'][U[i]]:6s} {k[i] / 1e3:5.1f} {own_gas[i]:7.0f} {tau['own'][i]:8.0f} {tau['region'][i]:7.1f}" for i in o[:12]])
    nodes(c)


def nodes(c, top=12):
    """The store nodes where energy is released at a price below zero (surplus of the one-step optimum behind a full line)."""
    U = np.array(c["units"]); e = c["e"][U]
    j = np.minimum(np.maximum(-(c["h"][U][:, None, None] * (np.roll(e, -1, 1) - e) / DT - c["q"][U][:, None, None]), 0) * c["eo"][U][:, None, None], 1) * c["k"][U][:, None, None]
    ns = np.unique(c["sn"][U]); rows = []
    for n in ns:
        rel = j[c["sn"][U] == n].sum(0); neg = c["price"][n] < 0
        head = (c["k"][U][c["sn"][U] == n].sum() - rel) * ~neg
        g = c["out"][c["gas"][n]]
        rows.append((n, c["k"][U][c["sn"][U] == n].sum() / 1e3, neg.mean(), (rel * neg).sum() * DT / 4e6, rel.sum() * DT / 4e6, head.sum() * DT / 4e6,
                     c["dump"][n].sum() * DT / 4e6, np.median(g[~neg]) if (~neg).any() else np.nan, np.median(g[neg]) if neg.any() else np.nan))
    R = np.array(rows); o = np.argsort(-R[:, 3])
    print(f"released at price < 0: {R[:, 3].sum():.2f} of {R[:, 4].sum():.1f} TWh; surplus of the optimum at store nodes {R[:, 6].sum():.1f} of {c['dump'].sum() * DT / 4e6:.1f} TWh")
    print("  node   GW  share of steps price<0 | TWh released at price<0, in all, free turbine room at price>0 | surplus TWh | own gas MW (median) at price>0, <0")
    for x in R[o[:top]]:
        print(f"  {x[0]:4.0f} {x[1]:5.1f}  {x[2]:.2f} | {x[3]:6.2f} {x[4]:6.1f} {x[5]:6.1f} | {x[6]:6.1f} | {x[7]:7.0f} {x[8]:7.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
