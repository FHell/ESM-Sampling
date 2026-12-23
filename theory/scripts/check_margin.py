#!/usr/bin/env python3
"""How often the margin condition (M) of theory/05 Theorem 3 can hold in the one-step optima of the extracted states
(theory/09_stores.md §9.5): binding lines and links, price setters, reduced costs near zero, distance of the basic
coordinates from their walls. Reads results/diag76/steps.h5 only; a few seconds.

  nice -n 19 python -I theory/scripts/check_margin.py
"""
import h5py
import numpy as np

BETA, DT = 4e-5, 24.0
F = h5py.File("results/diag76/steps.h5")
q = lambda v: "median %.0f, 10-90 %% %.0f-%.0f, largest %.0f" % (np.median(v), *np.quantile(v, [.1, .9]), v.max())
for g in ("n40_last", "n76_s562", "n76_s2000"):
    G = F[g]
    car = np.array([c.decode() if isinstance(c, bytes) else c for c in G["unit_carrier"][:]])
    us, cap, out = G["lp_unit_status"][:], G["unit_capacity_MW"][:][:, None, :], G["lp_output_MW"][:]
    P, node, mc = G["lp_price_EUR_MWh"][:], G["unit_node"][:] - 1, G["unit_marginal_cost_EUR_MWh"][:]
    fl, ll = G["lp_line_flow_MW"][:], G["line_limit_MW"][:][:, None, None]
    fk, lk = G["lp_link_flow_MW"][:], G["link_limit_MW"][:][:, None, None]
    ls, ks, d = np.abs(G["lp_line_status"][:]) >= 1, np.abs(G["lp_link_status"][:]) >= 1, G["lp_dump_MWh"][:] / DT
    inside = us == 1
    print(f"== {g}: {us.shape[1] * us.shape[2]} steps")
    print("  binding lines r:", q(ls.sum(0)), "| binding links:", q(ks.sum(0)))
    print("  price setters: units", q(inside.sum(0)), "| nodes with surplus", q((d > 1e-3).sum(0)), "| free links", q((~ks).sum(0)))
    # nonbasic coordinates and their reduced costs (EUR/MWh): units at a limit, surplus at 0, binding lines and links
    rc = np.abs(P[node] - mc[:, None, None]); at = (us == 0) | (us == 2)
    rl, rk = np.abs(G["lp_line_price_EUR_MWh"][:]), np.abs(G["lp_link_price_EUR_MWh"][:])
    gas = car == "gas"
    zero = (at & (rc < 0.01) & (cap > 25)).sum(0)
    print("  units at a limit with reduced cost 0 (same cost as the price setter):", q(zero), "| share of steps with at least one: %.2f" % (zero > 0).mean())
    tau = 1 / (BETA * DT)                                         # MW · EUR/MWh; spread of a nonbasic coordinate = tau / reduced cost
    for name, r_, sel in (("units", rc, at & (cap > 25) & (rc >= 0.01)), ("lines", rl, rl > 0.01)):
        s = tau / np.maximum(r_[sel], 1e-9)
        print("   spread tau/c of the held %s with a reduced cost, MW: median %.1f, 90 %% %.0f; share above 200 MW %.2f" % (name, np.median(s), np.quantile(s, .9), (s > 200).mean()))
    priced = (rl > 0.01).sum(0)
    print("  lines that carry a price (the others are at the limit without gain, the optimum is not unique):", q(priced), "| links", q((rk > 0.01).sum(0)),
          "| share of steps without any: %.2f" % (priced == 0).mean())
    # room of the basic coordinates (price-setting units, surplus, free lines, free links)
    inf = np.inf
    ru = np.where(inside, np.minimum(out, cap - out), inf).min(0)
    rd = np.where(d > 1e-3, d, inf).min(0)
    rL, rK = np.where(~ls, ll - np.abs(fl), inf).min(0), np.where(~ks & (lk > 1), lk - np.abs(fk), inf).min(0)
    for M in (25, 100, 400):
        print(f"   steps with a basic coordinate closer than {M} MW to its wall: units {(ru < M).mean():.2f}, surplus {(rd < M).mean():.2f}, "
              f"lines {(rL < M).mean():.2f}, links {(rK < M).mean():.2f}, any {(np.minimum.reduce([ru, rd, rL, rK]) < M).mean():.2f}")
