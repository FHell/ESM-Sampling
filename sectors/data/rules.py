"""What PyPSA-Eur's solve_network.py adds to a sector network before it solves it, for the network that prepare_sector_network wrote: our reader sees only the file.

- Pairs of capacities that are one (add_battery_constraints, add_TES_*_constraints, add_lossy_bidirectional_link_constraints), into TIES: capacity<TAB>partner<TAB>factor, K[capacity] = factor K[partner]; the partner is the one that costs.
- The limit on the CO2 stored in a year (add_co2_sequestration_limit), into the file.
- Availabilities and inflows below clip_p_max_pu are zero.
Not taken over: the random small costs (noisy_costs) and the losses of the lines (transmission_losses): this model has none.
Usage, with PyPSA-Eur's environment:  python sectors/data/rules.py NETWORK.nc TIES.txt [horizon=2050]      changes NETWORK.nc in place; a second run finds nothing left to do
"""
import os, sys
import numpy as np, pypsa

name, ties = sys.argv[1:3]
horizon = next((a[8:] for a in sys.argv[3:] if a.startswith("horizon=")), "2050")
n = pypsa.Network(name)
l, s, out = n.links, n.stores, []
con, opts = n.meta["solving"]["constraints"], n.meta["solving"]["options"]
assert not any(con.get(k) for k in ("BAU", "SAFE", "CCL", "EQ")), "a constraint that is not taken over"
assert not n.meta["electricity"].get("operational_reserve", {}).get("activate"), "operational reserve is not taken over"
assert not (l.carrier == "H2 pipeline retrofitted").any(), "retrofitted pipes are not taken over"
free = l[l.p_nom_extendable]
for a in free.index[free.index.str.contains("battery discharger")]:
    out.append((a, a.replace("discharger", "charger"), 1 / l.efficiency[a]))
for c in free.index[free.index.str.contains("water tanks charger|water pits charger")]:
    tank, d, hours = c.replace(" charger", ""), c.replace("charger", "discharger"), l.loc[c, "energy to power ratio"]
    assert s.e_nom_extendable[tank] and s.capital_cost[tank] > 0 and hours > 0
    out += [(c, tank, 1 / hours), (d, tank, 1 / hours / l.efficiency[d])]
for a in free.index[free.reversed.astype(bool)]:
    b = a.replace("-reversed", "")
    assert l.p_nom_extendable[b] and {l.bus0[a], l.bus1[a]} == {l.bus0[b], l.bus1[b]}
    out.append((a, b, 1.0))
assert len({a for a, _, _ in out}) == len(out) and not {a for a, _, _ in out} & {b for _, b, _ in out}
assert all(b in l.index or b in s.index for _, b, _ in out)
with open(ties, "w") as f:
    f.writelines(f"{a}\t{b}\t{float(x)!r}\n" for a, b, x in out)
if (s.carrier == "co2 sequestered").any() and "co2_sequestration_limit" not in n.global_constraints.index:
    most = n.meta["sector"]["co2_sequestration_potential"][horizon] * n.snapshot_weightings.generators.sum() / 8760 * 1e6
    n.add("GlobalConstraint", "co2_sequestration_limit", sense=">=", constant=-most, type="operational_limit", carrier_attribute="co2 sequestered")
small = 0
for d in (n.generators_t.p_max_pu, n.generators_t.p_min_pu, n.links_t.p_max_pu, n.links_t.p_min_pu, n.storage_units_t.inflow):
    low = (d.abs() <= opts["clip_p_max_pu"]) & (d != 0)
    small += int(low.values.sum())
    d[low] = 0.0
n.export_to_netcdf(name + ".new")
os.replace(name + ".new", name)
print(f"{len(out)} capacities tied, {small} availabilities below {opts['clip_p_max_pu']} set to zero, limits: {n.global_constraints.constant.to_dict()}")
