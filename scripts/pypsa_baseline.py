"""PyPSA-Eur's own optimum and MGA envelopes on its network (campaign H2b; docs/system/validation.md
§2.2, §2.7): the composed network of the PyPSA-Eur build (resources/esm256/networks/composed_2050.nc,
weather year 2013), configured to our scope, solved by PyPSA with HiGHS; then, for each cost slack
eps, the minimum and the maximum of the total capacity of each carrier group subject to
cost <= (1 + eps) * C*, by the steps of PyPSA's own `n.optimize.optimize_mga` (its budget: capex +
opex including the fixed costs of the existing fleet), each extreme from a copy of the solved optimum.
Every model (the optimum and each MGA solve) carries PyPSA-Eur's charger–discharger ratio of the
batteries (its solve_network.py `add_battery_constraints`): the discharger has no capital cost in
PyPSA-Eur, and without the constraint its capacity is free (the battery maximum unbounded).

    python scripts/pypsa_baseline.py <config.toml> [key=value ...]

    resolution=24h | 6h | 3h | 1h    time aggregation: averages over blocks, snapshot weightings = h
                                     (PyPSA-Eur's `average_every_nhours`; default from the config)
    eps=0.01,0.02,0.05,0.1          MGA cost slacks (default: none, optimum only)
    carriers=all | onwind,solar,... MGA carrier groups (default all: onwind solar offwind gas battery H2)
    senses=min,max | min | max      MGA extremes to solve (default both)
    time_limit=<s>                  HiGHS time limit per LP

Configuration keys (TOML; `out` is set by hpc/run.sh, the outputs go to its directory):
    network      path of the composed network; `${VAR}` expanded (default
                 ${ESM_PYPSA_EUR}/resources/esm256/networks/composed_2050.nc)
    resolution   default time step ("24h")
    co2          "cap": keep PyPSA-Eur's CO2Limit (its dual is the CO2 price);
                 "dual": solve with the cap, then replace it by its dual as a price (in the marginal
                 costs) and solve again: the optimum and the MGA at the cap's price, as our side
                 (validation.md §2.7; the cap solution's cost and the dual in the summary);
                 "none": drop it; a number: drop it and add that price (EUR/t) to the marginal costs
    load_shedding  EUR/MWh of a shedding generator at every bus (0: none; default 3000, our c_shed)
    line_expansion false: AC lines and DC links at their current ratings (our scope)
    snapshots    optional number of leading snapshots after aggregation (smoke tests only)

Our scope (validation.md §2.2): electricity only (the build has the sector off), the same cluster
count, no line expansion, load shedding at our c_shed, the CO2 cap of the build (our side: co2_cap).
Outputs next to `out`: summary_pypsa.toml (objective, capex/opex, CO2 price, capacities per group
and country, LP size, times, memory), capacity_pypsa.csv, and with eps: mga_pypsa.csv (one row per
solve, appended as they finish; a restarted job skips finished rows), mga_capacity_pypsa.csv,
summary_mga_pypsa.toml. HiGHS threads: ESM_LP_THREADS. Runs under hpc/run.sh in `python` mode; exit
code 75 if the stop file (`stop_file`, set by the wrapper) appears between MGA solves.
"""

import os
import re
import resource
import sys
import time
import tomllib

import numpy as np
import pandas as pd
import pypsa

# carrier groups of PyPSA-Eur mapped to our k fields (power capacities, MW)
GROUPS = {
    "onwind": [("Generator", ["onwind"])],
    "solar": [("Generator", ["solar", "solar-hsat", "solar rooftop"])],
    "offwind": [("Generator", ["offwind-ac", "offwind-dc", "offwind-float"])],
    "gas": [("Generator", ["CCGT", "OCGT"])],
    "battery": [("Link", ["battery discharger"])],
    "H2": [("Link", ["H2 Fuel Cell"])],
}
# HiGHS options of the second attempt when a solve does not end optimal (as in src/lp_baseline.jl),
# and of the third: the interior point with crossover, for a solve whose interior point stops just
# short of the tolerances ("unknown"; H11b's offwind maximum at 2 %: relative P-D error 1.6e-5)
FALLBACK = {"solver": "ipx", "presolve": "off"}
CROSSOVER = {"solver": "ipm", "run_crossover": "on"}
NOM = {"Generator": "p_nom", "Link": "p_nom", "StorageUnit": "p_nom", "Store": "e_nom"}


def log(*a):
    print(*a, flush=True)


def expand(s):
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), s)


def toml_dump(d, path):
    """Minimal TOML writer (nested dicts of scalars and lists)."""

    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            v = float(v)
            return "nan" if np.isnan(v) else ("inf" if np.isinf(v) else repr(v))
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'

    def key(k):
        return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else '"' + k + '"'

    lines = []

    def emit(d, prefix):
        for k, v in d.items():
            if not isinstance(v, dict):
                lines.append(f"{key(k)} = {val(v)}")
        for k, v in d.items():
            if isinstance(v, dict):
                p = prefix + [key(k)]
                lines.append("")
                lines.append("[" + ".".join(p) + "]")
                emit(v, p)

    emit(d, [])
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def average_every_nhours(n, offset):
    """Block means of all time series, snapshot weightings summed (PyPSA-Eur's prepare_network)."""
    if offset in ("1h", "1H"):
        return n
    m = n.copy(snapshots=[])
    w = n.snapshot_weightings.resample(offset).sum()
    m.set_snapshots(w.index)
    m.snapshot_weightings = w
    for c in n.components:
        if not c.dynamic:
            continue
        mc = m.components[c.name]
        for attr, df in c.dynamic.items():
            if not df.empty:
                mc.dynamic[attr] = df.resample(offset).mean()
    return m


def add_co2_price(n, price):
    """A CO2 price (EUR/t) in the generators' marginal costs (emissions per MWh of fuel / efficiency)."""
    em = n.generators.carrier.map(n.carriers.co2_emissions).fillna(0.0)
    n.generators["marginal_cost"] += price * em / n.generators.efficiency


def add_battery_constraints(n, snapshots=None):
    """PyPSA-Eur's charger–discharger ratio (solve_network.py `add_battery_constraints`): for every
    battery, charger p_nom = efficiency x discharger p_nom. Pairs are matched by their battery bus
    (the charger's bus1, the discharger's bus0), not by the order of the index."""
    L = n.links
    ch = L.index[(L.carrier == "battery charger") & L.p_nom_extendable]
    dis = L.index[(L.carrier == "battery discharger") & L.p_nom_extendable]
    if len(ch) == 0 and len(dis) == 0:
        return
    by_bus = pd.Series(dis, index=L.loc[dis, "bus0"].values)
    pair = by_bus.reindex(L.loc[ch, "bus1"].values)
    if len(ch) != len(dis) or pair.isna().any() or not by_bus.index.is_unique:
        sys.exit(f"battery constraint: {len(ch)} extendable chargers and {len(dis)} dischargers do not pair by bus")
    p = n.model["Link-p_nom"]
    dim = p.dims[0]
    eff = pd.Series(L.loc[pair.values, "efficiency"].values, index=pd.Index(ch, name=dim)).to_xarray()
    dterm = (p.loc[pair.values] * 1.0).assign_coords({dim: ch.values})      # the discharger, relabelled
    n.model.add_constraints(p.loc[ch] - eff * dterm == 0, name="Link-charger_ratio")


def mga(n, weights, sense, slack, solver_options):
    """PyPSA's `optimize_mga` (pypsa 1.4.0) step by step, with the battery constraint in the model:
    the cost model, the budget objective + fixed <= (1 + slack) x the solved optimum's cost, the
    alternative objective."""
    n.optimize.create_model(**pypsa.options.params.optimize.model_kwargs.copy())
    add_battery_constraints(n)
    n.optimize._add_near_opt_constraint(False, slack)
    s = 1 if sense == "min" else -1
    n.model.objective = n.optimize.build_linexpr_from_weights(weights, model=n.model) * s
    return n.optimize.solve_model(solver_name="highs", solver_options=solver_options)


def scope(n, cfg):
    """Configure the composed network to our scope (validation.md §2.2)."""
    if not cfg.get("line_expansion", False):
        n.lines["s_nom_extendable"] = False
        dc = n.links.carrier == "DC"
        n.links.loc[dc, "p_nom_extendable"] = False
    co2 = cfg.get("co2", "cap")
    if co2 not in ("cap", "dual") and "CO2Limit-upper" in n.global_constraints.index:
        n.remove("GlobalConstraint", "CO2Limit-upper")
    if isinstance(co2, (int, float)) and not isinstance(co2, bool):
        add_co2_price(n, co2)
    cs = float(cfg.get("load_shedding", 3000.0))
    if cs > 0:
        n.add("Carrier", "load shedding")
        peak = n.loads_t.p_set.T.groupby(n.loads.bus).sum().T.max().reindex(n.buses.index).fillna(0.0)
        buses = n.buses.index[n.buses.carrier == "AC"] if "carrier" in n.buses else n.buses.index
        n.add("Generator", buses + " load shedding", bus=buses, carrier="load shedding",
              p_nom=(2 * peak[buses] + 1.0).values, marginal_cost=cs)
    return n


def group_index(n, g, extendable_only):
    """(component, index) pairs of a carrier group."""
    out = []
    for comp, carriers in GROUPS[g]:
        df = n.static(comp)
        sel = df.carrier.isin(carriers)
        if extendable_only:
            sel &= df[NOM[comp] + "_extendable"]
        out.append((comp, df.index[sel]))
    return out


def capacities(n):
    """Optimal capacity per group, total and per country (MW)."""
    country = n.buses.country if "country" in n.buses else pd.Series("all", index=n.buses.index)
    tot, byc = {}, {}
    for g in GROUPS:
        s = pd.Series(0.0, index=sorted(country.unique()))
        for comp, idx in group_index(n, g, False):
            df = n.static(comp)
            col = NOM[comp] + "_opt"
            bus = df.loc[idx, "bus" if comp != "Link" else "bus1" if g in ("battery", "H2") else "bus0"]
            s = s.add(df.loc[idx, col].groupby(bus.map(country)).sum(), fill_value=0.0)
        tot[g] = float(s.sum())
        byc[g] = {k: float(v) for k, v in s.items()}
    return tot, byc


class StageClock:
    """Wall and CPU time per stage, appended to stages.csv in the run directory (hpc/cost_table.jl):
    attempt, stage, wall_s, cpu_s (this process, all threads), cpus (allocated), threads, start, end."""

    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.path = os.path.join(out, "stages.csv")
        if not os.path.exists(self.path):
            with open(self.path, "w") as f:
                f.write("attempt,stage,wall_s,cpu_s,cpus,threads,start,end\n")
        self.attempt = int(os.environ.get("ESM_ATTEMPT", "0"))
        self.cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", str(os.cpu_count())))
        self.threads = int(os.environ.get("ESM_LP_THREADS", "0") or 0)
        self.wall, self.cpu, self.start = time.time(), time.process_time(), time.strftime("%Y-%m-%dT%H:%M:%S")

    def stage(self, name):
        w, u, e = time.time(), time.process_time(), time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.path, "a") as f:
            f.write(f"{self.attempt},{name.replace(',', ';')},{w - self.wall:.3f},{u - self.cpu:.3f},"
                    f"{self.cpus},{self.threads},{self.start},{e}\n")
        self.wall, self.cpu, self.start = w, u, e


def main():
    cfgpath = sys.argv[1]
    with open(cfgpath, "rb") as f:
        cfg = tomllib.load(f)
    opts = {}
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        if k not in ("resolution", "eps", "carriers", "senses", "time_limit") or not v:
            sys.exit(f"argument {a}: expected resolution=, eps=, carriers=, senses= or time_limit=")
        opts[k] = v
    out = os.path.dirname(cfg.get("out", "results/pypsa/out.h5")) or "."
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault("ESM_PYPSA_EUR", os.path.join(os.environ.get("ESM_PROJ", "."), "external", "pypsa-eur"))
    path = expand(cfg.get("network", "${ESM_PYPSA_EUR}/resources/esm256/networks/composed_2050.nc"))
    res = opts.get("resolution", cfg.get("resolution", "24h"))
    eps = [float(x) for x in opts["eps"].split(",")] if "eps" in opts else []
    groups = list(GROUPS) if opts.get("carriers", "all") == "all" else opts["carriers"].split(",")
    for g in groups:
        if g not in GROUPS:
            sys.exit(f"carrier group {g}: one of {list(GROUPS)}")
    senses = opts.get("senses", "min,max").split(",")
    if not senses or any(x not in ("min", "max") for x in senses):
        sys.exit(f"senses={opts['senses']}: min, max or min,max")
    solver_options = {"solver": "ipm", "run_crossover": "off"}
    if os.environ.get("ESM_LP_THREADS"):
        solver_options["threads"] = int(os.environ["ESM_LP_THREADS"])
    if "time_limit" in opts:
        solver_options["time_limit"] = float(opts["time_limit"])

    t0 = time.time()
    clock = StageClock(out)
    n = pypsa.Network(path)
    n = average_every_nhours(n, res)
    if "snapshots" in cfg:
        n.set_snapshots(n.snapshots[: int(cfg["snapshots"])])
    n = scope(n, cfg)
    log(f"PyPSA baseline: {path}, {len(n.buses)} buses, {len(n.snapshots)} snapshots at {res}, "
        f"co2 {cfg.get('co2', 'cap')}, eps {eps}, groups {groups}, HiGHS {solver_options}")

    # ---- the optimum
    clock.stage("setup")
    tb = time.time()
    def optimum():
        status, cond = n.optimize(solver_name="highs", solver_options=solver_options,
                                  extra_functionality=add_battery_constraints)
        for fb, what in ((FALLBACK, "IPX without presolve"), (CROSSOVER, "the interior point with crossover")):
            if cond == "optimal":             # HiPO's tolerance check after postsolve: retry
                break
            log(f"optimum: {status} {cond}; repeating with {what}")
            status, cond = n.optimize.solve_model(solver_name="highs", solver_options={**solver_options, **fb})
        if cond != "optimal":
            sys.exit(f"optimum: {status} {cond}")
        return status, cond
    status, cond = optimum()
    dual = {}
    if cfg.get("co2", "cap") == "dual":       # the cap's dual as the price, then the optimum at that price
        p = float(-n.global_constraints.mu["CO2Limit-upper"])
        st0 = n.statistics
        dual = {"co2_dual_eur_per_t": p, "cap_total_cost_eur_per_a": float(st0.capex().sum() + st0.opex().sum()),
                "cap_objective_eur_per_a": float(n.objective + n.objective_constant), "seconds_cap_optimum": time.time() - tb}
        log(f"co2 dual: the cap optimum's CO2 price {p:.4f} EUR/t (total {dual['cap_total_cost_eur_per_a']:.6e} EUR/a, "
            f"{dual['seconds_cap_optimum']:.0f} s); solving again with that price instead of the cap")
        n.remove("GlobalConstraint", "CO2Limit-upper")
        add_co2_price(n, p)
        status, cond = optimum()
    t_opt = time.time() - tb
    clock.stage("optimum")
    st = n.statistics
    capex, opex = float(st.capex().sum()), float(st.opex().sum())
    fixed = float(st.installed_capex().sum())
    total = capex + opex                       # PyPSA's MGA reference cost
    co2p = float(-n.global_constraints.mu.get("CO2Limit-upper", np.nan)) if "mu" in n.global_constraints else np.nan
    if dual:
        co2p = dual["co2_dual_eur_per_t"]
    tot, byc = capacities(n)
    m = n.model
    gen = n.generators_t.p.T.groupby(n.generators.carrier).sum().T
    w = n.snapshot_weightings.generators
    energy = {c: float((gen[c] * w).sum()) for c in gen.columns}
    summ = {
        "commit": os.environ.get("ESM_COMMIT", ""), "run_id": os.environ.get("ESM_RUN_ID", ""),
        "config": cfgpath, "network": path, "args": " ".join(sys.argv[2:]), "resolution": res,
        "buses": len(n.buses), "snapshots": len(n.snapshots), "co2": str(cfg.get("co2", "cap")),
        "status": f"{status} {cond}", "objective_eur_per_a": float(n.objective + n.objective_constant),
        "capex_eur_per_a": capex, "opex_eur_per_a": opex, "fixed_capex_eur_per_a": fixed,
        "total_cost_eur_per_a": total, "co2_price_eur_per_t": co2p,
        "shed_MWh": energy.get("load shedding", 0.0),
        "energy_MWh": energy,
        "lp_variables": int(m.nvars), "lp_constraints": int(m.ncons),
        "lp_threads": os.environ.get("ESM_LP_THREADS", ""),
        "seconds_setup": tb - t0, "seconds_optimum": t_opt,
        "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "capacity": {g: {"total_MW": tot[g], "by_country_MW": byc[g]} for g in GROUPS},
        **dual,
    }
    toml_dump(summ, os.path.join(out, "summary_pypsa.toml"))
    with open(os.path.join(out, "capacity_pypsa.csv"), "w") as f:
        f.write("carrier,country,MW\n")
        for g in GROUPS:
            for c, v in byc[g].items():
                f.write(f"{g},{c},{v}\n")
    log(f"optimum: total {total:.6e} EUR/a (objective {summ['objective_eur_per_a']:.6e}), CO2 price {co2p:.1f}, "
        f"{m.nvars} variables, {m.ncons} constraints  [{t_opt:.0f} s]")
    if not eps:
        return 0

    # ---- MGA (PyPSA's optimize_mga; resumable through mga_pypsa.csv)
    mpath, cpath = os.path.join(out, "mga_pypsa.csv"), os.path.join(out, "mga_capacity_pypsa.csv")
    head = "eps,target,sense,status,cost_eur,cost_rel_excess,total_MW,seconds\n"
    done, rows = set(), {}
    if os.path.exists(mpath):
        for line in open(mpath).read().splitlines()[1:]:
            c = line.split(",")
            if len(c) == 8:
                rows[(float(c[0]), c[1], c[2])] = c
        done = set(rows)
        keep = [l for l in open(cpath).read().splitlines()[1:]
                if len(l.split(",")) == 6 and (float(l.split(",")[0]), l.split(",")[1], l.split(",")[2]) in done] \
            if os.path.exists(cpath) else []
        with open(cpath, "w") as f:
            f.write("eps,target,sense,carrier,country,MW\n" + "".join(l + "\n" for l in keep))
        log(f"MGA: resuming, {len(done)} solves done")
    else:
        open(mpath, "w").write(head)
        open(cpath, "w").write("eps,target,sense,carrier,country,MW\n")
    # PyPSA's own optimize_mga for every extreme, each on a copy of the solved optimum (its budget
    # is taken from the statistics of the network's current solution, so every call must start from
    # the optimum; a reused network would drift to the previous extreme's cost)
    stop = cfg.get("stop_file", "")
    n_opt = n
    n_opt.model.solver_model = None            # PyPSA refuses to copy a network with an attached solver model
    for e in eps:
        for g in groups:
            weights = {}
            for comp, idx in group_index(n_opt, g, True):
                if len(idx):
                    weights.setdefault(comp, {})[NOM[comp]] = pd.Series(1.0, index=idx)
            for sense in senses:
                if (e, g, sense) in done:
                    continue
                tb = time.time()
                nm = None
                if not weights:
                    stt, cc = "ok", "no extendable units"
                else:
                    tries = [(solver_options, "IPX without presolve"), ({**solver_options, **FALLBACK},
                             "the interior point with crossover"), ({**solver_options, **CROSSOVER}, None)]
                    for so, nxt in tries:
                        nm = n_opt.copy()
                        nm._objective, nm._objective_constant = n_opt._objective, n_opt._objective_constant
                        stt, cc = mga(nm, weights, sense, e, so)
                        if cc == "optimal":
                            break
                        log(f"  eps {e:.3f} {g} {sense}: {stt}:{cc}; repeating with {nxt}" if nxt
                            else f"  eps {e:.3f} {g} {sense}: {stt}:{cc} with every attempt")
                ok = cc == "optimal" or not weights
                # the cost of the solution in PyPSA's convention (capex + opex, fixed costs included)
                if ok and nm is not None:
                    c_ = float(nm.statistics.capex().sum() + nm.statistics.opex().sum())
                    tt, bc = capacities(nm)
                elif ok:
                    c_, tt, bc = total, tot, byc
                else:
                    c_, tt, bc = np.nan, {k: np.nan for k in GROUPS}, {k: {} for k in GROUPS}
                with open(cpath, "a") as f:
                    for gg in GROUPS:
                        for c, v in bc[gg].items():
                            f.write(f"{e},{g},{sense},{gg},{c},{v}\n")
                row = [str(e), g, sense, f"{stt}:{cc}", str(c_), str(c_ / total - 1), str(tt[g]), f"{time.time() - tb:.1f}"]
                with open(mpath, "a") as f:
                    f.write(",".join(row) + "\n")
                rows[(e, g, sense)] = row
                clock.stage(f"mga eps={e} {g} {sense}")
                del nm
                log(f"  eps {e:.3f} {g:8s} {sense}  {stt}:{cc}  total {tt[g]:.4e} MW (optimum {tot[g]:.4e})  "
                    f"cost +{100 * (c_ / total - 1):.4f} %  [{time.time() - tb:.0f} s]")
                if stop and os.path.exists(stop):          # the wrapper's stop file (SIGTERM, time limit)
                    os.remove(stop)
                    log(f"stop file: exiting with 75 after {len(rows)} MGA solves (the sweep resumes on restart)")
                    return 75
    env = {}
    for e in eps:
        env[f"eps_{e:g}"] = {g: {**{f"{x}_MW": float(rows[(e, g, x)][6]) for x in senses},
                                 "optimum_MW": tot[g], "status": [rows[(e, g, x)][3] for x in senses]}
                             for g in groups}
    toml_dump({"total_cost_eur_per_a": total, "eps": eps, "resolution": res, "envelope": env,
               "seconds_total": time.time() - t0,
               "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
              os.path.join(out, "summary_mga_pypsa.toml"))
    log(f"MGA done [{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
