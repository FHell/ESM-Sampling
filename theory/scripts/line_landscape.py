"""theory/13 §13.6 question 1: how rough is the yearly cost over the line capacities on the real 40-node grid?

Joint capacity expansion and dispatch as linear programs over D days of S steps each (one weather year), impedances following the
line capacities: flow = k (theta_i - theta_j) / l, |theta_i - theta_j| <= l. V(k) = capital of the lines + least cost of all else
(gas, wind, solar and battery capacities, dispatch), a linear program at given k.
From several starts: (a) descent of V by linear programs with the full linearisation of k * angle and a trust region;
(b) PyPSA's iteration (impedances fixed, optimise, update). Then V along the straight lines between the end points of (a).
Left out against the model: hydrogen stores, line losses, and storage over more than a day (reservoirs have a yearly budget).

usage: line_landscape.py [days] [steps per day] [processes] [iterations] [out.json] [--time] [--rating=0.7] [--sites]
--rating: usable share of the line ratings; --sites: wind, solar and batteries fixed at the optimum for lines three times as large
--freeze=FILE: at random line capacities around the optimum in FILE, the cost with following impedances against impedances frozen at
the optimum, and the convexity of the former between these points
"""
import json
import sys
import time
from multiprocessing import Pool
import h5py
import highspy
import numpy as np
import scipy.sparse as sp

YEAR, CSHED, CDUMP, EUR_KM, KMAX = 2013, 3000., 5., 55.806, 3.0     # EUR/MW km a: PyPSA-Eur's HVAC overhead line, 2050 table
INF = highspy.kHighsInf


class Grid:
    def __init__(g, D, S, path="data/processed/model.h5"):
        rating = float(next((a[9:] for a in sys.argv if a.startswith("--rating=")), 1))
        M = h5py.File(path); n = M["network"]; G = M["generators"]; H = M["storage"]; W = M["weather"]
        txt = lambda a: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a[()]])
        ints = lambda a: a[()].astype(int)
        g.N = N = n["x"].shape[0]; g.T = T = D * S; g.D, g.S = D, S
        g.i, g.j = ints(n["line_bus0"]), ints(n["line_bus1"]); g.k0 = n["line_s"][()] * rating; g.L = len(g.k0)
        g.ell = g.k0 / n["line_b"][()]; g.ell = g.ell / np.median(g.ell)
        g.cap = EUR_KM * n["line_length"][()] / rating            # k: usable MW
        g.li, g.lj, g.lk, g.le = ints(n["link_bus0"]), ints(n["link_bus1"]), n["link_cap"][()], n["link_eta"][()]
        yr = int(np.where(M.attrs["years"] == YEAR)[0][0]); h = 24 // S; days = np.round((np.arange(D) + .5) * 365 / D - .5).astype(int)
        def series(name, full):
            x = W[name]["data"][yr].reshape(365, S, h, -1).mean(2)[days].reshape(T, -1); o = np.zeros((T, N)) + full
            o[:, W[name]["nodes"][()].astype(int)] = x; return o
        g.dt = 8760. / T; c = txt(G["carrier"]); b = ints(G["bus"])
        g.load = series("load", 0.)
        g.ren = []                                          # (nodes, capex, kbar, availability)
        for q in ("onwind", "offwind", "solar"):
            u = c == q; g.ren.append((b[u], G["capex"][()][u], G["kbar"][()][u], series(q, 0.)[:, b[u]]))
        u = c == "gas"; g.gas = (b[u], G["capex"][()][u], G["mc"][()][u], G["kbar"][()][u])
        u = np.isin(c, ("nuclear", "ror")); g.fix = (b[u], (G["k"][()] * G["avail"][()])[u], G["mc"][()][u])
        c = txt(H["carrier"]); b = ints(H["bus"]); f = lambda k, u: H[k][()][u]
        u = c == "battery"; g.bat = (b[u], f("capex", u), f("hours", u), f("eta_in", u), f("eta_out", u), f("kbar", u))
        u = c == "PHS"; g.phs = (b[u], f("k", u), f("hours", u), f("eta_in", u), f("eta_out", u))
        u = c == "hydro"; g.hyd = (b[u], f("k", u), f("inflow", u), f("eta_out", u))
        g.build()
        if "--sites" in sys.argv:
            x = g.solve(KMAX * g.k0)[3]
            for q in ("K0", "K1", "K2", "Kbat"): v = np.clip(x[g.col[q]], 0, g.hi[g.col[q]]); g.lo[g.col[q]] = g.hi[g.col[q]] = v

    def build(g):
        """columns per step in blocks; the only entries that depend on the line capacities are those of rows `law`"""
        T, N = g.T, g.N; cols, cost, lo, hi = 0, [], [], []; g.col = {}
        def var(name, shape, c, l, h):
            nonlocal cols
            m = int(np.prod(shape)); g.col[name] = cols + np.arange(m).reshape(shape); cols += m
            for v, L in ((c, cost), (l, lo), (h, hi)): L.append(np.broadcast_to(np.asarray(v, float), shape).ravel())
        dt = g.dt; b = lambda x: len(x[0])
        var("th", (T, N), 0, -INF, INF); var("f", (T, g.L), 0, -INF, INF)
        var("lf", (T, len(g.li)), .01 * dt, 0, g.lk); var("lb", (T, len(g.li)), .01 * dt, 0, g.lk)
        var("gas", (T, b(g.gas)), g.gas[2] * dt, 0, INF); var("fix", (T, b(g.fix)), g.fix[2] * dt, 0, g.fix[1])
        var("shed", (T, N), CSHED * dt, 0, INF); var("dump", (T, N), CDUMP * dt, 0, INF)
        var("bc", (T, b(g.bat)), .01 * dt, 0, INF); var("bd", (T, b(g.bat)), .01 * dt, 0, INF); var("be", (T, b(g.bat)), 0, 0, INF)
        var("pc", (T, b(g.phs)), .01 * dt, 0, g.phs[1]); var("pd", (T, b(g.phs)), .01 * dt, 0, g.phs[1])
        var("pe", (T, b(g.phs)), 0, 0, g.phs[1] * g.phs[2]); var("hy", (T, b(g.hyd)), .01 * dt, 0, g.hyd[1])
        var("Kgas", (b(g.gas),), g.gas[1], 0, g.gas[3]); var("Kbat", (b(g.bat),), g.bat[1], 0, g.bat[5])
        for q, r in enumerate(g.ren): var(f"K{q}", (len(r[0]),), r[1], 0, r[2])
        var("dk", (g.L,), g.cap, 0, 0)                       # change of the line capacities: bounds set per problem
        C = g.col; I, J, A, rl, rh = [], [], [], [], []; rows = 0; g.row = {}
        def row(name, shape, l, h):
            nonlocal rows
            m = int(np.prod(shape)); g.row[name] = rows + np.arange(m).reshape(shape); rows += m
            rl.append(np.broadcast_to(np.asarray(l, float), shape).ravel()); rh.append(np.broadcast_to(np.asarray(h, float), shape).ravel())
            return g.row[name]
        def put(r, c, a):
            r, c, a = np.broadcast_arrays(r, c, a); I.append(r.ravel()); J.append(c.ravel()); A.append(a.ravel().astype(float))
        t = np.arange(T)[:, None]; B = row("bal", (T, N), g.load, g.load)
        put(B[:, g.i], C["f"], -1); put(B[:, g.j], C["f"], 1)
        put(B[:, g.li], C["lf"], -1); put(B[:, g.lj], C["lf"], g.le); put(B[:, g.lj], C["lb"], -1); put(B[:, g.li], C["lb"], g.le)
        for nm, s, x in (("gas", 1, g.gas), ("fix", 1, g.fix), ("bc", -1, g.bat), ("bd", 1, g.bat), ("pc", -1, g.phs), ("pd", 1, g.phs), ("hy", 1, g.hyd)):
            put(B[:, x[0]], C[nm], s)
        put(B, C["shed"], 1); put(B, C["dump"], -1)
        for q, r in enumerate(g.ren): put(B[:, r[0]], C[f"K{q}"][None], r[3])
        for nm, K in (("gas", "Kgas"), ("bc", "Kbat"), ("bd", "Kbat")): R = row("u" + nm, C[nm].shape, -INF, 0); put(R, C[nm], 1); put(R, C[K][None], -1)
        R = row("ube", C["be"].shape, -INF, 0); put(R, C["be"], 1); put(R, C["Kbat"][None], -g.bat[2])
        prev = (np.arange(T).reshape(g.D, g.S)[:, np.r_[g.S - 1, 0:g.S - 1]]).ravel(); hs = 24. / g.S          # storage cyclic in each day
        for e, c, d, x in (("be", "bc", "bd", g.bat), ("pe", "pc", "pd", g.phs)):
            R = row("s" + e, C[e].shape, 0, 0); put(R, C[e], 1); put(R, C[e][prev], -1); put(R, C[c], -hs * x[3]); put(R, C[d], hs / x[4])
        R = row("hyd", (b(g.hyd),), -INF, g.hyd[1] * g.hyd[2] * g.hyd[3] * T); put(R[None], C["hy"], 1)
        R = row("ang", (T, g.L), -g.ell, g.ell); put(R, C["th"][:, g.i], 1); put(R, C["th"][:, g.j], -1)
        R = row("cap", (T, g.L), -INF, INF); put(R, C["f"], 1); put(R, C["dk"][None], -1)                     # used by PyPSA's version only
        R = row("cam", (T, g.L), -INF, INF); put(R, C["f"], -1); put(R, C["dk"][None], -1)
        g.law = row("law", (T, g.L), 0, 0); put(g.law, C["f"], 1)                                              # flow - k angle / l - phi0 dk = 0
        g.fixed = (np.concatenate(I), np.concatenate(J), np.concatenate(A)); g.shape = (rows, cols)
        g.cost, g.lo, g.hi = map(np.concatenate, (cost, lo, hi)); g.rl, g.rh = np.concatenate(rl), np.concatenate(rh)

    def solve(g, k, phi0=None, box=None, pypsa=False):
        """V(k) and the utilisations; with phi0, box: dk free in the box, products linearised at (k, phi0); pypsa: impedances of k,
        capacities k0 + dk free"""
        C = g.col; t = np.arange(g.T); I, J, A = g.fixed; w = np.broadcast_to(k / g.ell, g.law.shape); add = [(g.law, C["th"][:, g.i], -w), (g.law, C["th"][:, g.j], w)]
        if phi0 is not None: add.append((g.law, np.broadcast_to(C["dk"], g.law.shape), -phi0))
        I = np.concatenate([I] + [a[0].ravel() for a in add]); J = np.concatenate([J] + [a[1].ravel() for a in add]); A = np.concatenate([A] + [a[2].ravel() for a in add])
        m = sp.csc_matrix((A, (I, J)), shape=g.shape); lo, hi, rl, rh = g.lo.copy(), g.hi.copy(), g.rl.copy(), g.rh.copy()
        if box is not None: lo[C["dk"]], hi[C["dk"]] = box
        if pypsa is not False:
            lo[C["dk"]], hi[C["dk"]] = (0, (KMAX - 1) * g.k0) if pypsa is True else (pypsa - g.k0,) * 2; rl[g.row["ang"]] = -INF; rh[g.row["ang"]] = INF
            rh[g.row["cap"]] = g.k0; rh[g.row["cam"]] = g.k0
        lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = g.shape[1], g.shape[0]; scale = 1e-6
        lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_ = g.cost * scale, lo, hi, rl, rh
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = m.indptr, m.indices, m.data
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1); h.setOptionValue("solver", "ipm")
        h.setOptionValue("run_crossover", "off"); h.setOptionValue("ipm_optimality_tolerance", 1e-8)
        h.passModel(lp); h.run(); st = h.getModelStatus()
        assert st == highspy.HighsModelStatus.kOptimal, st
        x = np.array(h.getSolution().col_value); base = g.cap @ (k - g.k0)
        dk = x[C["dk"]]; phi = (x[C["th"][:, g.i]] - x[C["th"][:, g.j]]) / g.ell
        val = h.getInfo().objective_function_value + (0 if pypsa is not False else base * scale)                           # MEUR a year
        return val, phi, dk, x


def descend(g, k, iters, log):
    """trust region: accept a step of the linearised problem if V falls by a tenth of the forecast"""
    r = .5; V, phi, _, _ = g.solve(k); tr = [V]
    for it in range(iters):
        box = (np.maximum(g.k0, k - r * g.k0) - k, np.minimum(KMAX * g.k0, k + r * g.k0) - k)
        P, _, dk, _ = g.solve(k, phi, box); kn = np.clip(k + dk, g.k0, KMAX * g.k0); Vn, pn, _, _ = g.solve(kn); gain, hope = V - Vn, V - P
        if gain > .1 * hope: k, V, phi = kn, Vn, pn; r = min(1., r * (1.5 if gain > .6 * hope else 1.))
        else: r *= .4
        tr.append(V)
        if hope < 1. or r < 2e-3: break                      # forecast gain below 1 MEUR a year
    return k, V, tr


def pypsa(g, k, iters):
    for it in range(iters):
        _, _, dk, _ = g.solve(k, pypsa=True); kn = g.k0 + dk; d = np.sqrt(np.mean((kn - k)**2)) / kn.mean(); k = kn
        if d < 1e-3: break
    return k, g.solve(k)[0], it + 1


def start(g, name):
    rng = np.random.default_rng(sum(map(ord, name)))
    if name == "today": return g.k0.copy()
    if name == "all x3": return KMAX * g.k0
    if name == "all x2": return 2 * g.k0
    if name.startswith("half"): return g.k0 * np.where(rng.random(g.L) < .5, KMAX, 1.)
    return g.k0 * np.exp(rng.random(g.L) * np.log(KMAX))


def work(a):
    kind, D, S, x, iters = a; g = work.g if hasattr(work, "g") and (work.g.D, work.g.S) == (D, S) else Grid(D, S); work.g = g; t = time.time()
    if kind == "descend": k, V, tr = descend(g, start(g, x), iters, x); r = dict(start=x, V=V, k=k.tolist(), trace=tr, start_k=start(g, x).tolist())
    elif kind == "pypsa": k, V, n = pypsa(g, start(g, x), 12); r = dict(start=x, V=V, k=k.tolist(), rounds=n)
    elif kind == "frozen": r = dict(V=g.solve(np.array(x[0]), pypsa=np.array(x[1]))[0])
    else: r = dict(V=g.solve(np.array(x))[0])
    r["kind"], r["s"] = kind, time.time() - t
    if kind not in ("point", "frozen"): print(f"   {kind:8s} from {x:8s}: V {r['V']:10.1f} MEUR/a, {r['s']:.0f} s", flush=True)
    return r


if __name__ == "__main__":
    ar = [a for a in sys.argv[1:] if not a.startswith("--")]; D, S, P, IT = (int(a) for a in (ar + ["8", "4", "8", "25"][len(ar):])[:4])
    out = ar[4] if len(ar) > 4 else "results/theory/line_landscape.json"
    if "--time" in sys.argv:
        g = Grid(D, S); print("rows, columns", g.shape)
        for nm, k in (("today", g.k0), ("x3", 3 * g.k0)):
            t = time.time(); V, phi, _, x = g.solve(k); C = g.col
            print(nm, f"V {V:.0f} MEUR/a, {time.time() - t:.1f} s; lines at their limit {(abs(phi) > .999).mean():.3f}; GW gas {x[C['Kgas']].sum() / 1e3:.0f},"
                  f" on {x[C['K0']].sum() / 1e3:.0f}, off {x[C['K1']].sum() / 1e3:.0f}, solar {x[C['K2']].sum() / 1e3:.0f}, battery {x[C['Kbat']].sum() / 1e3:.0f}; shed {x[C['shed']].sum() * g.dt / 1e6:.3f} TWh")
        t = time.time(); r = g.solve(g.k0, phi * 0 + g.solve(g.k0)[1], (0 * g.k0, .5 * g.k0)); print("linearised step", f"{time.time() - t:.1f} s, forecast {r[0]:.0f}")
        t = time.time(); r = g.solve(g.k0, pypsa=True); print("PyPSA step", f"{time.time() - t:.1f} s, value {r[0]:.0f}, added TW km {(r[2] * h5py.File('data/processed/model.h5')['network/line_length'][()]).sum() / 1e6:.0f}")
        sys.exit()
    fz = [a[9:] for a in sys.argv if a.startswith("--freeze=")]
    if fz:
        g = Grid(D, S); ks = np.array(min(json.load(open(fz[0]))["ends"], key=lambda r: r["V"])["k"]); rng = np.random.default_rng(5)
        with Pool(P) as pool:
            for sd in (.1, .3):
                X = np.clip(ks * np.exp(sd * rng.normal(size=(12, g.L))), g.k0, KMAX * g.k0); mid = (X[::2] + X[1::2]) / 2
                r = pool.map(work, [("point", D, S, x.tolist(), 0) for x in [ks, *X, *mid]] + [("frozen", D, S, (ks.tolist(), x.tolist()), 0) for x in [ks, *X]], chunksize=1)
                v = np.array([q["V"] for q in r]); V0, V, Vm, F0, F = v[0], v[1:13], v[13:19], v[19], v[20:]
                print(f"line capacities spread by {sd:.0%}: cost above the optimum {(V - V0).min():.0f} to {(V - V0).max():.0f} MEUR/a (at the optimum itself frozen - following {F0 - V0:+.2f})")
                print(f"   frozen - following: mean {(F - V).mean():+.1f}, standard deviation {(F - V).std():.1f}, range {(F - V).min():+.1f} to {(F - V).max():+.1f} MEUR/a")
                print("   mean of two ends - cost half way (< 0 would mean not convex):", np.round((V[::2] + V[1::2]) / 2 - Vm, 1), flush=True)
        sys.exit()
    names = ["today", "all x3", "all x2", "half 1", "half 2", "half 3", "random 1", "random 2"]
    jobs = [("descend", D, S, n, IT) for n in names] + [("pypsa", D, S, n, IT) for n in ("today", "all x3", "half 1", "random 1")]
    with Pool(P) as pool:
        print(f"{D} days of {S} steps", *[a for a in sys.argv if a.startswith("--")]); res = pool.map(work, jobs, chunksize=1); de = [r for r in res if r["kind"] == "descend"]; py = [r for r in res if r["kind"] == "pypsa"]
        ends = de + [min(py, key=lambda r: r["V"])]; best = min(range(len(de)), key=lambda i: de[i]["V"]); s = np.linspace(0, 1, 7)[1:-1]
        pairs = [(best, i) for i in range(len(ends)) if i != best] + [(a, (a + 3) % len(de)) for a in range(len(de)) if best not in (a, (a + 3) % len(de))][:1]
        pts = [("point", D, S, ((1 - x) * np.array(ends[a]["k"]) + x * np.array(ends[b]["k"])).tolist(), 0) for a, b in pairs for x in s]
        v = np.array([r["V"] for r in pool.map(work, pts, chunksize=1)]).reshape(len(pairs), -1)
    k0 = Grid(D, S).k0; K = np.array([r["k"] for r in ends])
    print("\nend points: V above the best, MEUR/a; added capacity, GW; largest difference to the best on one line, GW")
    for i, r in enumerate(ends): print(f"  {r['kind']:8s} {r['start']:8s} {r['V'] - ends[best]['V']:8.2f} {(K[i] - k0).sum() / 1e3:8.1f} {abs(K[i] - K[best]).max() / 1e3:7.2f}   s {r['s']:.0f}")
    print("PyPSA's iteration:", [(r["start"], round(r["V"] - ends[best]["V"], 2), r["rounds"]) for r in py])
    print("along straight lines: hump above the higher end, MEUR/a (1/beta_k = 25)")
    for (a, b), x in zip(pairs, v): print(f"  {ends[a]['kind'][:4]} {ends[a]['start']:8s} - {ends[b]['kind'][:4]} {ends[b]['start']:8s} {max(0, x.max() - max(ends[a]['V'], ends[b]['V'])):8.2f}")
    json.dump(dict(ends=ends, pypsa=py, pairs=pairs, V=v.tolist(), D=D, S=S), open(out, "w"))
