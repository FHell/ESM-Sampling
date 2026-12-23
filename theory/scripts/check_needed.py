#!/usr/bin/env python3
"""Is the factor at the limits needed for the 40-node dispatch?  c(f) = Var f / E[∇fᵀ G⁻¹ ∇f] at b = 0 (theory/08_full_model.md §8.5).

Var f from the history of the equilibrium run (H31, 40 nodes, 4 chains), G = Σ a aᵀ/u_a² of the whole year at its 4 last states.
Soft walls are linear programs with one more variable o ≥ 0 per wall (cost w): u₁ = slack + o, u₂ = o, o = overshoot + Exp(1/(βΔt w));
eliminated they give a aᵀ/(u₁² + u₂²). Shed and dump likewise. A linear f relaxes in about k c(f) rounds; with a factor b, c ≤ 1/b.

  OPENBLAS_NUM_THREADS=1 nice -n 19 python -I theory/scripts/check_needed.py [chains]
"""
import os
import sys
from multiprocessing import Pool
import h5py
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, os.environ.get("THEORY_SCRIPTS", __file__.rsplit("/", 1)[0]))
from check_pairs import load_case, txt, BETA, DT, T, SHED, DUMP, WALL, CASES

W = BETA * DT * WALL                                              # 1/MW, a wall's thermal scale 0.35 MW
OBS = ("Khyd", "Lhyd", "Kphs", "Lphs", "gas_TWh", "dump_TWh", "op")


def year_solver(G, nl, nx):
    """G x = f for a year that closes in a circle: the nx variables inside each step, then the levels step by step, the last step as a border."""
    ne = nl - nx; X, E = slice(0, nx), slice(nx, nl)
    blk = lambda s, t: G[s * nl:(s + 1) * nl, t * nl:(t + 1) * nl].toarray()
    D, N = [blk(t, t) for t in range(T)], [blk(t, (t + 1) % T) for t in range(T)]           # N[t]: step t with step t + 1
    assert max(np.abs(n[E, X]).max() for n in N) == 0                                        # inside variables meet e_t and e_{t+1} only
    dx = [1 / np.sqrt(np.diag(d)[X]) for d in D]
    cx = [cho_factor(d[X, X] * s[:, None] * s) for d, s in zip(D, dx)]
    inv = lambda t, y: dx[t][:, None] * cho_solve(cx[t], dx[t][:, None] * y)
    P, Q = [inv(t, D[t][X, E]) for t in range(T)], [inv(t, N[t][X, E]) for t in range(T)]
    S = [D[t][E, E] - D[t][E, X] @ P[t] - N[t - 1][X, E].T @ Q[t - 1] for t in range(T)]
    O = [N[t][E, E] - D[t][E, X] @ Q[t] for t in range(T)]
    B = np.zeros((T, ne, ne)); B[0] = O[T - 1].T; B[T - 2] = O[T - 2]                         # coupling to the border (last step)
    last, C = S[T - 1].copy(), []
    for t in range(T - 1):
        s = 1 / np.sqrt(np.diag(S[t])); f = cho_factor(S[t] * s[:, None] * s); C.append((f, s))
        if t < T - 2:
            Y = s[:, None] * cho_solve(f, s[:, None] * np.hstack([O[t], B[t]])); Yb = Y[:, ne:]
            S[t + 1] = S[t + 1] - O[t].T @ Y[:, :ne]; B[t + 1] -= O[t].T @ Yb
        else:
            Yb = s[:, None] * cho_solve(f, s[:, None] * B[t])
        last -= B[t].T @ Yb
    sl = 1 / np.sqrt(np.diag(last)); fl = cho_factor(last * sl[:, None] * sl)
    cs = lambda t, y: C[t][1][:, None] * cho_solve(C[t][0], C[t][1][:, None] * y)

    def solve(F):
        F = F.reshape(T, nl, -1); x = np.zeros_like(F)
        g = np.stack([F[t][E] - P[t].T @ F[t][X] - Q[t - 1].T @ F[t - 1][X] for t in range(T)])
        for t in range(T - 1):
            y = cs(t, g[t])
            if t < T - 2:
                g[t + 1] -= O[t].T @ y
            g[T - 1] -= B[t].T @ y
        x[T - 1][E] = sl[:, None] * cho_solve(fl, sl[:, None] * g[T - 1])
        for t in range(T - 2, -1, -1):
            x[t][E] = cs(t, g[t] - (O[t] @ x[t + 1][E] if t < T - 2 else 0) - B[t] @ x[T - 1][E])
        for t in range(T):
            x[t][X] = inv(t, F[t][X]) - P[t] @ x[t][E] - Q[t] @ x[(t + 1) % T][E]
        return x.reshape(T * nl, -1)
    return solve


def state(ch):
    c = load_case("40"); D = h5py.File("results/diag76/steps.h5")[CASES["40"][2]]
    S = h5py.File(CASES["40"][1])
    rng = np.random.default_rng(ch)
    wall = lambda s: (lambda o: (s + o)**2 + o**2)(np.maximum(-s, 0) + rng.exponential(1 / W, np.shape(s)))   # u₁² + u₂²
    two = lambda y, K: 1 / wall(y) + 1 / wall(K - y)                                                          # both ends
    cap, un = c["cap"][:, ch], D["unit_node"][:] - 1
    U = np.where(cap > 1)[0]
    b, l0, l1, lim = D["line_b"][:], D["line_bus0"][:] - 1, D["line_bus1"][:] - 1, D["line_limit_MW"][:]
    k0, k1, klim = D["link_bus0"][:] - 1, D["link_bus1"][:] - 1, D["link_limit_MW"][:]
    N = c["r"].shape[0]
    th, fl, kf = S["theta"][:, :, ch], D["sampled_line_flow_MW"][:, :, ch], D["sampled_link_flow_MW"][:, :, ch]
    comp = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(l0)), (l0, l1)), (N, N)), directed=False)[1]
    ref = {np.where(comp == z)[0][0] for z in set(comp)}
    TH = np.array([n for n in range(N) if n not in ref])
    # the run's battery capacities are not in the snapshot: fitted, one number per node, to the recorded injections (checked below)
    data_inj, rest = D["storage_injection_MW"][:, :, ch], D["storage_injection_MW"][:, :, ch].copy()
    def per_mw(q):
        d = c["h"][q] * (np.roll(c["e"][q, :, ch], -1) - c["e"][q, :, ch]) / DT - c["q"][q]
        return np.where(d > 0, d / c["ei"][q] if c["ei"][q] > 0 else 0.0, -np.minimum(-d * c["eo"][q], 1.0))
    bat = np.where(c["car"] == "battery")[0]
    for q in np.where(c["car"] != "battery")[0]:
        rest[c["sn"][q]] -= c["k"][q] * per_mw(q)
    for q in bat:
        y = per_mw(q); c["k"][q] = max((y @ rest[c["sn"][q]]) / (y @ y), 0.0)
    EM = c["k"] * c["h"]
    Q = np.where((c["k"] > 1) & (EM > 10))[0]
    nu, nt, nk, nq = len(U), len(TH), len(k0), len(Q); nx = nu + nt + nk; nl = nx + nq
    col = np.full(N, -1); col[TH] = nu + np.arange(nt)
    t = np.arange(T); at = lambda tt, j: (tt % T) * nl + j
    rows, cols, vals, wt, m = [], [], [], [], 0

    def add(terms, w):                                            # one limit per step: Σ value · x[step, column], weight w = 1/u²
        nonlocal m
        for tt, j, v in terms:
            rows.append(m + t); cols.append(at(tt, j)); vals.append(np.broadcast_to(v, (T,)))
        wt.append(np.broadcast_to(w, (T,))); m += T
    out = c["out"][:, :, ch]
    old, co, cn = np.minimum(D["unit_old_vintage_MW"][:], cap), D["unit_marginal_cost_old_vintage_EUR_MWh"][:], D["unit_marginal_cost_EUR_MWh"][:]
    for i, g in enumerate(U):                                     # units; two vintages: the split of the output drawn from its law
        y, K = out[g], cap[g]
        if 1 < old[g] < K - 1 and abs(co[g] - cn[g]) > 0.01:
            lo = np.maximum(0, y - (K - old[g])); hi = np.maximum(np.minimum(old[g], np.maximum(y, 0)), lo)
            a, v, L = BETA * DT * (co[g] - cn[g]), rng.random(T), hi - lo
            y1 = lo + np.where(np.abs(a * L) < 1e-9, v * L, -np.log1p(v * np.expm1(-a * L)) / a)
            w = 1 / (1 / two(y1, old[g]) + 1 / two(y - y1, K - old[g]))
        else:
            w = two(y, K)
        add([(t, i, 1.0)], w)
    for l in range(len(l0)):
        add([(t, col[n], s) for n, s in ((l0[l], b[l]), (l1[l], -b[l])) if col[n] >= 0], two(fl[l] + lim[l], 2 * lim[l]))
    for l in range(nk):
        add([(t, nu + nt + l, 1.0)], two(kf[l] + klim[l], 2 * klim[l]))
    e, slope = c["e"][:, :, ch], np.zeros((nq, T))
    inj = np.zeros((N, T))
    for i, q in enumerate(Q):                                     # stores: level (MWh), power at the bus with its slope in d
        j, K, ei, eo = nx + i, c["k"][q], c["ei"][q], c["eo"][q]
        add([(t, j, 1.0)], two(e[q] * EM[q], EM[q]))
        d = (c["h"][q] * (np.roll(e[q], -1) - e[q]) / DT - c["q"][q]) * K                                     # MW into the store
        spill = np.maximum(-d - K / eo, 0)
        p = np.where(d > 0, d / max(ei, 1e-9) if ei > 0 else 0.0, np.minimum(-d * eo, K))
        slope[i] = np.where(d > 0, 1 / ei if ei > 0 else 0.0, np.where(spill > 0, 0.0, eo))
        inj[c["sn"][q]] += np.where(d > 0, p, -p)
        w = np.where(spill > 0, 1 / np.maximum(spill, 1)**2, two(p, K) * slope[i]**2)
        add([(t + 1, j, 1 / DT), (t, j, -1 / DT)], np.where((d > 0) & (ei <= 0), 1 / wall(-d), w))
    r = c["r"][:, :, ch]; bal = m                                 # balance: shed r⁺ + o, dump r⁻ + o
    oo = rng.exponential(1 / (BETA * DT * (SHED + DUMP)), r.shape)
    R, C, V = [], [], []

    def put(n, tt, j, v):
        R.append(n * T + t); C.append(at(tt, j)); V.append(np.broadcast_to(v, (T,)))
    for i, g in enumerate(U):
        put(un[g], t, i, -1.0)
    for l in range(len(l0)):
        for n, s in ((l0[l], 1.0), (l1[l], -1.0)):
            for n2, s2 in ((l0[l], b[l]), (l1[l], -b[l])):
                if col[n2] >= 0:
                    put(n, t, col[n2], s * s2)
    for l in range(nk):
        put(k0[l], t, nu + nt + l, 1.0); put(k1[l], t, nu + nt + l, -1.0)
    for i, q in enumerate(Q):
        put(c["sn"][q], t + 1, nx + i, slope[i] / DT); put(c["sn"][q], t, nx + i, -slope[i] / DT)
    RC = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (N * T, nl * T))
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (bal, nl * T))
    A = sp.vstack([A, RC]).tocsr()
    w = np.concatenate(wt + [(1 / ((np.maximum(r, 0) + oo)**2 + (np.maximum(-r, 0) + oo)**2)).ravel()])
    G = (A.T @ A.multiply(w[:, None])).tocsr()

    # gradients: TWh; cost in EUR
    F = np.zeros((nl * T, len(OBS))); half = np.where(t < T // 2, 1 / (T // 2), -1 / (T - T // 2))
    ucar = txt(D["unit_carrier"][:])
    for i, q in enumerate(Q):
        for car, a in (("hydro", 0), ("PHS", 2)):
            if c["car"][q] == car:
                F[at(t, nx + i), a], F[at(t, nx + i), a + 1] = half / 1e6, 1 / T / 1e6
    for i, g in enumerate(U):
        if ucar[g] == "gas":
            F[at(t, i), 4] = DT / 1e6
        F[at(t, i), 6] += DT * cn[g]
    F[:, 5] = -(RC.T @ (r < 0).ravel().astype(float)) * DT / 1e6
    F[:, 6] += RC.T @ (DT * np.where(r > 0, SHED, -DUMP).ravel())
    solve = year_solver(G, nl, nx)
    X, hist = solve(F), []
    for _ in range(6):                                            # iterative refinement; error in the energy norm, relative to the result
        res = F - G @ X; dX = solve(res)
        hist.append(np.sqrt(np.abs((res * dX).sum(0) / (F * X).sum(0))).max()); X = X + dX
    resid = hist[-1]
    # consistency of the data: flows from the angles; the balance up to its constant (demand and fixed supply) is the same in all chains
    supply = np.zeros((N, T)); np.add.at(supply, un, out)
    np.subtract.at(supply, l0, fl); np.add.at(supply, l1, fl); np.subtract.at(supply, k0, kf); np.add.at(supply, k1, kf)
    info = dict(n=nl * T, limits=A.shape[0], units=nu, stores=nq, flow=np.abs(b[:, None] * (th[l0] - th[l1]) - fl).max(), resid=resid)
    if ch == 0:
        print("error of the solve per refinement:", " ".join(f"{z:.1e}" for z in hist), flush=True)
        print(f"batteries: {len(bat)}, {c['k'][bat].sum() / 1e3:.2f} GW; storage power against the record: up to {np.abs(inj - data_inj).max():.2g} MW off", flush=True)
    return (F * X).sum(0), info, r + supply - inj


if __name__ == "__main__":
    chains = range(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    with Pool(len(chains)) as p:
        out = p.map(state, chains)
    q = np.array([o[0] for o in out])
    S = h5py.File(CASES["40"][1]); H = S["hist/H"][1000:]; name = list(txt(S["hist/columns"][:]))
    print({k: float(f"{v:.3g}") for k, v in out[0][1].items()}, f"demand the same in all chains up to {max(np.abs(o[2] - out[0][2]).max() for o in out):.2g} MW")
    for i, f in enumerate(OBS):
        v = H[:, name.index(f), :].reshape(-1).var()
        print(f"{f:9s} sd {np.sqrt(v):10.4g}   √E∇fᵀG⁻¹∇f {np.sqrt(q[:, i].mean()):10.4g}  (chains {' '.join(f'{z:.3g}' for z in np.sqrt(q[:, i]))})   c(f) = {v / q[:, i].mean():.3g}")
