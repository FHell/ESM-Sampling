#!/usr/bin/env python3
"""How much the one-step optima can still fall if the stores change their timing (theory/09_stores.md §9.2).

V(x) = the sum over the steps of the one-step optimum at the storage powers x is convex, and the node price p is its slope:
V(x') >= V(x) + p.(x' - x). So V(x) - min V <= max over the store schedules of p.(x - x'), one linear program per store at
fixed prices, with its reservoir, rating and losses: an upper bound, a sum over the stores.
Prints it per store with the days the energy is carried.

  OPENBLAS_NUM_THREADS=1 nice -n 19 python -I theory/scripts/check_fall.py 76|40|76late [procs] [chains]
"""
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("check_pairs", Path(__file__).with_name("check_pairs.py"))
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
DT, T = cp.DT, cp.T


def one(a):
    """One store and chain: e state of charge, p price; returns the gain (EUR), energy moved (MWh), mean days carried."""
    e, p, k, h, q, ei, eo = a
    P, x = k * DT, np.clip(e, 0, 1)
    d = h * (np.roll(x, -1) - x) / DT - q
    c0 = np.maximum(d, 0) / ei if ei > 0 else np.zeros(T)                    # charge and release at the grid, share of the rating
    r0 = np.minimum(np.maximum(-d, 0) * eo, 1)
    # variables: charge, release, spill (shares of the rating), level after the step in steps of full power
    I = sp.identity(T, format="csr"); S = sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) - 1) % T)), shape=(T, T))
    A = sp.hstack([-ei * I, I / eo, I, I - S], format="csr")
    bnd = [(0, 1 if ei > 0 else 0)] * T + [(0, 1)] * T + [(0, None if q > 0 else 0)] * T + [(0, h / DT)] * T
    R = linprog(np.concatenate([p, -p, np.zeros(2 * T)]), A_eq=A, b_eq=np.full(T, q), bounds=bnd, method="highs")
    if R.status != 0:
        return np.nan, 0.0, 0.0
    z = (R.x[T:2 * T] - R.x[:T]) - (r0 - c0)                                 # change of the net release
    C = np.cumsum(z); C -= np.median(C); v = np.maximum(z, 0).sum()
    return (p @ (c0 - r0) - R.fun) * P, v * P, np.abs(C).sum() / max(v, 1e-9)


def main(name, procs=4, nch=4):
    c = cp.load_case(name)
    U = [q for q in range(len(c["k"])) if c["k"][q] > 25 and c["car"][q] in ("hydro", "PHS")]
    jobs = [(c["e"][q, :, ch], np.clip(c["price"][c["sn"][q], :, ch], -5, 200), c["k"][q], c["h"][q], c["q"][q], c["ei"][q], c["eo"][q]) for q in U for ch in range(nch)]
    with Pool(procs) as pool:
        R = np.array(pool.map(one, jobs, chunksize=2)).reshape(len(U), nch, 3)
    g = R[:, :, 0].mean(1) / 1e6; car = c["car"][U]; h = c["h"][U]
    long = np.isin(U, c["units"])
    print(f"== {name}, sweep {c['sweeps']}: the one-step optima can fall by at most, MEUR per chain:", (R[:, :, 0].sum(0) / 1e6).round(1), "programs without a solution:", int(np.isnan(R[:, :, 0]).sum()))
    for lab, s in (("hydro", car == "hydro"), ("PHS in :upair", (car == "PHS") & long), ("PHS not in :upair", (car == "PHS") & ~long)):
        print(f"  {lab:18s} {s.sum():3d} stores {c['k'][U][s].sum() / 1e3:6.1f} GW  {g[s].sum():7.1f} MEUR")
    days, w = R[:, :, 2], R[:, :, 0]
    print("  by mean days carried:", ", ".join(f"{a + 1}-{b}: {w[(days > a) & (days <= b)].sum() / w.sum():.2f}" for a, b in zip(cp.EDGES[:-1], cp.EDGES[1:])))
    o = np.argsort(-g)
    print("  largest: node, carrier, GW, hours, MEUR, TWh moved, mean days")
    for i in o[:14]:
        print(f"   {c['sn'][U[i]]:3d} {car[i]:6s} {c['k'][U[i]] / 1e3:5.1f} {h[i]:7.0f} {g[i]:7.1f} {R[i, :, 1].mean() / 1e6:6.2f} {R[i, :, 2].mean():6.0f}")


if __name__ == "__main__":
    main(sys.argv[1], *[int(x) for x in sys.argv[2:]])
