"""Size of a round on the unaggregated European grid (theory/30 par. 30.6): entries and operations of the factor of one step, from the real topology, and the memory of a whole round. Reads PyPSA-Eur's networks (ten countries: base, and simplified = its setting "all") and the OSM table (all of Europe).
Coordinates of a step after the units, sheds and stores of a node are eliminated: one angle per node, one flow per HVDC link. Limits: a line joins two angles; the balance of a node joins its angle, those of its neighbours and its links (they all meet in "dump not negative").
  python -I theory/scripts/check_full_network.py       seconds
"""
import csv, sys
import numpy as np, scipy.sparse as sp, h5py
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
root = "/p/projects/coen/esm/external/pypsa-eur/"; txt = lambda x: [v.decode() if isinstance(v, bytes) else str(v) for v in x[:]]
def count(name, N, e, links):
    e = np.unique(np.sort(np.array(e), 1), axis=0); e = e[e[:, 0] != e[:, 1]]; L = len(links); n = N + L
    I, J = [], []                                                                     # rows of the limits: lines, balances
    for r, (i, j) in enumerate(e): I += [r, r]; J += [i, j]
    m = len(e); I += list(m + np.arange(N)); J += list(range(N))
    for i, j in e: I += [m + i, m + j]; J += [j, i]
    for q, (i, j) in enumerate(links): I += [m + i, m + j]; J += [N + q, N + q]
    A = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(m + N, n)); M = (A.T @ A).tocsc(); M.data[:] = -1.; M.setdiag(0); M.eliminate_zeros(); M = (M + sp.diags(np.asarray(-M.sum(0)).ravel() + 1.)).tocsc()
    deg = np.bincount(e.ravel(), minlength=N); F = splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); c = np.diff(F.L.tocsc().indptr)
    ent, ops = c.sum(), (c.astype(float)**2).sum(); parts = connected_components(M)[0]
    print(f"{name}: {N} nodes, {len(e)} line corridors, {L} links, {parts} parts; nodes with one corridor {np.mean(deg == 1):.0%}, two {np.mean(deg == 2):.0%}; matrix {M.nnz / n:.0f} per row; factor of one step {ent / N:.0f} entries per node, {ops / N:.0f} operations per node, largest column {c.max()}")
    T = 8760; print(f"   hourly year: factors of all steps {ent * T * 8 / 1e9:.0f} GB in double, {ent * T * 4 / 1e9:.0f} in single; new factors {ops * T:.1e} operations a round, one solve of all steps {4 * ent * T:.1e}")
    q, l, z, b = 6.0, 22.4, 8, 10.0                       # per node and step on the real 256 nodes: coordinates, limits; bytes; stores per block of 4 nodes (2.5 per node)
    v = dict(limits=N * T * l * 10 * z, coordinates=N * T * q * 8 * z, factors=ent * T * z, blocks=N / 4 * T * (b * b + 3 * b * b) * z)      # 10 vectors of limits, 8 of coordinates; per block and step: its entries, and three blocks of the chain's factor
    print(f"   {N * T * q:.1e} coordinates, {N * T * l:.1e} limits; memory of a round in double, GB: " + ", ".join(f"{k} {x / 1e9:.0f}" for k, x in v.items()) + f"; together {sum(v.values()) / 1e9:.0f}, with factors and blocks in single {(sum(v.values()) - (v['factors'] + v['blocks']) / 2) / 1e9:.0f}")
def pypsa(path):
    h = h5py.File(path); id_ = {b: i for i, b in enumerate(txt(h["buses_i"]))}; g = lambda k: [(id_[a], id_[b]) for a, b in (zip(txt(h[k + "_bus0"]), txt(h[k + "_bus1"])) if k + "_bus0" in h else [])]; return len(id_), g("lines") + g("transformers"), g("links")
for what, f in (("256 clusters", "clustered"), ("not clustered (setting all)", "simplified"), ("base network", "base")): count("ten countries, " + what, *pypsa(root + f"resources/esm256/networks/{f}.nc"))
rd = lambda f: list(csv.DictReader(open(root + "data/osm/archive/0.7/" + f), quotechar="'"))
B = rd("buses.csv"); id_ = {b["bus_id"]: i for i, b in enumerate(B)}; g = lambda f: [(id_[r["bus0"]], id_[r["bus1"]]) for r in rd(f) if r["bus0"] in id_ and r["bus1"] in id_]
count("all of the OSM table", len(B), g("lines.csv") + g("transformers.csv") + g("converters.csv"), g("links.csv"))
