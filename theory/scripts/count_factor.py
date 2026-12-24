#!/usr/bin/env python3
"""Cost of the factorisation and of one pass over the tree levels for theory/10_beyond_lines.md §10.4, by symbolic elimination
on the real networks: one step with minimum degree, the store levels last; then bisection in time with dense blocks.

  nice -n 19 python -I theory/scripts/count_factor.py MODEL.h5 [all] [local]
  all: batteries and hydrogen stores too; local: each step by itself, without the store levels (theory/20 §20.5)
"""
import sys
import h5py
import numpy as np

f = h5py.File(sys.argv[1]); every, local = "all" in sys.argv, "local" in sys.argv
N = len(f["network/x"]); b0, b1 = f["network/line_bus0"][:].astype(int), f["network/line_bus1"][:].astype(int)
k0, k1 = f["network/link_bus0"][:].astype(int), f["network/link_bus1"][:].astype(int)
if min(b0.min(), k0.min() if len(k0) else 0) == 1:
    b0, b1, k0, k1 = b0 - 1, b1 - 1, k0 - 1, k1 - 1
gc = np.array([c.decode() for c in f["generators/carrier"][:]]); gb = f["generators/bus"][:].astype(int)
sc = np.array([c.decode() for c in f["storage/carrier"][:]]); sb = f["storage/bus"][:].astype(int)
units = gb[np.isin(gc, ["gas", "nuclear", "ror", "OCGT", "CCGT"])]; use = np.ones(len(sc), bool) if every else np.isin(sc, ["hydro", "PHS"])
S, chg = sb[use], sb[use & (sc != "hydro")]; Ns, U, K = len(S), len(units), len(k0)
# coordinates of a step: angles, links, units, shed, charge; then the levels before and after (Ns each)
oth, olk, oun, osh, och = 0, N, N + K, N + K + U, N + K + U + N; nin = och + len(chg); n = nin + 2 * Ns
adj = [set() for _ in range(n)]
def clique(v):
    v = set(v)
    for i in v:
        adj[i] |= v - {i}
nb = [set([i]) for i in range(N)]
for a, b in zip(b0, b1):
    clique([a, b]); nb[a].add(b); nb[b].add(a)
for i in range(N):                                                # the dump of node i: every injection at i and the neighbouring angles
    v = list(nb[i]) + [osh + i] + [olk + j for j in range(K) if i in (k0[j], k1[j])] + [oun + j for j in range(U) if units[j] == i]
    v += [och + j for j in range(len(chg)) if chg[j] == i] + [nin + o + j for j in range(Ns) if S[j] == i and not local for o in (0, Ns)]
    clique(v)
alive, count, height = set(range(nin)), [], np.zeros(n, int)
while alive:
    j = min(alive, key=lambda i: len(adj[i])); alive.discard(j); A = adj[j]; count.append(1 + len(A))
    for i in A:
        adj[i] |= A; adj[i] -= {i, j}
        height[i] = max(height[i], height[j] + 1)
c = np.array(count, float); hin = height[:nin].max() + 1
print(f"{sys.argv[1].split('/')[-1]}: N = {N}, lines {len(b0)}, links {K}, units {U}, stores {Ns}; inner coordinates per step {nin}, height within a step {hin}, fill {c.sum():.0f}")
if local:
    print(f"   365 steps: entries of the factors {365 * c.sum():.1e} ({c.sum() / nin:.1f} per coordinate), factorisation {365 * (c**2).sum():.1e} operations"); sys.exit()
for T in (365, 2920):
    lev = int(np.ceil(np.log2(T))); flop = T * (c**2).sum() + T * (1 / 3 + 2 + 4) * Ns**3; mem = 8 * T * (c.sum() + 3 * Ns**2)
    h = hin + 2 * Ns * lev; work = T * (nin * (hin / 2 + 2 * Ns * lev) + Ns * 2 * Ns * lev)
    print(f"   T = {T}: coordinates {T * (nin + Ns):.2e}, factorisation {flop:.1e} operations, factor {mem / 2**30:.2f} GB, levels of the tree at most {h}, entries of all directions at most {work:.1e}")
