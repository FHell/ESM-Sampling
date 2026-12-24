"""Cost of the store blocks of one step (theory/18): F = g'Wg - B'M^-1 B for the stores of a region, B = A'Wg. Entries of M^-1 on the pattern of the factor (selected inversion, Takahashi) against one half solve per store.
Grid m x m, angles as coordinates: the balance of a node couples it with its neighbours, so M couples nodes two lines apart; B of a store: its node and neighbours. Blocks: w: tiles of w x w nodes; tree: regions cut along the dissection. A store at every node.
Also a numerical check of the identity on a small grid.   python -I theory/scripts/count_selected.py"""
import numpy as np
REG = []
def nd(I, J, idx, leaf=3):                                                       # nested dissection with separators two lines wide; REG: the regions, leaves and pieces of three nodes along one line of a separator
    a, b = len(I), len(J)
    if (a <= leaf and b <= leaf) or (a >= b and a <= 3) or (b > a and b <= 3): REG.append([(i, j) for i in I for j in J]); return [idx[i, j] for i in I for j in J]
    for q in range(0, b if a >= b else a, 3):
        for z in (0, 1): REG.append([(I[a // 2 - 1 + z], j) for j in J[q:q + 3]] if a >= b else [(i, J[b // 2 - 1 + z]) for i in I[q:q + 3]])
    if a >= b: c = a // 2; return nd(I[:c - 1], J, idx) + nd(I[c + 1:], J, idx) + [idx[i, j] for i in I[c - 1:c + 1] for j in J] if a > 3 else [idx[i, j] for i in I for j in J]
    c = b // 2; return nd(I, J[:c - 1], idx) + nd(I, J[c + 1:], idx) + [idx[i, j] for j in J[c - 1:c + 1] for i in I] if b > 3 else [idx[i, j] for i in I for j in J]
def nbh(i, j, m): return [(a, b) for a, b in ((i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < m and 0 <= b < m]
def pattern(m, w):
    REG.clear(); idx = np.arange(m * m).reshape(m, m); order = nd(list(range(m)), list(range(m)), idx); assert len(order) == m * m; pos = np.empty(m * m, int); pos[order] = np.arange(m * m); adj = [set() for _ in range(m * m)]; cl = [[idx[a, b] for a, b in nbh(i, j, m)] for i in range(m) for j in range(m)]
    if w == 'tree': cl += [list({idx[a, b] for i, j in r for a, b in nbh(i, j, m)}) for r in REG]
    elif w: cl += [list({idx[a, b] for i in range(p, min(p + w, m)) for j in range(q, min(q + w, m)) for a, b in nbh(i, j, m)}) for p in range(0, m, w) for q in range(0, m, w)]
    for c in cl:
        for u in c: adj[pos[u]].update(pos[v] for v in c)
    st = [None] * (m * m); par = np.full(m * m, -1); kids = [[] for _ in range(m * m)]
    for j in range(m * m):
        s = {v for v in adj[j] if v > j}
        for ch in kids[j]: s |= st[ch]
        s.discard(j); st[j] = s
        if s: par[j] = min(s); kids[par[j]].append(j)
    return pos, idx, st, par
print(" nodes  tiles | factor: entries, operations | selected inversion, operations | half solves for all stores: dense, along the tree | ratio to the better")
for m in (8, 16, 32, 64, 100):
    for w in (0, 1, 2, 'tree'):
        pos, idx, st, par = pattern(m, w); c = np.array([len(s) for s in st]); fac = ((c + 1.)**2).sum()
        if w == 0: base = (c.sum() + m * m, fac); path = 0.; cc = [];
        if w == 0:
            up = np.zeros(m * m)
            for j in range(m * m - 1, -1, -1): up[j] = 2 * c[j] + 1 + (up[par[j]] if par[j] >= 0 else 0)
            path = sum(up[min(pos[idx[a, b]] for a, b in nbh(i, j, m))] for i in range(m) for j in range(m)); dense = m * m * (2 * c.sum() + m * m); continue
        sel = 2 * ((c + 1.)**2).sum(); siz = np.mean([len(r) for r in REG]); print(f"{m * m:6d}  {str(w):4s} | {base[0]:9.2e} {base[1]:9.2e} | with the cliques {fac:9.2e} + {sel:9.2e} | {dense:9.2e} {path:9.2e} | {path / (sel + fac - base[1]):6.1f}" + (f"; stores per region {siz:.1f}" if w == 'tree' else ''))
m = 7; w = "tree"
# identity
g = np.random.default_rng(0); idx = np.arange(m * m).reshape(m, m); N = m * m; K = np.zeros((N, N))
for i in range(m):
    for j in range(m):
        for a, b in nbh(i, j, m)[1:]: K[idx[i, j], idx[a, b]] = -g.uniform(.5, 2)
K -= np.diag(K.sum(1)); A = np.r_[K, np.eye(N)]; W = np.r_[10**g.uniform(-3, 3, N), 10**g.uniform(-3, 0, N)]; M = A.T @ (W[:, None] * A); G = np.r_[np.eye(N), np.zeros((N, N))]; B = A.T @ (W[:, None] * G); F = G.T @ (W[:, None] * G) - B.T @ np.linalg.solve(M, B); Zi = np.linalg.inv(M); pos, _, st, _ = pattern(m, w); keep = np.zeros((N, N), bool); inv = np.argsort(pos)
for j in range(N): keep[inv[j], inv[j]] = True; keep[inv[list(st[j])], inv[j]] = keep[inv[j], inv[list(st[j])]] = True
Zs = np.where(keep, Zi, np.nan); bad = 0
for r in REG:
        R = [idx[i, j] for i, j in r]
        for i in R:
            for j in R: si, sj = np.nonzero(B[:, i])[0], np.nonzero(B[:, j])[0]; v = (W[i] if i == j else 0) - B[si, i] @ Zs[np.ix_(si, sj)] @ B[sj, j]; bad = max(bad, abs(v - F[i, j]) / np.sqrt(F[i, i] * F[j, j]))
print(f"identity on {N} nodes with only the kept entries of the inverse: largest relative error {bad:.1e}")
# tiles with paths only up to where they meet: M^-1 between the nodes of a region = (part below the meeting column) + W' Z W, Z the known entries at the structure of that column
print("\n nodes  tile | selected inversion | paths of all tiles up to their meeting column, and the products with Z | together, over the half solves to the root")
for m in (16, 32, 64, 100):
    pos, idx, st, par = pattern(m, 0); c = np.array([len(s) for s in st]); fac = ((c + 1.)**2).sum(); up = np.zeros(m * m)
    for j in range(m * m - 1, -1, -1): up[j] = 2 * c[j] + 1 + (up[par[j]] if par[j] >= 0 else 0)
    root = sum(up[min(pos[idx[a, b]] for a, b in nbh(i, j, m))] for i in range(m) for j in range(m))
    for w in (2, 4):
        tot = 0.
        for p in range(0, m, w):
            for q in range(0, m, w):
                R = {pos[idx[a, b]] for i in range(p, min(p + w, m)) for j in range(q, min(q + w, m)) for a, b in nbh(i, j, m)}; count = {}
                for r in R:
                    while r >= 0: count[r] = count.get(r, 0) + 1; r = par[r]
                meet = min(r for r, v in count.items() if v == len(R)); f = c[meet] + 1; ns = min(w, m - p) * min(w, m - q)
                tot += sum(2 * c[r] + 1 for r in count if r < meet) * ns + 2 * f * f * ns + 2 * f * ns * ns
        print(f"{m * m:6d}  {w} x {w} | {2 * fac:9.2e} | {tot:9.2e} | {root / (2 * fac + tot):6.1f}")
