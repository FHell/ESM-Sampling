#!/usr/bin/env python3
"""Directions that are local in space: steps with the levels held, then one chain over the year per block of stores with followers
within h hops (experiments X3 and X4 of theory/NEXT_EXPERIMENTS.md; Proposition S of theory/reviews/02_sparsity.md).

  P="/p/projects/coen/esm/env/venv/bin/python -I"; export OPENBLAS_NUM_THREADS=1        from the repository root, nice -n 19
  $P barrier/scripts/local_dirs.py check                        numbers of the note, dense checks, solver checks        (minutes)
  $P barrier/scripts/local_dirs.py x3 STATE [caps=4,8,16] [p=1] [h=2] [procs=4]   K_t for the block rules 1 to 4; blocks go to OUT
  $P barrier/scripts/local_dirs.py reach STATE [blocks=FILE:KEY,KEY] [hs=1,2,3,4,6,99] [stride=1]      K_t against the reach of the followers
  $P barrier/scripts/local_dirs.py x4 STATE [rule=1|FILE.json] [m=200]            conjugate gradients and small eigenvalues

STATE: ref40, ref76late, ref76 (the states of theory/scripts/check_store_chains.py, read as there, batteries fitted), or
n40:H32, n76:H32, n256:H31 (local_dirs_extract.jl; group in /p/tmp/hellmann/esm/runs/X3/<name>.h5). Chain 1 (a third part, n76:H32:1, takes chain 2), weights drawn as in
check_needed.py with the same random numbers, so ref* reproduce its G exactly.

Per step t: g_t(x, d) = energy of the limits of the step, x inside coordinates (units, angles, links), d = e_{t+1} - e_t (MWh).
Stores act on x only through the injection at their node, so g_t is kept as a few diagonal weights and two fixed sparse matrices.
q_t(d) = min over x of g_t;  q_t^B(d_B): only the stores of block B move, x only within h hops of the nodes of B (union of balls).
K_t = largest eigenvalue of sum_B q_t^B against q_t.
"""
import json, os, sys, time
sys.dont_write_bytecode = True
import h5py
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl
from multiprocessing import Pipe, Process

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA, OUT = "/p/tmp/hellmann/esm/runs/X3/", REPO + "/results/barrier/local/"
sys.path.insert(0, REPO + "/theory/scripts")
from check_pairs import load_case, txt, BETA, DT, T, SHED, DUMP, WALL, CASES
W = BETA * DT * WALL
TARGET90, TARGETMAX = 10.0, 30.0


# ---------------------------------------------------------------- states and weights

def read_ref(name, ch):
    c = load_case(name); D = h5py.File(REPO + "/results/diag76/steps.h5")[CASES[name][2]]
    i = dict(b=D["line_b"][:], l0=D["line_bus0"][:] - 1, l1=D["line_bus1"][:] - 1, lim=D["line_limit_MW"][:], k0=D["link_bus0"][:] - 1, k1=D["link_bus1"][:] - 1,
             klim=D["link_limit_MW"][:], un=D["unit_node"][:] - 1, ucar=txt(D["unit_carrier"][:]), cap=c["cap"][:, ch], out=c["out"][:, :, ch], fl=D["sampled_line_flow_MW"][:, :, ch],
             kf=D["sampled_link_flow_MW"][:, :, ch], r=c["r"][:, :, ch], sn=c["sn"], car=c["car"], k=c["k"].copy(), h=c["h"], qt=c["q"], ei=c["ei"], eo=c["eo"], e=c["e"][:, :, ch],
             price=c["price"][:, :, ch], sweep=c["sweeps"], name=name)
    rest = D["storage_injection_MW"][:, :, ch].copy()              # battery capacities: fitted as in check_needed.py
    def per_mw(q):
        d = i["h"][q] * (np.roll(i["e"][q], -1) - i["e"][q]) / DT - i["qt"][q]
        return np.where(d > 0, d / i["ei"][q] if i["ei"][q] > 0 else 0.0, -np.minimum(-d * i["eo"][q], 1.0))
    for q in np.where(i["car"] != "battery")[0]:
        rest[i["sn"][q]] -= i["k"][q] * per_mw(q)
    for q in np.where(i["car"] == "battery")[0]:
        y = per_mw(q); i["k"][q] = max((y @ rest[i["sn"][q]]) / (y @ y), 0.0)
    return i


def read_new(name, group, ch):
    F = h5py.File(DATA + name + ".h5"); D = F[group]
    assert F["dt_h"][()] == DT and F["shed"][()] == SHED and F["dump"][()] == DUMP and F["viol"][()] == WALL and np.allclose(F["beta"][()], BETA)
    g = lambda k: F[k][:]
    return dict(b=g("line_b"), l0=g("line_bus0") - 1, l1=g("line_bus1") - 1, lim=g("line_limit_MW"), k0=g("link_bus0") - 1, k1=g("link_bus1") - 1, klim=g("link_limit_MW"),
                un=g("unit_node") - 1, ucar=txt(g("unit_carrier")), cap=g("unit_capacity_MW")[:, ch], out=D["output_MW"][:, :, ch], fl=D["line_flow_MW"][:, :, ch],
                kf=D["link_flow_MW"][:, :, ch], r=D["residual_MW"][:, :, ch], sn=g("storage_node") - 1, car=txt(g("storage_carrier")), k=g("storage_k_MW")[:, ch], h=g("hours"),
                qt=g("inflow"), ei=g("eta_in"), eo=g("eta_out"), e=D["e"][:, :, ch], price=D["price_chain1"][:], sweep=int(D.attrs["sweep"]), name=name + ":" + group)


class Case:
    def __init__(s, state, ch=0):
        if state.count(":") == 2: state, ch = state.rsplit(":", 1); ch = int(ch)                 # n76:H32:1 is chain 2
        i = read_ref(state[3:], ch) if state.startswith("ref") else read_new(*state.split(":"), ch); i["ch"] = ch
        rng = np.random.default_rng(ch); s.name, s.i, s.sweep = state, i, i["sweep"]
        wall = lambda u: (lambda o: (u + o)**2 + o**2)(np.maximum(-u, 0) + rng.exponential(1 / W, np.shape(u)))
        two = lambda y, K: 1 / wall(y) + 1 / wall(K - y)
        N = s.N = i["r"].shape[0]; l0, l1, b = i["l0"], i["l1"], i["b"]
        U = np.where(i["cap"] > 1)[0]
        comp = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(l0)), (l0, l1)), (N, N)), directed=False)[1]
        ref = {np.where(comp == z)[0][0] for z in set(comp)}
        s.th = np.array([n for n in range(N) if n not in ref])
        EM = i["k"] * i["h"]; Q = s.Q = np.where((i["k"] > 1) & (EM > 10))[0]
        s.nu, s.nt, s.nk, s.nq = len(U), len(s.th), len(i["k0"]), len(Q); s.nx = s.nu + s.nt + s.nk
        s.sn, s.car, s.un, s.ucar = i["sn"][Q], i["car"][Q], i["un"][U], i["ucar"][U]
        s.wu = np.array([two(i["out"][g], i["cap"][g]) for g in U])            # the order of the draws is that of check_needed.py
        s.wl = np.array([two(i["fl"][l] + i["lim"][l], 2 * i["lim"][l]) for l in range(len(l0))])
        s.wk = np.array([two(i["kf"][l] + i["klim"][l], 2 * i["klim"][l]) for l in range(s.nk)]).reshape(s.nk, T)
        s.lev, s.ws, s.sl = np.zeros((s.nq, T)), np.zeros((s.nq, T)), np.zeros((s.nq, T))
        for j, q in enumerate(Q):
            e, K, ei, eo = i["e"][q], i["k"][q], i["ei"][q], i["eo"][q]
            s.lev[j] = two(e * EM[q], np.full(T, EM[q]))
            d = (i["h"][q] * (np.roll(e, -1) - e) / DT - i["qt"][q]) * K
            spill = np.maximum(-d - K / eo, 0)
            p = np.where(d > 0, d / max(ei, 1e-9) if ei > 0 else 0.0, np.minimum(-d * eo, K))
            slope = np.where(d > 0, 1 / ei if ei > 0 else 0.0, np.where(spill > 0, 0.0, eo))
            w = np.where(spill > 0, 1 / np.maximum(spill, 1)**2, two(p, np.full(T, K)) * slope**2)
            s.ws[j] = np.where((d > 0) & (ei <= 0), 1 / wall(-d), w) / DT**2; s.sl[j] = slope / DT
        oo = rng.exponential(1 / (BETA * DT * (SHED + DUMP)), i["r"].shape)
        s.wr = 1 / ((np.maximum(i["r"], 0) + oo)**2 + (np.maximum(-i["r"], 0) + oo)**2)
        # balance: C x + slope d at the store's node; flows of the lines: Lx x
        col = np.full(N, -1); col[s.th] = s.nu + np.arange(s.nt)
        R, Cc, V, Rl, Cl, Vl = [], [], [], [], [], []
        for a, g in enumerate(s.un): R.append(g); Cc.append(a); V.append(-1.0)
        for l in range(len(l0)):
            for n2, v in ((l0[l], b[l]), (l1[l], -b[l])):
                if col[n2] >= 0:
                    Rl.append(l); Cl.append(col[n2]); Vl.append(v)
                    R += [l0[l], l1[l]]; Cc += [col[n2]] * 2; V += [v, -v]
        for l in range(s.nk):
            R += [i["k0"][l], i["k1"][l]]; Cc += [s.nu + s.nt + l] * 2; V += [1.0, -1.0]
        s.C = sp.csr_matrix((V, (R, Cc)), (N, s.nx)); s.Lx = sp.csr_matrix((Vl, (Rl, Cl)), (len(l0), s.nx)); s.Cd = s.C.toarray(); s.Ld = s.Lx.toarray()
        A = sp.coo_matrix((np.ones(len(l0) + s.nk), (np.r_[l0, i["k0"]], np.r_[l1, i["k1"]])), (N, N))
        s.hop = np.minimum(sp.csgraph.shortest_path(A, directed=False, unweighted=True), 99).astype(int)
        s.price = i["price"]

    def XX(s, t):
        H = (s.Ld.T * s.wl[:, t]) @ s.Ld + (s.Cd.T * s.wr[:, t]) @ s.Cd
        H[np.arange(s.nu), np.arange(s.nu)] += s.wu[:, t]; j = s.nu + s.nt + np.arange(s.nk); H[j, j] += s.wk[:, t]
        return H

    def region(s, blk, h):
        """Inside coordinates within h hops of a node of the block; a link needs both ends there."""
        on = (s.hop[np.unique(s.sn[list(blk)])] <= h).any(0)
        return np.r_[np.where(on[s.un])[0], s.nu + np.where(on[s.th])[0], s.nu + s.nt + np.where(on[s.i["k0"]] & on[s.i["k1"]])[0]].astype(int)

    def q(s, t, H, blk, X, follow=False):
        """Energy matrix of the stores blk with followers X; follow: also the followers' answer to d."""
        blk = np.asarray(blk); n, j = np.unique(s.sn[blk], return_inverse=True)
        C = s.Cd[np.ix_(n, X)] * s.wr[n, t][:, None]; d = 1 / np.sqrt(H[X, X]); f = sl.cho_factor(H[np.ix_(X, X)] * d[:, None] * d, check_finite=False)
        Y = d[:, None] * sl.cho_solve(f, d[:, None] * C.T, check_finite=False)
        E = np.diag(s.wr[n, t]) - C @ Y; g = s.sl[blk, t]
        q = E[np.ix_(j, j)] * g[:, None] * g; q = (q + q.T) / 2; q[np.arange(len(blk)), np.arange(len(blk))] += s.ws[blk, t]
        return (q, -Y[:, j] * g) if follow else q


# ---------------------------------------------------------------- block rules 1 to 3

def by_node(c): return [tuple(np.where(c.sn == n)[0]) for n in np.unique(c.sn)]
def balls(c): return sorted({tuple(np.where(c.hop[n][c.sn] <= 2)[0]) for n in range(c.N)} - {()})


def price_regions(c, cap=16, share=0.5):
    """Merge nodes, nearest in price first (complete linkage): equal prices (0.01 EUR/MWh) in more than `share` of the steps, at most cap stores."""
    nodes = np.unique(c.sn); P = c.price[nodes]; S = (np.abs(P[:, None] - P[None]) < 0.01).mean(2); np.fill_diagonal(S, -1)
    size = np.array([(c.sn == n).sum() for n in nodes]); blk = [[n] for n in nodes]; S = S - 1e-6 * c.hop[np.ix_(nodes, nodes)]      # ties: the nearer pair
    while True:
        M = np.where(size[:, None] + size[None] <= cap, S, -1); i, j = np.unravel_index(np.argmax(M), M.shape)
        if M[i, j] <= share: break
        blk[i] += blk[j]; blk[j] = []; size[i] += size[j]; size[j] = 10**6; S[i] = S[:, i] = np.minimum(S[i], S[j]); S[j] = S[:, j] = -1; S[i, i] = -1
    return [tuple(np.where(np.isin(c.sn, b))[0]) for b in blk if b]


# ---------------------------------------------------------------- K_t, and the votes of the greedy rule

class Steps:
    """The steps of one worker: factors of the full problem, cache of the block energies."""
    def __init__(s, c, h, steps):
        s.c, s.h, s.steps, s.cache, s.reg = c, h, steps, {}, {}
        s.H, s.Li, s.d = {}, {}, {}
        for t in steps:
            H = c.XX(t); F = c.q(t, H, np.arange(c.nq), np.arange(c.nx)); d = 1 / np.sqrt(np.diag(F))
            if h >= 99: s.cache_full = getattr(s, 'cache_full', {}); s.cache_full[t] = F
            s.H[t], s.d[t] = H, d; s.Li[t] = sl.solve_triangular(np.linalg.cholesky(F * d[:, None] * d), np.eye(c.nq), lower=True)

    def qb(s, t, b):
        if s.h >= 99: return s.cache_full[t][np.ix_(b, b)]                    # followers anywhere: a part of the full matrix
        if (t, b) not in s.cache:
            if b not in s.reg: s.reg[b] = s.c.region(b, s.h)
            s.cache[t, b] = s.c.q(t, s.H[t], b, s.reg[b])
        return s.cache[t, b]

    def top(s, t, blocks, m=1):
        """Largest eigenvalues of sum q^B against q, with the level changes."""
        Li, d, n = s.Li[t], s.d[t], s.c.nq; B = np.zeros((n, n))
        for b in blocks: B[np.ix_(b, b)] += s.qb(t, b)
        M = Li @ (B * d[:, None] * d) @ Li.T; M = (M + M.T) / 2
        if n <= 150: lam, v = sl.eigh(M, subset_by_index=[n - m, n - 1])
        else: lam, v = spl.eigsh(M, k=m, which="LA", tol=1e-5, ncv=max(20, 4 * m), v0=np.ones(n))
        o = np.argsort(-lam); return lam[o], d[:, None] * (Li.T @ v[:, o])

    def over(s, t, blocks):
        """Overlapping blocks: best splitting at this step alone (a lower bound of the constant), and every store split evenly among its blocks."""
        n, d = s.c.nq, s.d[t]; P, B, m = np.zeros((n, n)), np.zeros((n, n)), np.zeros(n)
        for b in blocks: m[list(b)] += 1
        for b in blocks:
            q = s.qb(t, b); i = np.ix_(b, b); e = 1 / np.sqrt(np.diag(q)); P[i] += e[:, None] * np.linalg.inv(q * e[:, None] * e) * e
            B[i] += q / m[list(b)][:, None] / m[list(b)]
        Li = s.Li[t]; e = 1 / np.sqrt(np.diag(P)); PI = e[:, None] * np.linalg.inv(P * e[:, None] * e) * e
        f = lambda B: sl.eigh((lambda M: (M + M.T) / 2)(Li @ (B * d[:, None] * d) @ Li.T), eigvals_only=True, subset_by_index=[n - 1, n - 1])[0]
        return f(PI), f(B)

    def votes(s, t, blocks, cap, low, m=3):
        """K_t, and per pair of blocks the share of the energy of the bad level changes that joining the pair saves, weighted by log(K/low) + 0.1; only eigenvalues above low."""
        lam, v = s.top(t, blocks, m); out = {}
        if lam[0] <= low: return lam[0], out
        near = s.near
        for k in range(m):
            if lam[k] <= low: break
            E = np.array([v[list(b), k] @ s.qb(t, b) @ v[list(b), k] for b in blocks]); o = np.argsort(-E); tot = E.sum()
            for a in o[:3]:
                if E[a] < 0.05 * tot: break
                for p in set(o[:6]) | near[a]:
                    if p == a or len(blocks[a]) + len(blocks[p]) > cap: continue
                    key = (min(a, p), max(a, p))
                    if (k, key) in out: continue
                    j = tuple(sorted(blocks[a] + blocks[p])); x = v[list(j), k]
                    out[k, key] = max(E[a] + E[p] - x @ s.qb(t, j) @ x, 0) / tot * (np.log(lam[k] / low) + 0.1)
        r = {}
        for (k, key), g in out.items(): r[key] = r.get(key, 0) + g
        return lam[0], r

    def serve(s, pipe):
        while True:
            what, blocks, arg = pipe.recv()
            if what == "stop": return
            if what == "votes":
                D = np.array([[s.c.hop[np.ix_(s.c.sn[list(a)], s.c.sn[list(b)])].min() for b in blocks] for a in blocks]) if len(blocks) < 60 else s.dist(blocks)
                s.near = [set(np.where(D[a] <= 2)[0]) for a in range(len(blocks))]
                live = set(blocks); res = [(t, *s.votes(t, blocks, *arg)) for t in s.steps]
                s.cache = {k: q for k, q in s.cache.items() if k[1] in live}
            elif what == "try":                                          # arg: (steps, pairs); K_t of these steps after each of the joins
                res = []
                for t in set(arg[0]) & set(s.steps):
                    res.append((t, [s.top(t, join(blocks, *p))[0][0] for p in arg[1]]))
            elif what == "K": res = [(t, s.top(t, blocks)[0][0], {}) for t in s.steps]
            elif what == "over": res = [(t, *s.over(t, blocks)) for t in s.steps]
            pipe.send(res)

    def dist(s, blocks):
        n = len(blocks); M = np.zeros((n, s.c.N), bool)
        for i, b in enumerate(blocks): M[i, s.c.sn[list(b)]] = True
        R = np.array([s.c.hop[m].min(0) for m in M]); return np.array([[R[i][M[j]].min() for j in range(n)] for i in range(n)])


class Farm:
    def __init__(s, c, h, steps, procs):
        def work(pipe, mine): Steps(c, h, mine).serve(pipe)
        s.p = []
        for i in range(procs):
            a, b = Pipe(); p = Process(target=work, args=(b, steps[i::procs]), daemon=True); p.start(); s.p.append((a, p))

    def __call__(s, what, blocks, arg=None):
        for a, _ in s.p: a.send((what, blocks, arg))
        return sorted((x for a, _ in s.p for x in a.recv()), key=lambda x: x[0])

    def stop(s):
        for a, p in s.p: a.send(("stop", None, None)); p.join()


stat = lambda K: (float(np.median(K)), float(np.quantile(K, .9)), float(np.max(K)))
sizes = lambda B: (max(map(len, B)), sum(len(b)**2 for b in B))
reached = lambda K: np.quantile(K, .9) <= TARGET90 and np.max(K) <= TARGETMAX


def join(blocks, a, b): return [x for i, x in enumerate(blocks) if i not in (a, b)] + [tuple(sorted(blocks[a] + blocks[b]))]


def greedy(c, farm, cap, p=1.0, blocks=None, log=print):
    """Rule 4. One partition for all steps. Each turn every step with K_t > 10 (once 90 % of the steps are
    below 10: only those above 30) votes with its (up to three) level changes of largest loss: for each
    pair of a dominant block with another dominant or a neighbouring one, the exact share of the energy that joining the two saves, times log(K_t/10 or 30) + 0.1.
    The votes are summed over the steps and divided by the cost (|A||B|)^p; the best pairs without a common block (at least half the best) are joined.
    Above 30 (few steps): one join per turn, the one of the twelve best pairs that lowers sum log(K_t/30) over the bad steps most, K_t computed anew."""
    blocks = blocks or by_node(c); path, voters, low = [], set(), TARGET90
    while True:
        res = farm("votes", blocks, (cap, low)); K = np.array([r[1] for r in res]); score, who = {}, {}
        new = TARGET90 if np.quantile(K, .9) > TARGET90 else TARGETMAX
        if new != low and not reached(K): low = new; res = farm("votes", blocks, (cap, low))
        for t, _, v in res:
            for k, g in v.items(): score[k] = score.get(k, 0) + g; who.setdefault(k, []).append((t, g))
        path.append((*sizes(blocks), len(blocks), *stat(K), float((K > TARGET90).mean()))); log(f"    cap {cap}: largest {path[-1][0]:3d}  sum2 {path[-1][1]:6d}  blocks {len(blocks):3d}  K " + "/".join(f"{x:.3g}" for x in stat(K)) + f"  share > 10 {path[-1][-1]:.3f}")
        if reached(K): break
        rank = sorted(((g / (len(blocks[a]) * len(blocks[b]))**p, a, b) for (a, b), g in score.items() if g > 0.005), reverse=True)
        if not rank: break
        used, new = set(), []
        if low == TARGETMAX:
            bad = [r[0] for r in res if r[1] > low]; now = sum(np.log(r[1] / low) for r in res if r[1] > low); pairs = [(a, b) for _, a, b in rank[:12]]
            after = sum(np.maximum(np.log(np.array(x) / low), 0) for _, x in farm("try", blocks, (bad, pairs)))
            j = np.argmax([(now - z) / (len(blocks[a]) * len(blocks[b]))**p for z, (a, b) in zip(after, pairs)])
            if after[j] >= now: break
            rank = [(1.0, *pairs[j])]
        for g, a, b in rank:
            if g < rank[0][0] / 2: break
            if a in used or b in used: continue
            used |= {a, b}; new.append(tuple(sorted(blocks[a] + blocks[b]))); voters |= {t for t, x in who[a, b] if x > 0.05}
        blocks = [b for i, b in enumerate(blocks) if i not in used] + new
    return blocks, K, path, voters


def describe(c, blocks):
    """Carriers and distances of the stores that share a block with a store of another node."""
    M = [b for b in blocks if len(set(c.sn[list(b)])) > 1]; m = [q for b in M for q in b]
    cnt = lambda x: {str(k): int((x == k).sum()) for k in np.unique(x)}
    hops = np.array([max(c.hop[a, z] for a in c.sn[list(b)] for z in c.sn[list(b)]) for b in M]); S = []; far = []
    for b in M:
        n = np.unique(c.sn[list(b)]); i, j = np.triu_indices(len(n), 1); far += list(c.hop[n[i], n[j]]); S += list((np.abs(c.price[n[i]] - c.price[n[j]]) < 0.01).mean(1))
    if not M: return "no block over more than one node"
    return (f"{len(M)} blocks over several nodes ({len(m)} of {c.nq} stores): {cnt(c.car[m])}, all stores {cnt(c.car)}; pairs of their nodes: hops " +
            f"{dict(zip(*[x.tolist() for x in np.unique(far, return_counts=True)]))}, extent of a block median {np.median(hops):.0f} largest {hops.max()}; same price in {np.median(S):.2f} of the steps (median pair)")


def x3(state, caps=(4, 8, 16), p=1.0, h=2, procs=4, stride=1, tag=""):
    t0 = time.time(); c = Case(state); steps = list(range(0, T, stride)); os.makedirs(OUT, exist_ok=True); f = open(OUT + f"x3_{state.replace(':', '_')}{tag}.txt", "w")
    def log(x): print(x, flush=True); f.write(x + "\n"); f.flush()
    log(f"X3 {state}: sweep {c.sweep}, N {c.N}, stores {c.nq} at {len(np.unique(c.sn))} nodes, inside coordinates {c.nx}, steps {len(steps)}, followers within {h} hops, p {p}; N log N {c.N * np.log(c.N):.0f}")
    farm = Farm(c, h, steps, procs); save = {}
    def line(name, B, K): log(f"{name:34s} largest block {sizes(B)[0]:3d}  sum of squares {sizes(B)[1]:6d}  K median/90 %/largest " + " / ".join(f"{x:.3g}" for x in stat(K)) + f"  share of steps > 10: {(np.array(K) > 10).mean():.3f}, > 30: {(np.array(K) > 30).mean():.3f}  ({time.time() - t0:.0f} s)")
    B = by_node(c); r = farm("K", B); line("rule 1, stores of a node", B, [x[1] for x in r]); worst = sorted(r, key=lambda x: -x[1])[:5]; log("    worst steps " + ", ".join(f"{t}: {k:.3g}" for t, k, _ in worst))
    save["1"] = B
    B = balls(c); r = farm("over", B); line("rule 2, balls, best split per step", B, [x[1] for x in r]); line("rule 2, balls, even split", B, [x[2] for x in r])
    B = price_regions(c); r = farm("K", B); line("rule 3, price regions", B, [x[1] for x in r]); log("    " + describe(c, B)); save["3"] = B
    for cap in caps:
        B, K, path, voters = greedy(c, farm, cap, p, log=log); line(f"rule 4, greedy, at most {cap}", B, K); log(f"    target {'REACHED' if reached(K) else 'NOT reached'}; share of steps that forced a merge {len(voters) / len(steps):.3f}"); log("    " + describe(c, B)); save[f"4_{cap}"] = B
        log("    worst steps " + ", ".join(f"{steps[t]}: {K[t]:.3g}" for t in np.argsort(-K)[:5]))
        json.dump({k: [[int(q) for q in b] for b in v] for k, v in save.items()}, open(OUT + f"blocks_{state.replace(':', '_')}{tag}.json", "w"))
        if reached(K): break
    farm.stop(); return save


def reach(state, blocks="", hs=(1, 2, 3, 4, 6, 99), procs=3, stride=1):
    """K_t against the reach of the followers, for the stores of a node and for the partitions of a file FILE:KEY."""
    c = Case(state); f = open(OUT + f"reach_{state.replace(':', '_')}.txt", "a"); B = {"node": by_node(c)}
    if blocks: file, keys = blocks.rsplit(":", 1); B |= {k: [tuple(b) for b in json.load(open(file))[k]] for k in keys.split(",")}
    for h in hs:
        farm = Farm(c, h, list(range(0, T, stride)), procs); size = np.mean([len(c.region((b[0],), h)) for b in B["node"]])
        for k, b in B.items():
            x = f"{state} ch {c.i['ch']} blocks {k:6s} largest {sizes(b)[0]:3d} sum2 {sizes(b)[1]:6d}  followers within {h:2d} hops ({size:.0f} coordinates per node): K " + " / ".join(f"{z:.3g}" for z in stat([r[1] for r in farm("K", b)])); print(x, flush=True); f.write(x + "\n")
        farm.stop()


# ---------------------------------------------------------------- X4: the whole year

class Year:
    """G of the whole year (x[t], then e[t]; the year closes in a circle) and the sum of the exact solves of the steps and of the block chains."""
    def __init__(s, c, blocks, h=2):
        s.c, s.blocks = c, blocks; nx, nq = c.nx, c.nq; X, XD, DD, Wf, QB = [], [], [], [], []; s.light = []
        ext = [q for b in blocks for q in b]; ne = s.ne = len(ext); pos = np.cumsum([0] + [len(b) for b in blocks]); reg = [c.region(b, h) for b in blocks]
        jj, kk = np.nonzero(c.sn[:, None] == c.sn[None])
        dg = lambda v: sp.diags(v)
        for t in range(T):
            H = c.Lx.T @ dg(c.wl[:, t]) @ c.Lx + c.C.T @ dg(c.wr[:, t]) @ c.C + dg(np.r_[c.wu[:, t], np.zeros(c.nt), c.wk[:, t]]); X.append(H)
            s.light.append(c.Lx.T @ dg(c.wl[:, t]) @ c.Lx + dg(np.r_[c.wu[:, t], np.zeros(c.nt), c.wk[:, t]]))
            XD.append(sp.csr_matrix(c.C.T @ dg(c.wr[:, t]))[:, c.sn] @ dg(c.sl[:, t]))
            DD.append(sp.csr_matrix((c.wr[c.sn[jj], t] * c.sl[jj, t] * c.sl[kk, t], (jj, kk)), (nq, nq)) + dg(c.ws[:, t]))
            Hd = H.toarray(); R, Cc, V = [], [], []; qb = []
            for b, r, p in zip(blocks, reg, pos):
                q, w = c.q(t, Hd, b, r, follow=True); qb.append(q); i, j = np.meshgrid(r, p + np.arange(len(b)), indexing="ij"); R.append(i.ravel()); Cc.append(j.ravel()); V.append(w.ravel())
            Wf.append(sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), (nx, ne))); QB.append(sp.block_diag([sp.csr_matrix(q) for q in qb]))
        bd = lambda L: sp.block_diag(L, format="csr")
        s.X, s.XD, s.DD, s.Wf, QB = map(bd, (X, XD, DD, Wf, QB)); s.XDt, s.Wt = s.XD.T.tocsr(), s.Wf.T.tocsr()
        shift = lambda n: sp.kron(sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) + 1) % T)), (T, T)) - sp.eye(T), sp.eye(n), format="csr")
        s.D, s.De = shift(nq), shift(ne); s.E = sp.csr_matrix((np.ones(ne * T), (np.arange(ne * T), (np.arange(T)[:, None] * nq + np.array(ext)[None]).ravel())), (ne * T, nq * T))
        s.lev = c.lev.T.ravel(); s.nX, s.nE = nx * T, nq * T; s.n = s.nX + s.nE
        # inside solves with the balances kept as extra unknowns (their weights, up to 1/(0.35 MW)^2, would swamp those of the lines, 1/(10 GW)^2)
        s.dx = 1 / np.sqrt(s.X.diagonal()); s.C, s.L = sp.block_diag([c.C] * T, format="csr"), sp.block_diag([c.Lx] * T, format="csr"); s.wr, s.wl = c.wr.T.ravel(), c.wl.T.ravel()
        s.wx = np.c_[c.wu.T, np.zeros((T, c.nt)), c.wk.T].ravel(); s.ws = c.ws.T.ravel()
        s.R = sp.csr_matrix((c.sl.T.ravel(), ((np.arange(T)[:, None] * c.N + c.sn).ravel(), np.arange(nq * T))), (c.N * T, nq * T)); s.Rt, s.Ct, s.Lt = s.R.T.tocsr(), s.C.T.tocsr(), s.L.T.tocsr()
        Cs = sp.diags(np.sqrt(s.wr)) @ s.C @ sp.diags(s.dx); lt = sp.diags(s.dx) @ sp.block_diag(s.light) @ sp.diags(s.dx); del s.light
        s.fx = spl.splu(sp.bmat([[lt, Cs.T], [Cs, -sp.identity(c.N * T)]], format="csc"))
        S = s.De.T @ QB @ s.De + sp.diags(s.E @ s.lev); s.ds = 1 / np.sqrt(S.diagonal()); s.fs = s.factor(sp.diags(s.ds) @ S @ sp.diags(s.ds))
        s.nnz = (s.fx.L.nnz, s.fs.L.nnz)

    @staticmethod
    def factor(A): return spl.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    def steps(s, f): return s.dx * s.fx.solve(np.r_[s.dx * f, np.zeros(len(s.wr))])[:s.nX]

    def G(s, v):
        x, e = v[:s.nX], v[s.nX:]; d = s.D @ e; r = s.wr * (s.C @ x + s.R @ d)                       # through the limits: no cancellation
        return np.r_[s.Ct @ r + s.Lt @ (s.wl * (s.L @ x)) + s.wx * x, s.D.T @ (s.Rt @ r + s.ws * d) + s.lev * e]

    def P(s, f):
        """Steps with the levels held, plus chains: level paths of a block with their local followers."""
        g = s.E @ f[s.nX:] + s.De.T @ (s.Wt @ f[:s.nX]); y = s.ds * s.fs.solve(s.ds * g)
        return np.r_[s.steps(f[:s.nX]) + s.Wf @ (s.De @ y), s.E.T @ y]

    def rhs(s, seed=0):
        """random: a draw from N(0, G), as in perturb and solve; gas: energy of all gas units; half-year: hydro level, first minus second half."""
        c = s.c; rng = np.random.default_rng(seed); n = lambda w: (np.sqrt(w) * rng.standard_normal(w.shape))
        r, st = n(c.wr), np.zeros((T, c.nx)); st[:, :c.nu] = n(c.wu).T; st[:, c.nu + c.nt:] = n(c.wk).T; st += (c.C.T @ r + c.Lx.T @ n(c.wl)).T
        d = n(c.ws) + c.sl * r[c.sn]; rand = np.r_[st.ravel(), s.D.T @ d.T.ravel() + n(c.lev).T.ravel()]
        gas = np.zeros((T, c.nx)); gas[:, :c.nu] = (c.ucar == "gas") * DT / 1e6; h = np.where(np.arange(T) < T // 2, 1 / (T // 2), -1 / (T - T // 2)) / 1e6
        return {"random": rand, "gas": np.r_[gas.ravel(), np.zeros(s.nE)], "half-year": np.r_[np.zeros(s.nX), (h[:, None] * (c.car == "hydro")).ravel()]}

    def cg(s, f, tol=1e-11, most=2000):
        """Preconditioned conjugate gradients; relative errors in the energy norm per iteration (Hestenes and Stiefel: the tail sum of alpha r.z)."""
        x, r = np.zeros(s.n), f.copy(); z = s.P(r); p, rz = z.copy(), r @ z; r0, gain, res = rz, [], [1.0]
        for _ in range(most):
            Gp = s.G(p); a = rz / (p @ Gp); x += a * p; r -= a * Gp; z = s.P(r); new = r @ z; gain.append(a * rz); res.append(np.sqrt(max(new, 0) / r0)); p = z + new / rz * p; rz = new
            if res[-1] < tol: break
        g = np.r_[gain, 0.0]; err = np.sqrt(np.cumsum(g[::-1])[::-1] / g.sum())
        return x, err, np.array(res)

    def lanczos(s, m, k=10, seed=1):
        """Smallest eigenvalues of P G with error bounds and their functions; full orthogonalisation."""
        v = s.rhs(seed)["random"]; z = s.P(v); b = np.sqrt(v @ z); V, Z, al, be = [v / b], [z / b], [], []
        for j in range(m):
            w = s.G(Z[-1]); al.append(w @ Z[-1])
            for _ in range(2):
                M = np.array(Z) @ w; w = w - np.array(V).T @ M
            z = s.P(w); b = np.sqrt(w @ z); be.append(b); V.append(w / b); Z.append(z / b)
        lam, y = sl.eigh_tridiagonal(al, be[:-1])
        return lam, np.abs(be[-1] * y[-1]), (np.array(Z[:-1]).T @ y[:, :k])


def x4(state, rule="1", m=200):
    t0 = time.time(); c = Case(state); os.makedirs(OUT, exist_ok=True)
    if rule == "1": B = by_node(c)
    else: file, key = rule.rsplit(":", 1); B = [tuple(b) for b in json.load(open(file))[key]]
    f = open(OUT + f"x4_{state.replace(':', '_')}_{rule.split(':')[-1]}.txt", "w")
    def log(x): print(x, flush=True); f.write(x + "\n"); f.flush()
    Y = Year(c, B); log(f"X4 {state}: sweep {c.sweep}, N {c.N}, unknowns {Y.n}, rule {rule.split('/')[-1]}: blocks {len(B)}, largest {sizes(B)[0]}, sum of squares {sizes(B)[1]}; entries of the factors: steps {Y.nnz[0]:.3g}, chains {Y.nnz[1]:.3g}; set-up {time.time() - t0:.0f} s")
    for name, b in Y.rhs().items():
        t1 = time.time(); x, err, res = Y.cg(b); at = lambda e: [int(np.argmax(e <= z)) if (e <= z).any() else -1 for z in (1e-2, 1e-4, 1e-6, 1e-10)]
        g = b - Y.G(x); log(f"  {name:10s} iterations to 1e-2, 1e-4, 1e-6, 1e-10: error in the energy norm {at(err)}, residual in the norm of the preconditioner {at(res)}; |b - Gx|/|b| scaled by diag(G) at the end {np.sqrt((g**2 / Y.diag()).sum() / (b**2 / Y.diag()).sum()):.1e}; {(time.time() - t1) / len(err):.2f} s per iteration")
    lam, bound, F = Y.lanczos(m); log("  smallest eigenvalues " + " ".join(f"{a:.3g}" + ("" if b < .05 * a else f"(±{b:.1g})") for a, b in zip(lam[:10], bound[:10])) + f"; largest {lam[-1]:.3g}; number below 0.1: {(lam < .1).sum()}, below 0.3: {(lam < .3).sum()}, Lanczos steps {m}")
    for k in range(3): log(f"    function {k + 1}: " + Y.who(F[:, k]))
    log(f"  {time.time() - t0:.0f} s"); return Y, lam


def _diag(s): return np.r_[s.X.diagonal(), s.D.T.multiply(s.D.T) @ s.DD.diagonal() + s.lev]


def _who(s, v):
    """Where a function lives: shares of its energy by step, and of the change of the levels (weighted by the full step energy) by store."""
    c = s.c; e = v[s.nX:].reshape(T, c.nq); d = (np.roll(e, -1, 0) - e); x = v[:s.nX].reshape(T, c.nx); y = (s.X @ v[:s.nX] + s.XD @ d.ravel()).reshape(T, c.nx); z = (s.XDt @ v[:s.nX] + s.DD @ d.ravel()).reshape(T, c.nq)
    E = (x * y).sum(1) + (d * z).sum(1); L = (c.lev.T * e**2).sum(1); tot = E.sum() + L.sum(); o = np.argsort(-E)[:3]
    a = np.abs(d).max(0); q = np.argsort(-a)[:5]
    return f"energy in the steps {', '.join(f'{t}: {E[t] / tot:.2f}' for t in o)}; at the level limits {L.sum() / tot:.2f}; largest changes of level (MWh, relative) " + ", ".join(f"{c.car[i]}@{c.sn[i]} {d[np.abs(d[:, i]).argmax(), i] / a.max():+.2f}" for i in q)


Year.diag, Year.who = _diag, _who


# ---------------------------------------------------------------- checks

def check():
    known = {"ref40": ((1.7, 10, 682), 1), "ref76late": ((4.1, 41, 231), 4)}
    for state, (k, stride) in known.items():
        c = Case(state); S = Steps(c, 2, range(0, T - 1, stride)); B = by_node(c); K = [S.top(t, B)[0][0] for t in S.steps]
        print(f"{state}: rule 1, {len(K)} steps: " + " / ".join(f"{x:.4g}" for x in stat(K)) + f"   note: {k}", flush=True)
        if state == "ref40": c40, K40 = c, K
    c = c40; S = Steps(c, 2, [int(np.argmax(K40)), 100, 200]); B = by_node(c); B = [tuple(sorted(B[0] + B[1] + B[2])), *B[3:]]      # with a joint block
    rows = lambda t: (np.r_[np.c_[np.diag(np.sqrt(c.wu[:, t])), np.zeros((c.nu, c.nt + c.nk))], np.sqrt(c.wl[:, t])[:, None] * c.Ld, np.c_[np.zeros((c.nk, c.nu + c.nt)), np.diag(np.sqrt(c.wk[:, t]))],
                            np.sqrt(c.wr[:, t])[:, None] * c.Cd, np.zeros((c.nq, c.nx))],
                      np.r_[np.zeros((c.nu + len(c.wl) + c.nk, c.nq)), np.sqrt(c.wr[:, t])[:, None] * (np.arange(c.N)[:, None] == c.sn) * c.sl[:, t], np.diag(np.sqrt(c.ws[:, t]))])
    def least(t, b, X):                                                   # least squares over the limits themselves, no normal equations
        A, D = rows(t); A, D = A[:, X], D[:, list(b)]; n = np.linalg.norm(A, axis=0); R = D - (A / n) @ np.linalg.lstsq(A / n, D, rcond=None)[0]; return R.T @ R
    for t in S.steps:
        F = least(t, range(c.nq), np.arange(c.nx)); M = np.zeros_like(F)
        for b in B: M[np.ix_(b, b)] = least(t, b, c.region(b, 2))
        d = 1 / np.sqrt(np.diag(F)); print(f"  step {t}: K_t {S.top(t, B)[0][0]:.8g}, dense by least squares {sl.eigh(M * d[:, None] * d, F * d[:, None] * d, eigvals_only=True)[-1]:.8g}", flush=True)
    Y = Year(c, B); rng = np.random.default_rng(3); u, v = rng.standard_normal((2, Y.n)) * np.sqrt(Y.diag()); a, b = u @ Y.P(v), v @ Y.P(u)
    print(f"preconditioner: u.Pv {a:.12g}, v.Pu {b:.12g}; u.Pu, v.Pv {u @ Y.P(u):.4g}, {v @ Y.P(v):.4g}; smallest pivot of the chains {Y.fs.U.diagonal().min():.2g}")
    sys.argv = ["x", "1"]; src = open(REPO + "/theory/scripts/check_needed.py").read(); src = src[:src.index("    solve = year_solver(G, nl, nx)")] + "    return locals()\n"
    os.environ["THEORY_SCRIPTS"] = REPO + "/theory/scripts"; ns = {"__name__": "x", "__file__": REPO + "/theory/scripts/check_needed.py"}; exec(compile(src, "cn", "exec"), ns); L = ns["state"](0)
    G, nl, nx = L["G"], L["nl"], L["nx"]; ix = np.r_[(np.arange(T)[:, None] * nl + np.arange(nx)).ravel(), (np.arange(T)[:, None] * nl + nx + np.arange(nl - nx)).ravel()]
    w = u / Y.diag(); z = np.zeros(Y.n); z[ix] = w; g = (G @ z)[ix]; print(f"G against check_needed.py: relative difference of G u {np.abs(g - Y.G(w)).max() / np.abs(g).max():.1e}")
    solve = ns["year_solver"](G, nl, nx)
    for name, f in Y.rhs().items():
        x, err, res = Y.cg(f, tol=1e-13); z[ix] = f; y = solve(z)[ix, 0]
        for _ in range(3): z[ix] = f - Y.G(y); y = y + solve(z)[ix, 0]
        e = x - y; print(f"  CG against the direct solver, {name}: energy norm of the difference / of the solution {np.sqrt(abs(e @ Y.G(e)) / (y @ f)):.1e}, {len(res) - 1} iterations")
    lam, bound, _ = Y.lanczos(250); print("  smallest eigenvalues by Lanczos " + " ".join(f"{x:.5g}" for x in lam[:4]) + f"; bound 1/(2 + 3 K) for K {S.top(S.steps[0], B)[0][0]:.4g}")


if __name__ == "__main__":
    os.chdir(REPO); a = [z for z in sys.argv[2:] if "=" not in z]; kw = dict(z.split("=", 1) for z in sys.argv[2:] if "=" in z)
    if sys.argv[1] == "check": check()
    elif sys.argv[1] == "x3": x3(a[0], tuple(int(z) for z in kw.get("caps", "4,8,16").split(",")), float(kw.get("p", 1)), int(kw.get("h", 2)), int(kw.get("procs", 4)), int(kw.get("stride", 1)), kw.get("tag", ""))
    elif sys.argv[1] == "reach": reach(a[0], kw.get("blocks", ""), [int(z) for z in kw.get("hs", "1,2,3,4,6,99").split(",")], stride=int(kw.get("stride", 1)))
    elif sys.argv[1] == "x4": x4(a[0], kw.get("rule", "1"), int(kw.get("m", 200)))
