"""Loss factor K_t of store chains with local followers (theory/reviews/02_sparsity.md, Proposition S), step by step on a sampled state.

K_t = largest eigenvalue of sum_n q_t^n against q_t: least energy of a change of the store levels when each node's stores are followed only
within h hops, against followers anywhere. G as in check_needed.py. Written by the reviewer of 2026-12-23.

  python -I theory/scripts/check_store_chains.py 40|76|76late STEPS FIRST HOPS[,HOPS] STRIDE      e.g. 40 364 0 1,2,3,19 1   (8 s)
"""
import os, sys, time
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
t00 = time.time()
repo = os.path.dirname(os.path.abspath(__file__))
os.environ["THEORY_SCRIPTS"] = repo
NAME, TW, T0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
src = open(repo + "/check_needed.py").read()
src = src[:src.index("    # gradients: TWh")] + "    return locals()\n"
src = src.replace('load_case("40")', f'load_case("{NAME}")').replace('CASES["40"]', f'CASES["{NAME}"]')
ns = {"__name__": "x", "__file__": repo + "/check_needed.py"}
exec(compile(src, "cn", "exec"), ns)
L = ns["state"](0)
G, nl, nx, nq, N, nu, nt, nk = (L[k] for k in ("G", "nl", "nx", "nq", "N", "nu", "nt", "nk"))
c, Q, U, un, TH, k0, k1, l0, l1 = (L[k] for k in ("c", "Q", "U", "un", "TH", "k0", "k1", "l0", "l1"))
print(f"{NAME}: N {N}, stores {nq}, in-step coordinates {nx}, set-up {time.time()-t00:.1f} s", flush=True)
sn = c["sn"][Q]
steps = np.arange(T0, T0 + TW)
g = {}
for t in steps:                       # step t couples x_t, e_t, e_{t+1}
    b = G[t*nl:(t+1)*nl][:, np.r_[t*nl:(t+1)*nl, (t+1)*nl:(t+2)*nl]].toarray()
    g[t] = b
A = np.zeros((N, N), bool); A[l0, l1] = A[l1, l0] = A[k0, k1] = A[k1, k0] = True
hop = np.full((N, N), 99); np.fill_diagonal(hop, 0); cur = np.eye(N, dtype=bool)
for h in range(1, 20):
    cur = (cur.astype(int) @ (A | np.eye(N, dtype=bool)).astype(int)) > 0
    hop[(hop == 99) & cur] = h


E = np.arange(nq); hs = [int(x) for x in sys.argv[4].split(",")]; K = {h: [] for h in hs}
def q(t, X, E):
    XX = g[t][np.ix_(X, X)]; d = 1/np.sqrt(np.diag(XX)); C = d[:, None]*g[t][np.ix_(X, nl+nx+E)]
    return -g[t][np.ix_(nx+E, nl+nx+E)] - C.T @ sl.cho_solve(sl.cho_factor(XX*d[:, None]*d), C)
reg = {(j, h): (np.where(sn == j)[0], np.r_[np.where(hop[j][un[U]] <= h)[0], nu + np.where(hop[j][TH] <= h)[0],
       nu+nt+np.where((hop[j][k0] <= h) & (hop[j][k1] <= h))[0]].astype(int)) for j in np.unique(sn) for h in hs}
for t in steps[::int(sys.argv[5])]:
    full = q(t, np.arange(nx), E); full = (full+full.T)/2; d = 1/np.sqrt(np.diag(full)); F = full*d[:, None]*d
    for h in hs:
        B = np.zeros_like(F)
        for j in np.unique(sn):
            e, X = reg[j, h]; B[np.ix_(e, e)] = q(t, X, e)
        K[h].append(sl.eigh((B+B.T)/2*d[:, None]*d, F, eigvals_only=True)[-1])
for h in hs: print(f"{NAME} followers within {h} hops: K_t over {len(K[h])} steps, median {np.median(K[h]):.3g}, 90 % {np.quantile(K[h], .9):.3g}, largest {max(K[h]):.3g}", flush=True)
print(f"{time.time()-t00:.1f} s")
