"""The quadratic proxy against the measured exchange arms (theory/03_certificate.md).
Per step and chain, all else held: features z = (gas/w, line flow/w, link/w) with 1/w^2 the Hessian of the log barrier of each box at the mean
state (mean over the final states of the arms); a move is a direction phi in feature space, its heat bath the projection phi phi'/|phi|^2
(Theorem 1 is exact for this proxy). Prediction: autocorrelation of the half-year export contrast per sweep, tau_100 as in move_ladder.md §13.
   env/venv/bin/python theory/scripts/certificate.py results/theory/grid76.h5 results/gcomb/lags76.log [steps] [procs]
Environment: EPS_GAS, EPS_LINE (MW), the floors of the distances to a wall (default 5 and 1); NEW=1 adds arms that are not built:
 H    every tree cell once, along the proxy's response to "mean of A minus mean of B" (projection of that functional)
 R    every gas node once, along the proxy's response to that node's output (the others follow so that tight lines stay put)
 W<n> n whole-grid pairs, first node with probability ~ w^2, second uniform (Corollary 2 of theory/01 without lines)
 O    every loop flow once: 1 MW around a loop of links and lines (the difference of two templates of one gas node; no gas unit moves)
OBS=net: the net export (lines and links across the cut) instead of the export over AC lines only, which is what `exph` of the ladder counts.
 K<n> n whole-grid pairs drawn with probability ~ |phi|^2 (the choice p_j ~ l_j of Theorem 1) instead of uniformly"""
import os, sys, re, numpy as np, h5py
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import svd
f = h5py.File(sys.argv[1]); g = lambda k: np.array(f[k]).T
N, T = int(f["N"][()]), int(f["T"][()]); Df, Du = g("Df"), g("Du"); ptr, cols = g("cols_ptr"), g("cols") - 1
bus0, bus1, ls, cap = g("bus0") - 1, g("bus1") - 1, g("ls"), g("cap"); nodes = g("nodes") - 1; kap = g("kappa"); phi = g("phi")
L, U = Df.shape[0], Du.shape[0]; col = [cols[ptr[n] - 1:ptr[n + 1] - 1] for n in range(N)]
Kc = Df.shape[1]; node_of = np.empty(Kc, int)
for n in range(N): node_of[col[n]] = n
names = [x.decode() if isinstance(x, bytes) else x for x in f["names"][()]]
Y, F, V = (np.stack([np.array(f[f"states/{m}/{k}"]).T for m in names]) for k in "yfu")   # (runs, chain, step, .)
ybar, fbar, ubar = Y.mean(0), F.mean(0), V.mean(0)
pa, pb = g("merge_ptrA") - 1, g("merge_ptrB") - 1; mA, mB = g("mergeA") - 1, g("mergeB") - 1
merges = [(mA[pa[i]:pa[i + 1]], mB[pb[i]:pb[i + 1]]) for i in range(len(pa) - 1)]
isgas = np.zeros(N, bool); isgas[nodes] = True; ng = len(nodes)
EG, EL = float(os.environ.get("EPS_GAS", 5)), float(os.environ.get("EPS_LINE", 1))
across = np.where((phi[bus0] > 0) & (phi[bus1] <= 0), 1., 0) - np.where((phi[bus1] > 0) & (phi[bus0] <= 0), 1., 0)

acrossU = (lambda b0, b1: np.where((phi[b0] > 0) & (phi[b1] <= 0), 1., 0) - np.where((phi[b1] > 0) & (phi[b0] <= 0), 1., 0))(g("lbus0") - 1, g("lbus1") - 1)

def pair_law(kind):                                       # probability of the unordered pair {n, m} per draw
    P = np.zeros((N, N))
    if kind == "G":
        P[np.ix_(nodes, nodes)] = 1 / (ng * (ng - 1)); np.fill_diagonal(P, 0)
    else:
        cells = [np.array([n for n in np.r_[a, b] if isgas[n]]) for a, b in merges]
        for n in nodes:
            of = [c for c in cells if n in c and len(c) > 1]; w = np.array([1 / len(c) for c in of]); w /= w.sum()
            for c, x in zip(of, w):
                m = c[c != n]; P[n, m] += x / len(m) / ng
    assert abs(P.sum() - 1) < 1e-9                        # one draw
    return P + P.T

def all_loops():
    """Every loop flow of 1 MW: (line flows in MW, link utilizations) per column, their number of independent ones, and the templates' line flows recomputed with the
    same operator (they agree to 1e-5, too coarse for a rank). The templates hold only some of the loops (9 of 22 independent ones at 76 nodes, 1 of 7 at 40): a link
    inside one AC island returns over the lines; a link between islands closes over a tree of islands (largest links); plus the templates' loops."""
    lb, l0, l1 = g("lb"), g("lbus0") - 1, g("lbus1") - 1; isl = np.arange(N)
    def join(a, b): isl[isl == isl[a]] = isl[b]
    for a, b in zip(bus0, bus1): join(a, b)
    comp = isl.copy(); tree = []
    for e in np.argsort(-cap, kind="stable"):
        if isl[l0[e]] != isl[l1[e]]: tree.append(e); join(l0[e], l1[e])
    A = np.zeros((L, N)); A[np.arange(L), bus0] = 1; A[np.arange(L), bus1] = -1; flow = lb[:, None] * A @ np.linalg.pinv(A.T @ (lb[:, None] * A), rcond=1e-12, hermitian=True)
    ids = {c: i for i, c in enumerate(np.unique(comp))}; J = np.zeros((len(ids), U))
    for e in range(U): J[ids[comp[l0[e]]], e] += 1; J[ids[comp[l1[e]]], e] -= 1
    out = []
    for e in range(U):
        if e in tree: continue
        q = np.zeros(U); q[e] = 1
        if tree: q[tree] -= np.linalg.lstsq(J[:, tree], J[:, e], rcond=None)[0]
        q[np.abs(q) < 1e-9] = 0; assert np.abs(J @ q).max() < 1e-9
        inj = np.zeros(N); np.add.at(inj, l0, -q); np.add.at(inj, l1, q); out.append(np.r_[flow @ inj, q / cap])
    M = np.zeros((N, Kc)); M[node_of, np.arange(Kc)] = 1; ref = int(np.flatnonzero((np.abs(Df).sum(0) + np.abs(Du).sum(0)) == 0)[0]); M[node_of[ref]] -= 1
    for e in range(U): M[l0[e]] -= cap[e] * Du[e]; M[l1[e]] += cap[e] * Du[e]
    D = flow @ M; assert np.abs(D - Df).max() < 1e-3; n_ind = len(out)
    for n in range(N):
        for i, x in enumerate(col[n]): out += [np.r_[D[:, x] - D[:, y], Du[:, x] - Du[:, y]] for y in col[n][i + 1:]]
    out = np.array(out); return out[np.unique(np.round(out, 6), axis=0, return_index=True)[1]].T, n_ind, D

LAW = {k: pair_law(k) for k in "GN"}
nc = np.array([len(col[n]) for n in range(N)])
def widths(c, t):
    y, k = ybar[c, t], kap[c]; e = EG
    wy = (1 / (np.maximum(y, 0) + e)**2 + 1 / (np.maximum(k - y, 0) + e)**2)**-.5
    s = lambda x, m: (1 / np.maximum(m - x, EL)**2 + 1 / np.maximum(m + x, EL)**2)**-.5
    return wy, s(fbar[c, t], ls), s(ubar[c, t] * cap, cap) / cap

def operators(c, t):
    wy, wf, wu = widths(c, t); Q = np.zeros((N + L + U, Kc)); Q[node_of, np.arange(Kc)] = 1 / wy[node_of]
    Q[N:N + L] = Df / wf[:, None]; Q[N + L:] = Du / wu[:, None]
    keep = isgas[node_of]; G = Q.T @ Q; dg = np.diag(G); nrm = dg[:, None] + dg[None, :] - 2 * G
    ops = {}; q = np.where(isgas, wy**2, 0); PW = np.outer(q / q.sum(), isgas / (ng - 1.)); np.fill_diagonal(PW, 0); PW = PW / PW.sum()
    for k, P in {**LAW, "W": PW + PW.T}.items():
        W = P[np.ix_(node_of, node_of)] / (nc[node_of][:, None] * nc[node_of][None, :])
        W = np.where((node_of[:, None] != node_of[None, :]) & keep[:, None] & keep[None, :] & (nrm > 0), W / np.maximum(nrm, 1e-300), 0)
        ops[k] = Q @ (np.diag(W.sum(1)) - W) @ Q.T        # per draw
        if k == "G":                                      # p ~ |phi|^2: every pair with the same weight p/|phi|^2
            R = np.where(W > 0, P[np.ix_(node_of, node_of)] / (nc[node_of][:, None] * nc[node_of][None, :]), 0)
            R = R / (np.triu(R * nrm).sum()); ops["K"] = Q @ (np.diag(R.sum(1)) - R) @ Q.T
    y, kk = np.maximum(ybar[c, t], 0), kap[c]; m = np.where(isgas, y * np.maximum(1 - y / np.maximum(kk, 1e-9), 0), 0); C = 0; Cs = []
    first = np.array([col[n][0] for n in range(N)])
    for a, b in merges:
        if m[a].sum() <= 0 or m[b].sum() <= 0: continue
        d = np.zeros(N); d[a] = m[a] / m[a].sum(); d[b] = -m[b] / m[b].sum(); v = Q[:, first] @ d; Cs.append(v / np.linalg.norm(v))
    Cs = np.array(Cs).T; ops["C"] = Cs @ Cs.T             # every cell once
    a = np.zeros(N + L + U); a[N:N + L] = across * wf
    if os.environ.get("OBS") == "net": a[N + L:] = acrossU * cap * wu
    B = Q[:, keep]; B = B - B.mean(1, keepdims=True); u, s, _ = svd(B, full_matrices=False, lapack_driver="gesvd"); u = u[:, s > 1e-9 * s[0]]
    out = {k: u.T @ M @ u for k, M in ops.items()}; Hs = []
    for A, B_ in merges:
        A, B_ = A[isgas[A]], B_[isgas[B_]]
        if len(A) and len(B_):
            m = np.zeros(N + L + U); m[A] = wy[A] / len(A); m[B_] = -wy[B_] / len(B_); v = u.T @ m; Hs.append(v / np.linalg.norm(v))
    Hs = np.array(Hs).T; out["H"] = Hs @ Hs.T
    Lo = {}
    for n in nodes:                                       # the loop does not depend on the node, only on the two links: keep each once
        for i, x in enumerate(col[n]):
            for y_ in col[n][i + 1:]: Lo.setdefault(tuple(np.round(np.r_[Du[:, x] - Du[:, y_], Df[:, x] - Df[:, y_]], 8)), Q[:, x] - Q[:, y_])
    Lo = u.T @ np.array(list(Lo.values())).T; Lo = Lo / np.linalg.norm(Lo, axis=0); out["O"] = Lo @ Lo.T
    V_ = u.T[:, nodes]; V_ = V_ / np.linalg.norm(V_, axis=0); out["R"] = V_ @ V_.T
    return out, u.T @ a

def terms(arm):
    return [(x[0], 1 if x in "CHRO" else int(x[1:])) for x in arm.replace("@R", "").split("+")]

def one(ct, arms):
    ops, a = operators(*ct); v = a @ a; out = []
    k = np.arange(1, 101)
    for arm in arms:
        w, E = np.linalg.eigh(sum(n * ops[x] for x, n in terms(arm))); q = (E.T @ a)**2
        out.append(q @ np.exp(-np.outer(np.maximum(w, 0), k)))
    return v, np.array(out)
def tight(ct): return int((ls - np.abs(fbar[ct]) < 0.05 * ls).sum())
def work(args): return [one(ct, args[1]) for ct in args[0]]

if __name__ == "__main__":
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 60; np_ = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    meas = {}
    for l in open(sys.argv[2]):
        r = re.match(r"n\d+_t24_(\S+)\s+(\d+) \|(.*)", l)
        if r and not re.search(r"[LM]", r[1]):
            blk = r[3].split("|"); x = re.findall(r"-?\d+\.\d+", blk[1]); meas[r[1]] = [float(z) for z in x]; meas[r[1]] += [float(re.findall(r"-?\d+\.\d+", blk[0])[3])]
    NEW = ["O", f"G{N}+O", f"N{N}+G4+O", f"C+N{N}+G4+O", "G4+O", "G1+O", "R", f"R+N{N}", f"R+G{N}", f"R+N{N}+G4", f"R+C+N{N}+G4", f"H+R+N{N}", f"W{N}", "H", f"H+N{N}", f"H+N{N}+G4", f"H+N{N}+G16", f"H+G{N}", f"C+G{N}", f"K{N}", f"G{4*N}", f"G{16*N}"] if os.environ.get("NEW") else []
    arms = [a for a in meas if "@R" not in a] + NEW; ts = np.unique(np.linspace(0, T - 1, ns).astype(int)); jobs = [(c, t) for c in range(4) for t in ts]
    with ProcessPoolExecutor(np_) as ex: res = sum(ex.map(work, [(jobs[i::4 * np_], arms) for i in range(4 * np_)]), [])
    v = np.array([r[0] for r in res]); R = np.array([r[1] for r in res]).sum(0) / v.sum()
    print(f"sd of the export contrast: proxy {24e-6 * np.sqrt(v.sum() / 4 * T / len(ts)):.2f} TWh")
    print("arm           predicted: rho(10) rho(30) rho(100) tau_100 | measured: rho(10) rho(30) rho(100) tau_100 (se)  | measured hydro tau_100")
    P, M = [], []
    for i in np.argsort([meas[a][3] for a in arms if a in meas]):
        a = arms[i]; r = R[i]; tau = 1 + 2 * r.sum(); m = meas[a]; P.append(tau); M.append(m[3])
        print(f"{a:12s} {r[9]:18.2f} {r[29]:7.2f} {r[99]:7.2f} {tau:8.1f} | {m[0]:17.2f} {m[1]:7.2f} {m[2]:7.2f} {m[3]:8.1f} ({m[4]:.0f}) | {m[5]:.0f}")
    if NEW:
        order = sum([jobs[i::4 * np_] for i in range(4 * np_)], []); k = np.array([tight(j) for j in order]); X = np.array([r[1].sum(1) for r in res])
        cut = np.unique(np.quantile(k, [.33, .67])); bin_ = np.digitize(k, cut, right=True); names_ = [f"G{N}", f"R+N{N}+G4"]; al = [arms.index(z) for z in names_]
        for h in np.unique(bin_):                         # disjoint groups of steps
            m = bin_ == h; print(f"{m.sum()} steps with {k[m].min()}-{k[m].max()} lines within 5 % of the limit: share of variance {v[m].sum() / v.sum():.2f}, tau_100 " + ", ".join(f"{z} {1 + 2 * X[m][:, i].sum() / v[m].sum():.0f}" for z, i in zip(names_, al)))
        print("not built:  " + "   ".join(f"{a} {1 + 2 * R[len(P) + i].sum():.1f}" for i, a in enumerate(NEW)))
    rk = lambda x: np.argsort(np.argsort(x)); print(f"rank correlation of tau_100: {np.corrcoef(rk(P), rk(M))[0, 1]:.2f} over {len(P)} arms")
