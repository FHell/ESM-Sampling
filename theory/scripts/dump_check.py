"""The proxy of certificate.py with the nodal dump as a second kind of unit (theory/07_dump_exchange.md): coordinates gas, dump, line flows, link flows.
Prediction for the total dump of a step (= total gas up to a constant, storage held) and the slowest mode, for the moves of the full sweep and for joint exchanges.
 G<n> n gas-gas pairs over the grid; E<n> n pairs whose ends are gas or dump, half each; l gas against dump at each node once; a every voltage angle once and
 k every link once, the dump of the nodes takes the difference (the plain families); O loops; J joint exchanges (basis of largest volume from the mean state),
 J1, J2 the same with the basis from one final state of an arm; X, X1, X2 only those of them that move a tight line or link (all other tight coordinates held).
 P<n> n gas pairs like G, but every template re-routed over the DC links by the loop flows that make it cheapest (least squares in the widths); R<n> the same with ends
 gas or dump like E; Q the loops made orthogonal in the same metric, each once. Without a mark the widths of the mean state, ' and " those of one final state.      env/venv/bin/python theory/scripts/dump_check.py results/theory/grid76.h5 [steps] [procs]
 STEPS=out.csv writes the slow part of every step (chains and steps from 1)."""
import sys
sys.argv = [sys.argv[0], sys.argv[1], "-"] + sys.argv[2:]
from certificate import *
import certificate as ce
from scipy.linalg import qr
RR = np.stack([np.array(f[f"states/{m}/r"]).T for m in names]).astype(float); DU = np.maximum(-RR, 0); dbar = DU.mean(0); lb = g("lb"); lb0, lb1 = g("lbus0") - 1, g("lbus1") - 1
ARMS = [f"l+a+k+G{N}", f"l+a+k+G{N}+O", f"l+a+k+E{N}+O", f"l+a+k+G{4*N}+O", f"l+G{N}+O", "J", "J1", "l+a+k+J1", "J1+J2", f"l+a+k+E{N}+J1", f"l+a+k+G{N}+X", f"l+a+k+G{N}+X1", f"l+a+k+G{N}+X1+X2", f"l+a+k+P{N}+Q", f"l+a+k+P{N}+Q'", f"l+a+k+P'{N}+Q'", f"l+a+k+P'{N}+Q'+P\"{N}+Q\"", f"l+a+k+P'4+Q'", f"l+a+k+P'16+Q'", f"l+a+k+R'{N}+Q'", f"l+P'{N}+Q'"]
LOOPS, NLOOP, Df = all_loops(); ce.Df = Df
if os.environ.get("STEPS"): ARMS = ARMS[:2] + ["J", "J1", "l+a+k+J1"]     # STEPS=file.csv: the slow part step by step (of the first two arms)
LAGS = np.array([1, 10, 100, 500, 1500])


def count(x): return 1 if x[0] in "JXOlakQ" else int(x.lstrip("GEPR'\""))


def volume_basis(u):
    J = qr(u.T, mode="r", pivoting=True)[1][:u.shape[1]].copy()
    for _ in range(2000):
        Z = np.linalg.solve(u[J].T, u.T).T; b, k = np.unravel_index(np.argmax(np.abs(Z)), Z.shape)
        if abs(Z[b, k]) <= 1.01: return J
        J[k] = b
    raise RuntimeError("no convergence")


def study(ct):
    c, t = ct; wy, wf, wu = widths(c, t); wd = dbar[c, t] + EG; w = np.r_[wy, wd, wf, wu]; first = np.array([col[n][0] for n in range(N)]); nodes_g = np.where(isgas)[0]
    net = np.vstack([Df, Du]); nK = Kc; Bg = np.zeros((2 * N + L + U, nK)); Bg[node_of, np.arange(nK)] = 1; Bg[2 * N:] = net; Bg = Bg[:, isgas[node_of]]      # +1 MW injected by gas
    Bd = np.zeros((2 * N + L + U, nK)); Bd[N + node_of, np.arange(nK)] = -1; Bd[2 * N:] = net                                                                  # +1 MW injected by dumping less
    Lm = np.zeros((2 * N + L + U, LOOPS.shape[1])); Lm[2 * N:] = LOOPS
    A = np.hstack([Bg, Bd]); A = np.hstack([A - A.mean(1, keepdims=True), Lm]) / w[:, None]; u, s, _ = svd(A, full_matrices=False, lapack_driver="gesvd"); u = u[:, s > 1e-9 * s[0]]; d = u.shape[1]; assert d == ng + N - 1 + NLOOP, (d, ng, N, NLOOP)
    ng_, nd_ = node_of[isgas[node_of]], node_of
    def unit(X): X = u.T @ (X / w[:, None]); return X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)
    def pairs(X, own, prob):                                    # all pairs of columns of X at different nodes, weights prob (matrix over columns)
        Xu = u.T @ (X / w[:, None]); G = Xu.T @ Xu; q = np.diag(G)[:, None] + np.diag(G)[None] - 2 * G; W = np.where((own[:, None] != own[None]) & (q > 1e-18), prob / np.maximum(q, 1e-300), 0)
        return Xu @ (np.diag(W.sum(1)) - W) @ Xu.T
    ops = {}; cg = 1 / nc[ng_]; P = np.outer(cg, cg) * (ng_[:, None] != ng_[None]); ops["G"] = pairs(Bg, ng_, P / P.sum() * 1.0)
    own = np.r_[ng_, nd_]; e = np.r_[cg / cg.sum(), (1 / nc[nd_]) / (1 / nc[nd_]).sum()] / 2; P = np.outer(e, e) * (own[:, None] != own[None]); ops["E"] = pairs(np.hstack([Bg, Bd]), own, P / P.sum())
    Xl = np.zeros((2 * N + L + U, len(nodes_g))); Xl[nodes_g, np.arange(len(nodes_g))] = 1; Xl[N + nodes_g, np.arange(len(nodes_g))] = 1; Xl = unit(Xl); ops["l"] = Xl @ Xl.T
    Xa = np.zeros((2 * N + L + U, N))
    for e_ in range(L):
        for n, sg in ((bus0[e_], 1.), (bus1[e_], -1.)):
            Xa[2 * N + e_, n] += sg * lb[e_]; Xa[N + bus0[e_], n] -= sg * lb[e_]; Xa[N + bus1[e_], n] += sg * lb[e_]
    Xk = np.zeros((2 * N + L + U, U)); Xk[2 * N + L + np.arange(U), np.arange(U)] = 1; Xk[N + lb0, np.arange(U)] -= cap; Xk[N + lb1, np.arange(U)] += cap
    out_of_space = max(np.linalg.norm(X / w[:, None] - u @ (u.T @ (X / w[:, None])), axis=0).max() / np.linalg.norm(X / w[:, None], axis=0).max() for X in (Xa, Xk))
    for nm, X in (("a", Xa), ("k", Xk)): X = unit(X); X = X[:, np.linalg.norm(X, axis=0) > .5]; ops[nm] = X @ X.T
    Lm = unit(Lm); ops["O"] = Lm @ Lm.T
    kinds = {}
    for nm, run in (("J", None), ("J1", -1), ("J2", 1)):
        if run is None: ww = w
        else:
            keep = ce.ybar[c, t].copy(), ce.fbar[c, t].copy(), ce.ubar[c, t].copy(); ce.ybar[c, t], ce.fbar[c, t], ce.ubar[c, t] = Y[run, c, t], F[run, c, t], V[run, c, t]
            a_, b_, c_ = widths(c, t); ww = np.r_[a_, DU[run, c, t] + EG, b_, c_]; ce.ybar[c, t], ce.fbar[c, t], ce.ubar[c, t] = keep
        J = volume_basis(np.linalg.qr(u * (w / ww)[:, None])[0]); D = np.linalg.solve(u[J], np.eye(d)); Zw = u @ D; D = D / np.linalg.norm(D, axis=0); ops[nm] = D @ D.T; ops[nm.replace("J", "X")] = D[:, J >= 2 * N] @ D[:, J >= 2 * N].T
        mark = {None: "", -1: "'", 1: '"'}[run]; Lr = np.zeros((2 * N + L + U, LOOPS.shape[1])); Lr[2 * N:] = LOOPS; o, so, _ = svd(Lr / ww[:, None], full_matrices=False, lapack_driver="gesvd"); o = o[:, :NLOOP]
        assert so[NLOOP - 1] > 1e-9 * so[0]; resp = lambda X: ww[:, None] * (X / ww[:, None] - o @ (o.T @ (X / ww[:, None]))); Lq = unit(ww[:, None] * o); ops["Q" + mark] = Lq @ Lq.T
        P = np.outer(cg, cg) * (ng_[:, None] != ng_[None]); ops["P" + mark] = pairs(resp(Bg), ng_, P / P.sum()); P = np.outer(e, e) * (own[:, None] != own[None]); ops["R" + mark] = pairs(resp(np.hstack([Bg, Bd])), own, P / P.sum())
        if run is None:
            W_ = w * np.r_[np.ones(2 * N + L), cap]; Z = np.abs(Zw * W_[:, None] / W_[J]); un = J < 2 * N; basic = np.setdiff1d(np.arange(2 * N + L + U), J)
            kinds = dict(nonbasic=[(J < N).sum(), ((J >= N) & (J < 2 * N)).sum(), ((J >= 2 * N) & (J < 2 * N + L)).sum(), (J >= 2 * N + L).sum()], units=(Z[:2 * N][:, un] > .01).sum(0), units_line=(Z[:2 * N][:, (J >= 2 * N) & (J < 2 * N + L)] > .01).sum(0), lines=(Z[2 * N:2 * N + L][:, un] > .01).sum(0), ell=(Zw**2).sum(0).max(), oos=out_of_space)
    a = np.zeros(2 * N + L + U); a[N:2 * N] = w[N:2 * N]; a = u.T @ a; res = []; k = np.arange(1, 101)
    for arm in ARMS:
        M = sum(count(x) * ops[x.rstrip("0123456789") if x[0] in "PQR" else x if x[0] in "JX" else x[0]] for x in arm.split("+")); lam, E = np.linalg.eigh(M); q = (E.T @ a)**2; lam = np.maximum(lam, 0)
        if arm in (ARMS[0], ARMS[1]):                               # what the slow part of the dump (slower than 200 sweeps) consists of, in this step
            m = lam < 1 / 200; X = (u @ E[:, m])**2 @ (q[m] / max(q[m].sum(), 1e-300)); r500 = q @ np.exp(-500 * lam) / q.sum()
            kinds.setdefault("slow", []).append((r500, q @ np.exp(-500 * lam), [X[s_].sum() for s_ in (slice(0, N), slice(N, 2 * N), slice(2 * N, 2 * N + L), slice(2 * N + L, None))], X[2 * N + L:] * q[m].sum()))
        res.append(np.r_[1 / max(lam[0], 1e-12), q @ np.exp(-np.outer(lam, k)).sum(1), q @ np.exp(-np.outer(lam, LAGS))])
    return np.array(res), a @ a, kinds


def chunk(js): return [study(j) for j in js]
if __name__ == "__main__":
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 15; np_ = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jobs = [(c, t) for c in range(4) for t in np.unique(np.linspace(0, T - 1, ns).astype(int))]
    with ProcessPoolExecutor(np_) as ex: r = sum(ex.map(chunk, [jobs[i::4 * np_] for i in range(4 * np_)]), [])
    X = np.array([x[0] for x in r]); v = np.array([x[1] for x in r]); K = [x[2] for x in r]; q = lambda x: "/".join(f"{z:.0f}" for z in np.quantile(x, [.1, .5, .9]))
    print(f"{sys.argv[1]}: {len(r)} steps; directions outside the space (relative) {max(x['oos'] for x in K):.1e}")
    print(f"arm                    | slowest mode, sweeps: median   90 %     max | total dump: tau_100, autocorrelation at {', '.join(map(str, LAGS))} sweeps")
    for i, a in enumerate(ARMS): print(f"{a:22s} | {np.median(X[:, i, 0]):28.1f} {np.quantile(X[:, i, 0], .9):6.0f} {X[:, i, 0].max():7.0f} | {1 + 2 * X[:, i, 1].sum() / v.sum():18.1f}   " + " ".join(f"{z:.3f}" for z in X[:, i, 2:].sum(0) / v.sum()))
    print(f"basis: tight coordinates gas / dump / lines / links {np.mean([x['nonbasic'] for x in K], 0).round(1)}; a unit's joint exchange shifts {q(np.concatenate([x['units'] for x in K]))} units (10/50/90 %) and {q(np.concatenate([x['lines'] for x in K]))} of {L} lines; releasing a line {q(np.concatenate([x['units_line'] for x in K]))} units; largest energy {q([x['ell'] for x in K])}")
    if os.environ.get("STEPS"):
        order = sum([jobs[i::4 * np_] for i in range(4 * np_)], []); lines = ["chain,step,sd_dump_MW,left_after_500_FG,left_after_500_FG_and_loops"]
        lines += [f"{c + 1},{t + 1},{v[i]**.5:.0f},{K[i]['slow'][0][0]:.4f},{K[i]['slow'][1][0]:.4f}" for i, (c, t) in sorted(enumerate(order), key=lambda x: x[1])]; open(os.environ["STEPS"], "w").write("\n".join(lines) + "\n")
    for j, a in enumerate(ARMS[:2]):
        r5, abs5, W, Lk = (np.array([x["slow"][j][i] for x in K]) for i in range(4)); o = np.argsort(-abs5); cum = np.cumsum(abs5[o]) / abs5.sum(); sh = abs5 / abs5.sum(); tl = Lk.sum(0) / Lk.sum()
        print(f"{a}: share of a step's dump variance left after 500 sweeps {'/'.join(f'{z:.3f}' for z in np.quantile(r5, [.1, .5, .9]))} (10/50/90 %); steps with more than 5 %: {(r5 > .05).mean():.0%}; half of the slow variance sits in {np.searchsorted(cum, .5) + 1} of {len(r5)} steps; "
              f"weight of the slow part on gas / dump / lines / links {' / '.join(f'{z:.2f}' for z in (sh[:, None] * W).sum(0))}; links " + ", ".join(f"{e + 1} ({cap[e] / 1000:.0f} GW) {tl[e]:.2f}" for e in np.argsort(-tl)[:6]))
