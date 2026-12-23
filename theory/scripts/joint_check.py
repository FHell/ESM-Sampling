"""Joint exchanges (theory/05) against pairs in the quadratic proxy of certificate.py, on the extracted grids.
Basis: coordinates (gas units, lines, links), each measured in its own width, of locally largest volume on the space of balanced changes (theory/05 §5.5);
J moves one of them at a time, all other basis coordinates fixed. The widths for this choice: J the mean state (as the proxy itself),
J1, J2 one final state of the same chain (two different runs), J? one final state of another chain (same weather and capacities, other start). O (loops) is not counted in the draws.
   env/venv/bin/python theory/scripts/joint_check.py results/theory/grid76.h5 [steps] [procs]     (about 1 min)
Printed: sweeps of the slowest mode (quantiles over the steps), tau_100 of the export over the lines / net of links, and the size of the moves."""
import sys, os
sys.argv = [sys.argv[0], sys.argv[1], "-"] + sys.argv[2:]
from certificate import *
import certificate as ce
from scipy.linalg import qr, svd
ARMS = [f"G{N}", f"G{N}+O", f"N{N}+G4+O", f"G{4*N}+O", "J", "J1", "J2", "J1+J2", "J?", f"J1+G{N}+O", f"J1+N{N}+G4+O"]

LOOPS, NLOOP, Df = all_loops(); ce.Df = Df


def space(c, t):                                              # features of all balanced changes (gas + loops), orthonormal
    wy, wf, wu = widths(c, t); w = np.r_[wy, wf, wu]; Q = np.zeros((N + L + U, Kc)); Q[node_of, np.arange(Kc)] = 1
    Q[N:N + L] = Df; Q[N + L:] = Du; B = Q[:, isgas[node_of]]; B = np.hstack([B - B.mean(1, keepdims=True), np.vstack([np.zeros((N, LOOPS.shape[1])), LOOPS])]); B = B / w[:, None]
    u, s, _ = svd(B, full_matrices=False, lapack_driver="gesvd"); return u[:, s > 1e-9 * s[0]], w


def volume_basis(u):                                          # rows of locally largest volume: pivoted QR, then swaps until every entry of u inv(u[J]) is <= 1.01
    J = qr(u.T, mode="r", pivoting=True)[1][:u.shape[1]].copy()
    for _ in range(500):
        Z = np.linalg.solve(u[J].T, u.T).T; b, k = np.unravel_index(np.argmax(np.abs(Z)), Z.shape)
        if abs(Z[b, k]) <= 1.01: return J
        J[k] = b
    raise RuntimeError("no convergence")


def study(ct):
    c, t = ct; u, w = space(c, t); ops, a1 = operators(c, t); d = u.shape[1]; assert d == ng - 1 + NLOOP, (d, ng, NLOOP)
    aobs = np.zeros(N + L + U); aobs[N:N + L] = across * w[N:N + L]; a1 = u.T @ aobs; aobs[N + L:] = acrossU * cap * w[N + L:]; a2 = u.T @ aobs
    # operators() works in its own orthonormal basis of the same space: rotate into u
    wy, wf, wu = widths(c, t); Q = np.zeros((N + L + U, Kc)); Q[node_of, np.arange(Kc)] = 1 / wy[node_of]; Q[N:N + L] = Df / wf[:, None]; Q[N + L:] = Du / wu[:, None]
    B = Q[:, isgas[node_of]]; B = B - B.mean(1, keepdims=True); v, s, _ = svd(B, full_matrices=False, lapack_driver="gesvd"); v = v[:, s > 1e-9 * s[0]]; Rm = u.T @ v
    assert np.allclose(Rm.T @ Rm, np.eye(Rm.shape[1]), atol=1e-6); ops = {k: Rm @ M @ Rm.T for k, M in ops.items()}
    def predicted(cc, run):                                      # widths at one final state (chain cc, exchange arm number run) instead of the mean state
        keep = ce.ybar[cc, t].copy(), ce.fbar[cc, t].copy(), ce.ubar[cc, t].copy(); ce.ybar[cc, t], ce.fbar[cc, t], ce.ubar[cc, t] = Y[run, cc, t], F[run, cc, t], V[run, cc, t]
        out = np.concatenate(widths(cc, t)); ce.ybar[cc, t], ce.fbar[cc, t], ce.ubar[cc, t] = keep; return out
    Lm = u.T @ (np.vstack([np.zeros((N, LOOPS.shape[1])), LOOPS]) / w[:, None]); Lm = Lm / np.linalg.norm(Lm, axis=0); ops["O"] = Lm @ Lm.T; info = {}
    for nm, ww in (("J", w), ("J1", predicted(c, -1)), ("J2", predicted(c, 0)), ("J?", predicted((c + 1) % 4, -1))):
        up = np.linalg.qr(u * (w / ww)[:, None])[0]; J = volume_basis(up); D = np.linalg.solve(u[J], np.eye(d)); D = D / np.linalg.norm(D, axis=0); ops[nm] = D @ D.T
        if nm == "J":
            W_ = w * np.r_[np.ones(N + L), cap]; Zw = u @ np.linalg.solve(u[J], np.eye(d)); Z = Zw * W_[:, None] / W_[J]; g = J < N; mw = np.abs(Z)                       # MW per MW of the leading coordinate
            basic = np.setdiff1d(np.arange(N + L + U), J); basic = basic[np.linalg.norm(u[basic], axis=1) > 1e-9]
            spread = np.sqrt((Zw[basic]**2).sum(1)); info = dict(units=(mw[:N][:, g] > .01).sum(0), lines=(mw[N:N + L][:, g] > .01).sum(0), amax=np.abs(Z[basic]).max(),
                k=np.array([g.sum(), ((J >= N) & (J < N + L)).sum(), (J >= N + L).sum()]), bad=int((spread > .5).sum()), nb=len(basic), badu=int((spread > .5)[basic < N].sum()), ell=(Zw**2).sum(0).max())
    out = []; k = np.arange(1, 101)
    for arm in ARMS:
        M = sum((1 if x[0] in "JO" else int(x[1:])) * ops[x if x[0] in "JO" else x[0]] for x in arm.split("+"))
        lam, E = np.linalg.eigh(M); q1, q2 = (E.T @ a1)**2, (E.T @ a2)**2; X = np.exp(-np.outer(np.maximum(lam, 0), k)).sum(1); out.append([1 / max(lam[0], 1e-12), q1 @ X, q2 @ X])
    return np.array(out), a1 @ a1, a2 @ a2, info


def chunk(js): return [study(j) for j in js]
if __name__ == "__main__":
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 23; np_ = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    jobs = [(c, t) for c in range(4) for t in np.unique(np.linspace(0, T - 1, ns).astype(int))]
    with ProcessPoolExecutor(np_) as ex: res = sum(ex.map(chunk, [jobs[i::4 * np_] for i in range(4 * np_)]), [])
    O = np.array([r[0] for r in res]); v1, v2 = (np.array([r[i] for r in res]) for i in (1, 2)); I = [r[3] for r in res]
    print(f"{sys.argv[1]}: {len(res)} steps, dimension {I[0]['k'].sum()}")
    print("arm              draws | slowest mode, sweeps: median   90 %    max | tau_100 export lines    net")
    for i, a in enumerate(ARMS):
        dim = I[0]["k"].sum(); nd = sum(dim if x[0] == "J" else 0 if x == "O" else int(x[1:]) for x in a.split("+"))
        print(f"{a:16s} {nd:5.0f} | {np.median(O[:, i, 0]):28.1f} {np.quantile(O[:, i, 0], .9):6.1f} {O[:, i, 0].max():6.0f} | {1 + 2 * O[:, i, 1].sum() / v1.sum():20.1f} {1 + 2 * O[:, i, 2].sum() / v2.sum():6.1f}")
    q = lambda x: "/".join(f"{z:.0f}" for z in np.quantile(x, [.1, .5, .9]))
    print(f"basis: gas units / lines / links {np.mean([x['k'] for x in I], 0).round(1)}; a gas move shifts {q(np.concatenate([x['units'] for x in I]))} units and {q(np.concatenate([x['lines'] for x in I]))} of {L} lines (10/50/90 %)")
    print(f"largest tableau entry in MW per MW {q([x['amax'] for x in I])}; largest energy of a joint exchange, in units of its leading coordinate {q([x['ell'] for x in I])}; basic coordinates that the others can carry to a limit (spread > width/2): {q([x['bad'] for x in I])} of {I[0]['nb']}, gas units among them {q([x['badu'] for x in I])}")
