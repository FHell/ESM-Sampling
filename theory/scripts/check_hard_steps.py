"""A second part of the preconditioner for the few hard steps (theory/18 par. 18.6), on the level systems written by extract_levels.jl. Groups of stores by coupling over the year (check_regions.py), and in the steps where
the solver's soft directions sit one exact solve for the levels of ALL stores at that step, before and after the groups (symmetric, so conjugate gradients still apply). Iterations to a true error of 0.1 / by the prototype's rule.
  python -I theory/scripts/check_hard_steps.py DIR [CHOSEN_ON_DIR]      groups and hard steps chosen on the second system; 1 to 6 minutes
"""
import sys, os, time, importlib.util
import numpy as np
q = importlib.util.spec_from_file_location("cr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_regions.py")); cr = importlib.util.module_from_spec(q); q.loader.exec_module(cr)
class Hard:
    def __init__(s, S, C, H):
        s.S, s.C, s.H = S, C, np.array(sorted(H), dtype=int); e = np.arange(S.n); A = S.F[s.H] + S.F[s.H - 1]; A[:, e, e] += S.lam[s.H]; s.Li = np.linalg.inv(np.linalg.cholesky(A))      # levels of step t: energies of steps t and t - 1
    def B(s, r): z = np.zeros_like(r); y = np.matmul(s.Li, r[s.H][..., None]); z[s.H] = np.matmul(s.Li.transpose(0, 2, 1), y)[..., 0]; return z
    def __call__(s, r):
        if len(s.H) == 0: return s.C(r)
        a = s.B(r); b = a + s.C(r - cr.mul_fast(s.S, a)); return b + s.B(r - cr.mul_fast(s.S, b))
def hard(S, P, m):
    """levels (steps) with the most energy of the soft directions (Ritz values below 0.5, weight 1 / value) that P leaves"""
    _, _, _, (w, V), Z = cr.pcg(S, P, S.rhs, most=90, keep=True); Z = np.array(Z) * np.array([(-1)**i for i in range(len(Z))])[:, None]; e = np.zeros(S.T); dg = np.einsum('tii->ti', S.F); dg = dg + np.roll(dg, 1, 0) + S.lam
    for j in np.nonzero(w < .5)[0]: v = (V[:, j] @ Z).reshape(S.T, S.n).astype(float); b = (dg * v * v).sum(1); e += b / b.sum() / max(w[j], 1e-3)
    return np.argsort(-e)[:m]
if __name__ == "__main__":
    S = cr.Sys(sys.argv[1]); O = S if len(sys.argv) < 3 else cr.Sys(sys.argv[2]); A = cr.coupling(O); x = cr.pcg(S, cr.Chains(S, cr.group(A, 16)), S.rhs)[0]; print(f"{sys.argv[1].split('/')[-1]}: {S.n} stores, {S.T} steps, choices on {'the same state' if O is S else sys.argv[2].split('/')[-1]}")
    for cap in (8, 16, 32):
        p = cr.group(A, cap); C = cr.Chains(S, p); CO = C if O is S else cr.Chains(O, p); o = []
        for m in (0, 12, 24, 48, S.T):
            if m == S.T and S.n > 300: continue
            _, hit, stop, (w, _), _ = cr.pcg(S, Hard(S, C, [] if m == 0 else np.arange(S.T) if m == S.T else hard(O, CO, m)), S.rhs, ref=x); o.append(f"{m}: {hit} / {stop} ({w[0]:.2f} to {w[-1]:.1f})")
        print(f"  groups up to {cap:2d}; number of hard steps: true 0.1 / rule (Ritz values)   " + "   ".join(o), flush=True)
