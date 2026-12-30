# 34 §34.5. check_known_means.py RECORDS      RECORDS: folder of extract_steps.jl with s505 s606 (H104, share) and t505 t606 (H106); 30 s
"few multiples per capacity, learned from the other seed only; judged by the difference of independent seeds"
import sys, numpy as np
root = sys.argv[1]
def load(name):
    d = f"{root}/{name}/"; g_ = lambda n: np.fromfile(d+n); D, W, hi, cost, q = g_('D'), g_('wall'), g_('hi'), g_('cost'), g_('q'); n = len(D); kap, F = [g_(x).reshape(-1, n)[200:1460] for x in ('kap', 'force')]; car = np.array(open(d+'car').read().split('\n')); pl = lambda k: (k+W*np.log(-np.expm1(-k/W)))/D; z, zh = pl(kap), pl(np.minimum(hi, 1e9)); a = np.exp(-np.maximum(zh-z, 0)); return kap/D, z, (1-a)*F*D-a, D, car, cost, q/np.linalg.norm(q), (1-a)*F*D, a
R = {x: load(x) for x in ('s505', 's606', 't505', 't606')}; D, car, cost, q = R['s505'][3:7]; kinds = np.unique(car); n = len(D); bat = lambda x: x.reshape(21, 60, -1).mean(1); cen = lambda x: x-x.mean(0)
def common(r):          # per kind: sum of h with weights D, D^2, 1; the stiff direction
    h = r[2]; return np.stack([h[:,car == c]@wt[car == c] for c in kinds for wt in (D, D**2, np.ones(n))]+[h@q], 1)
def second(r): z, f, a = r[1], r[7], r[8]; zc = z-np.median(z, 0); return zc*(f-a)+(1-a)          # chi zc F + (chi zc)'
CO = {x: bat(common(r)) for x, r in R.items()}; H = {x: bat(r[2]) for x, r in R.items()}; H2 = {x: bat(second(r)) for x, r in R.items()}; X = {x: bat(r[0]) for x, r in R.items()}
def ridge(A, y, lam): s = A.std(0)+1e-12; A = A/s; return (np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]), A.T@y).T/s).T
for a, b in (('s505', 's606'), ('t505', 't606')):
    sd = (R[a][0].std(0)+R[b][0].std(0))/2; out = {}
    for lab, use in (('own force', 1), ('own force, second order', 2), ('own and common forces', 3)):
        M = np.zeros((2, n)); bv = np.zeros((2, n))
        for i in range(n):
            f = lambda x: np.concatenate([H[x][:,[i]]]+([H2[x][:,[i]]] if use > 1 else [])+([CO[x]] if use > 2 else []), 1)
            for k, (te, tr) in enumerate(((a, b), (b, a))): th = ridge(cen(f(tr)), cen(X[tr][:,i]), .05 if use > 2 else .003); y = X[te][:,i]-f(te)@th; M[k, i] = y.mean(); bv[k, i] = y.var(ddof=1)
        out[lab] = (M, bv)
    raw = np.array([X[a].mean(0), X[b].mean(0)]); rv = (X[a].var(0, ddof=1)+X[b].var(0, ddof=1))/2; d0 = (raw[0]-raw[1])/sd; print(f"{a} against {b}: difference of the means in spreads, mean square: raw {np.mean(d0**2):.5f} (from the batches {np.mean(2*rv/21/sd**2):.5f})")
    for lab, (M, bv) in out.items(): d1 = (M[0]-M[1])/sd; print(f"   {lab:25s} {np.mean(d1**2):.5f} (batches {np.mean(2*bv.mean(0)/21/sd**2):.5f}): fewer steps for the same error, by seeds {np.mean(d0**2)/np.mean(d1**2):.1f}, median capacity {np.median(d0**2)/np.median(d1**2):.1f};", ' '.join(f"{c} {np.mean(d0[car == c]**2)/np.mean(d1[car == c]**2):.1f}" for c in kinds))
    S = {x: np.stack([(R[x][0]*D)[:,car == c].sum(1) for c in kinds]+[(R[x][0]*D)@cost], 1) for x in (a, b)}; ss = (S[a].std(0)+S[b].std(0))/2; raw = (S[a].mean(0)-S[b].mean(0))/ss; W = np.stack([(car == c)*D for c in kinds]+[D*cost], 1)
    print('   sums: H2 battery gas offwind onwind solar capital; difference of the seeds in spreads: raw', raw.round(3).tolist())
    for lab, add in (('each capacity corrected, then summed', 0), ('and common forces on the rest', 1)):
        y = []
        for te, tr in ((a, b), (b, a)):
            T2 = {}
            for x in (te, tr):
                Z = np.zeros((21, n))
                for i in range(n): f = lambda u: np.stack([H[u][:,i], H2[u][:,i]], 1); th = ridge(cen(f(tr)), cen(X[tr][:,[i]]), .003); Z[:,i] = X[x][:,i]-(f(x)@th)[:,0]
                T2[x] = Z@W
            v = T2[te]
            if add: v = v-CO[te]@ridge(cen(CO[tr]), cen(T2[tr]), .1)
            y.append(v)
        print(f"      {lab}: {((y[0].mean(0)-y[1].mean(0))/ss).round(3).tolist()}; batches: variance falls by {((bat(S[a]).var(0)+bat(S[b]).var(0))/(y[0].var(0)+y[1].var(0))).round(1).tolist()}")
