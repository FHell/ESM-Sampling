# 34 §34.5. check_known_means_sums.py DIR     DIR/rec: the folder of extract_steps.jl, DIR/b4.py: check_known_means.py; 15 s
"totals: few controls per kind (sums of h and of the second-order one with weights), multiples from the other seed only, learned on short batches"
import sys, numpy as np
S = sys.argv[1]; src = open(S+'/b4.py').read(); i = src.index("CO = {x"); sys.argv = ['', S+'/rec']; exec(compile(src[:i], 'h', 'exec'))
def ridge(A, y, lam): s = A.std(0)+1e-12; A = A/s; return (np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]), A.T@y).T/s).T
ctl = {}
for x, r in R.items(): h, h2 = r[2], second(r); ctl[x] = np.stack([h[:,car == c]@wt[car == c] for c in kinds for wt in (D, D**2, np.ones(n))]+[h2[:,car == c]@wt[car == c] for c in kinds for wt in (D, D**2)]+[h@q], 1)
obs = {x: np.stack([(r[0]*D)[:,car == c].sum(1) for c in kinds]+[(r[0]*D)@cost], 1) for x, r in R.items()}; B = lambda x, b: x.reshape(1260//b, b, -1).mean(1)
print('order: H2 battery gas offwind onwind solar capital')
for a, b in (('s505', 's606'), ('t505', 't606')):
    ss = (obs[a].std(0)+obs[b].std(0))/2; print(a, b, 'difference of the seeds in spreads: raw', ((obs[a].mean(0)-obs[b].mean(0))/ss).round(3).tolist())
    for bl in (10, 30):
        for lam in (.03, .3):
            y = []
            for te, tr in ((a, b), (b, a)): y.append(obs[te]-ctl[te]@ridge(cen(B(ctl[tr], bl)), cen(B(obs[tr], bl)), lam))
            print(f"   learned on {bl:2d} steps, ridge {lam:4}: now {((y[0].mean(0)-y[1].mean(0))/ss).round(3).tolist()}; variance of 60-step batches falls by {((B(obs[a], 60).var(0)+B(obs[b], 60).var(0))/(B(y[0], 60).var(0)+B(y[1], 60).var(0))).round(1).tolist()}")
