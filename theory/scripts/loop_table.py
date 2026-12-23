"""tau_100 of the runs of loop_check.jl (estimator of gcomb_check.jl `lags`: the variance of every chain pooled over the runs given, lag differences),
with the older exchange runs of move_ladder.md §13 as further baselines for the columns they have.
   env/venv/bin/python theory/scripts/loop_table.py SKIP DIR... [-- OLD_DIR...]"""
import sys, os, numpy as np
skip = int(sys.argv[1]); a = sys.argv[2:]; i = a.index("--") if "--" in a else len(a); K = 100
def read(d):
    h = open(d + "/history.csv").readline().strip().split(","); X = np.genfromtxt(d + "/history.csv", delimiter=",", skip_header=1); C = int(X[:, 1].max())
    return {k: X[:, j].reshape(-1, C)[skip:] for j, k in enumerate(h)}
runs = {os.path.basename(d.rstrip("/")) + ("" if d in a[:i] else " (§13)"): read(d) for d in a[:i] + a[i + 1:]}
for o in ("exph", "expnet", "gashx", "Khyd", "op"):
    r = {k: X[o] for k, X in runs.items() if o in X and len(X[o]) > K + 20}
    if not r: continue
    Y = np.concatenate(list(r.values())); v = Y.var(0, ddof=1); print(f"{o}: pooled sd per chain {np.array2string(np.sqrt(v), precision=3)}")
    for k, x in r.items():
        rho = np.array([1 - ((x[l:] - x[:-l])**2).mean(0) / (2 * v) for l in range(1, K + 1)]); t = 1 + 2 * rho.sum(0); m = rho.mean(1)
        w = x.var(0, ddof=1); q = [1 - ((x[l:] - x[:-l])**2).mean(0) / (2 * w) for l in range(1, 21)]           # short window, variance of the run itself: for fast arms
        print(f"   {k:28s} {len(x) + skip - 1:5d} sweeps  rho(1) {m[0]:5.2f} rho(10) {m[9]:5.2f} rho(30) {m[29]:5.2f} rho(100) {m[99]:5.2f}  tau_100 {t.mean():6.1f} +- {t.std(ddof=1) / 2:.1f} | tau_20 {(1 + 2 * sum(q)).mean():5.1f} mean {x.mean():.5g} sd {np.sqrt(w.mean()):.3g}")
