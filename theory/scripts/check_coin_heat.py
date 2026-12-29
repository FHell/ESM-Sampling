"""27 par. 27.16, X58: does the shared coin of the rounds heat the chain, or only the direction one picks afterwards? The capacities as independent oscillators with the spreads and the slopes of delta measured in X55 (256 nodes), delta a constant plus slope per capacity,
one coin for all; the correction is the running mean as in the pilot (30 steps always with rounds, the first 10 left out after 20 later ones).
  check_coin_heat.py A1,A2 B1,B2 [eps=0.15] [p=0.1]      dumps as for check_centre_force.py
Printed for p and for p = 1: squared velocity along the mean residual of each kind in the same window (steps 31 to 200, residual every 25 steps: the pilot's number), along the sum of each kind (a direction fixed beforehand), per capacity; then a run of 1 500 steps: variance of the kinds' sums of capacity over the right one."""
import sys, numpy as np
opt = dict(z.split('=') for z in sys.argv if '=' in z); sys.argv = [z for z in sys.argv if '=' not in z]; src = open(__file__.replace('check_coin_heat', 'check_centre_force')).read(); exec(src.split('def report')[0]); kinds = np.unique(car); k = len(w); eps, gam = float(opt.get('eps', .15)), .5; rng = np.random.default_rng(1)
z = np.concatenate([p[0] for p in P]); d = np.concatenate([p[1] for p in P]); V = z.var(0); y = z-z.mean(0); b = (y*(d-d.mean(0))).sum(0)/(y*y).sum(0); D_ = D; print(f"slope of delta over the whole curvature of a capacity: median {np.median(b*V):.3f}, 90 % {np.quantile(np.abs(b*V), .9):.3f}, largest {np.abs(b*V).max():.2f}; mean square of the slope's part {np.mean(b*b*V):.4f}, summed by kind", {str(c): round(float((b*b*V)[car == c].sum()), 2) for c in kinds})
noise = np.sqrt(np.concatenate([p[2] for p in P]).mean(0)*3/5); O = np.exp(-gam*eps)
def run(p, R, steps, always=30, own=True):      # R chains at once; units: widths; F = -z / V in the mean
    x = np.sqrt(V)*rng.standard_normal((R, k)); v = rng.standard_normal((R, k)); early, late, ne, nl = np.zeros((R, k)), np.zeros((R, k)), 0, np.zeros((R, 1)); f = None; out = []
    for i in range(1, steps+1):
        dl = b*x; on = (rng.random((R, 1)) < p) | (i <= always); got = dl+noise*rng.standard_normal((R, k)); use = nl >= 20; hat = np.where(use, late/np.maximum(nl, 1), (early+late)/np.maximum(ne+nl, 1)) if own else 0*dl
        fc = -x/V-dl; f = np.where(i <= always, fc+got, fc+hat+np.where(on, (got-hat)/p, 0)); vm = v+eps/2*f; out.append((vm.copy(), hat-dl, x.copy()) if steps <= 200 else (np.stack([(vm[:,car == c].sum(1))**2/(car == c).sum() for c in kinds], 1), np.stack([x[:,car == c]@D_[car == c] for c in kinds], 1)))
        if i <= 10: early += got; ne += 1
        else: late += np.where(on, got, 0); nl += on
        v = v+eps*f; x = x+eps/2*v; v = O*v+np.sqrt(1-O*O)*rng.standard_normal((R, k)); x = x+eps/2*v
    return out
for p in (float(opt.get('p', .1)), 1.):
    out = run(p, 60, 200); vs = np.array([o[0] for o in out[30:]]); es = np.array([o[1] for o in out[30::25]]) if p < 1 else np.array([-b*o[2] for o in out[30::25]]); print(f"p {p}: per capacity {np.mean(vs**2):.3f}")
    for c in kinds:
        m = car == c; e = es[:,:,m].mean(0); n = e/np.sqrt((e*e).sum(1, keepdims=True)); a = (np.einsum('trk,rk->tr', vs[:,:,m], n)**2).mean(0); u = (vs[:,:,m].sum(2)**2/m.sum()).mean(0); print(f"  {c:8s} |mean e|^2 {np.mean((e*e).sum(1)):.2f}; v^2 along it: mean {a.mean():.2f}, 10 to 90 % {np.quantile(a, .1):.1f} to {np.quantile(a, .9):.1f}; along the sum of the kind: mean {u.mean():.2f}, 10 to 90 % {np.quantile(u, .1):.1f} to {np.quantile(u, .9):.1f}")
for p in (float(opt.get('p', .1)), 1.):
    out = run(p, 40, 1500); s = np.array([o[1] for o in out[200:]]); u = np.array([o[0] for o in out[200:]]).mean((0, 1)); right = np.array([(D_[car == c]**2*V[car == c]).sum() for c in kinds]); print(f"p {p}, 1 500 steps: variance of the sums of capacity over the right one", dict(zip(kinds.tolist(), ((s**2).mean((0, 1))/right).round(2).tolist())), "; v^2 along the sums", dict(zip(kinds.tolist(), u.round(2).tolist())))

def learned(p, R, steps, hold, always=30):      # hold: None for a constant, else constant and slope, the slope held back by `hold` widths^2; the chain itself with rounds in every step, the correction only watched
    x = np.sqrt(V)*rng.standard_normal((R, k)); v = rng.standard_normal((R, k)); n = 0; A = [np.zeros((R, k)) for _ in range(4)]; N = np.zeros((R, 1)); out = []
    for i in range(1, steps+1):
        dl = b*x; on = (rng.random((R, 1)) < p) | (i <= always); got = dl+noise*rng.standard_normal((R, k))
        if i > always: zm, dm = A[0]/N, A[1]/N; hat = dm if hold is None else dm+(A[3]/N-zm*dm)/(A[2]/N-zm**2+hold)*(x-zm); e = hat-dl; out.append((np.mean(e*e), np.mean((e*e).sum(1)), np.array([np.mean(e[:,car == c].sum(1)**2)/(car == c).sum() for c in kinds])))
        for a, q in zip(A, (x, got, x*x, x*got)): a += np.where(on, q, 0)
        N += on; v = v-eps*x/V; x = x+eps/2*v; v = O*v+np.sqrt(1-O*O)*rng.standard_normal((R, k)); x = x+eps/2*v
    return out
print('what the learned correction misses (p 0.1, the first 30 steps always with rounds): mean square per capacity in steps 31-60, 61-200, 201-1000; along the kinds sums in the last')
for hold in (None, 0., .03, .1, .3, 1.): o = learned(.1, 12, 1000, hold); m = [np.mean([z[0] for z in o[a:c]]) for a, c in ((0, 30), (30, 170), (170, 970))]; print(f"  {'constant' if hold is None else f'constant, slope held back by {hold}':36s}", *(f'{z:.4f}' for z in m), dict(zip(kinds.tolist(), np.mean([z[2] for z in o[170:]], 0).round(3).tolist())))
