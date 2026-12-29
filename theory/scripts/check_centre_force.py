"""27 §27.12, X55: the price sums after the rounds minus those at the centre, delta, as a function of the capacities: how much of it a constant or a slope per capacity explains, fitted on one run, tried on the other.
  check_centre_force.py A1,A2 B1,B2 [Q.f64]      dumps of check_centre_force_dump.jl (without .f64), the parts of run A and of run B; Q: the stiff direction in units of the widths
In units of the widths: delta g D r, g = dkappa/dz. Noise of the mean of three rounds taken off by its recorded variance."""
import sys
import numpy as np
def read(names):
    out = []
    for n in names.split(','):
        f = open(n+'.f64', 'rb'); k, m = np.fromfile(f, np.int64, 2); r = np.fromfile(f, float, 1)[0]; kap, cen, rnd, noi = [np.fromfile(f, float, k*m).reshape(m, k) for _ in range(4)]; w, D = np.fromfile(f, float, k), np.fromfile(f, float, k); out.append((kap, cen, rnd, noi))
    car = np.array([l.strip() for l in open(names.split(',')[0]+'.txt')]); return [np.concatenate(z) for z in zip(*out)], w, D, r, car
A, w, D, r, car = read(sys.argv[1]); B, *_ = read(sys.argv[2]); q = np.fromfile(sys.argv[3]) if len(sys.argv) > 3 else None
def parts(X):
    kap, cen, rnd, noi = X; g = -np.expm1(-kap/w); u = r*g*D; z = (kap+w*np.log(np.maximum(g, 1e-300)))/D; return z, u*(rnd-cen), (u*noi)**2/3, u*rnd
P = [parts(X) for X in (A, B)]; print(f"states {[len(p[0]) for p in P]}, capacities {len(w)}; variance of the force itself (rounds), median {np.median([p[3].var(0) for p in P]):.2f}; of the noise of three rounds, mean {np.mean([p[2].mean() for p in P]):.4f}")
print(f"delta: constant part, root mean square over the capacities {np.sqrt(np.mean(np.concatenate([p[1] for p in P]).mean(0)**2)):.2f}")
def report(name, res, noise):
    v = (res**2).mean(0)-noise.mean(0); print(f"  {name:32s} residual variance: mean {v.mean():.3f}, median {np.median(v):.3f}, 99 % {np.quantile(v, .99):.2f}, largest {v.max():.2f}; by kind", {str(c): round(float(v[car == c].mean()), 3) for c in np.unique(car)}, '' if q is None else f"; along the stiff direction {((res@q)**2).mean():.3f}"); return v
for fit, test, name in ((0, 1, 'fitted on run 1, tried on run 2'), (1, 0, 'fitted on run 2, tried on run 1')):
    print(name); zf, df, nf, _ = P[fit]; zt, dt, nt, _ = P[test]; report('none', dt, nt); report('constant', dt-df.mean(0), nt); zm = zf.mean(0); b = ((zf-zm)*(df-df.mean(0))).sum(0)/np.maximum(((zf-zm)**2).sum(0), 1e-12); v = report('constant and slope', dt-df.mean(0)-b*(zt-zm), nt)
    x = np.concatenate([zf, zf], 0); print('     largest:', [(str(car[i]), int(i), round(float(v[i]), 2)) for i in np.argsort(-v)[:4]], 'share of the variance of delta the slope explains in the fit: %.2f' % (1-((df-df.mean(0)-b*(zf-zm))**2).sum()/((df-df.mean(0))**2).sum()))
