"""27 par. 27.16, X58: what a prediction of the rounds' part delta misses, seen as a matrix over all capacities and not one by one. Its largest eigenvalue decides how much rounds in a share of the steps heat (kinds of units miss with one sign).
  check_centre_sums.py A1,A2 B1,B2      dumps of check_centre_force_dump.jl, as for check_centre_force.py; fitted on one run, tried on the other
Printed: mean over the capacities, the four largest eigenvalues of the mean of res res' (noise of three rounds in it), the part along the sum of each kind."""
import sys, numpy as np
src = open(__file__.replace('check_centre_sums', 'check_centre_force')).read(); exec(src.split('def report')[0]); kinds = np.unique(car); k = len(w)
def show(name, R):
    R = np.concatenate(R); G = np.linalg.eigvalsh(R@R.T/len(R))[::-1]; print(f"  {name:44s} mean {(R**2).mean():.4f}; largest {G[:4].round(3)};", {str(c): round(float((R[:,car == c].sum(1)**2).mean()/(car == c).sum()), 2) for c in kinds})
def cross(f): return [f(*P[a][:2], P[b][0])-P[b][1] for a, b in ((0, 1), (1, 0))]
def const(z, d, zt): return np.tile(d.mean(0), (len(zt), 1))
def slope(z, d, zt, lam=0.): zm = z.mean(0); y = z-zm; return d.mean(0)+(y*(d-d.mean(0))).sum(0)/((y*y).sum(0)+lam*len(z))*(zt-zm)
def ridge(z, d, zt, lam, first=slope, part=None):      # linear in all coordinates together, on what `first` leaves
    zm, res = z.mean(0), d-first(z, d, z); y, yt = z-zm, zt-zm; K = y@y.T; e = np.trace(K)/len(K); return first(z, d, zt)+yt@y.T@np.linalg.solve(K+lam*e*np.eye(len(K)), res)
show('nothing', [-P[1][1], -P[0][1]]); show('constant', cross(const)); show('constant, slope', cross(slope))
for l in (.03, .1, .3): show(f'constant, slope held back by {l}', cross(lambda *a: slope(*a, lam=l)))
for l in (.3, 1, 3): show(f'constant + all coordinates, ridge {l}', cross(lambda *a: ridge(*a, l, const))); show(f'constant, slope + all coordinates, ridge {l}', cross(lambda *a: ridge(*a, l)))
for n in (5, 10, 20, 30, 60):
    for name, f in (('constant', const), ('constant, slope', slope), ('constant, slope held back by 0.1', lambda *a: slope(*a, lam=.1))): show(f'{n} states: {name}', [f(P[a][0][i::len(P[a][0])//n][:n], P[a][1][i::len(P[a][0])//n][:n], P[b][0])-P[b][1] for a, b in ((0, 1), (1, 0)) for i in (0, 1)])
