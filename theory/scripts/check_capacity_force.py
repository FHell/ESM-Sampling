"""27 §27.11: do the price sums of a run with moving capacities follow the curvature P + diag(nu / c^2) taken from the solver's centre alone?
  check_capacity_force.py CENTRE.bin RECORDDIR START ...     RECORDDIR from extract_capacity_record.jl; START e.g. E68 big; r = 1e-3, beta = 4e-5
Predicted price sum: K - P (c - c0) + nu (1/c - 1/c0), K = beta x cost (at the centre a capacity pays its cost). Exact curvature P, no tree."""
import os, sys
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_capacity_groups.py')).read(); exec(src.split("if sys.argv[1] == 'two':")[0])
H, _, c0, car, unit, cost = load(sys.argv[1]); k = len(c0); K = 4e-5*cost; q = 1/np.sqrt(np.diag(H)); R = H*q[:,None]*q[None]; np.fill_diagonal(R, 0)
p = R.max(1)*np.diag(H); nu = (np.diag(H)-p)*c0**2; P = H-np.diag(np.diag(H))+np.diag(p); types = [str(x) for x in np.unique(car)]; g = car == 'gas'
for run in sys.argv[3:]:
    c = np.fromfile(f'{sys.argv[2]}/{run}_kap.f64').reshape(-1, k); s = np.fromfile(f'{sys.argv[2]}/{run}_s.f64').reshape(-1, k); pred = K-(c-c0)@P+nu*(1/c-1/c0)
    co = np.array([np.corrcoef(pred[:,i], s[:,i])[0,1] for i in range(k)]); sl = np.array([np.polyfit(pred[:,i], s[:,i], 1)[0] for i in range(k)])
    print(run, len(c), "steps; correlation and slope of measured on predicted, medians:", {x: (round(float(np.median(co[car == x])), 2), round(float(np.median(sl[car == x])), 2)) for x in types})
    y = (c-c.mean(0))@P; sl2 = -(y*(s-s.mean(0))).mean(0)/(y**2).mean(0); fe = np.diag(P)/(1e-3*(y**2).mean(0)); print("   on -P c alone, slope and what the spreads give, P_ii / (r Var (P c)_i):", {x: (round(float(np.median(sl2[car == x])), 2), round(float(np.median(fe[car == x])), 2)) for x in types})
    X = np.stack([-(c[:,car == x]-c0[car == x])@P[np.ix_(car == x, g)].mean(1) for x in types], 1); X1 = np.c_[X, np.ones(len(X))]; y = s[:,g].mean(1); f = np.linalg.lstsq(X1, y, rcond=None)[0]
    one = X.sum(1); a = np.polyfit(one, y, 1); print("   mean price sum of the gas units, a factor for the part of each kind:", dict(zip(types, f[:-1].round(2).tolist())), "R2 %.2f;" % (1-((y-X1@f)**2).mean()/y.var()), "one factor for all: %.2f, R2 %.2f" % (a[0], 1-((y-np.polyval(a, one))**2).mean()/y.var()))
