"""H112, point (b) of the arrival (X65): the widths that the first 64 products alone suggest (first Nystroem step and start value of theory/scripts/check_large_law.py, same signs) at the centre of B against those at the centre of A; within 15 % for 95 % of the capacities.   near.py A B     (folders with head, head.txt, Y1.part1of1)"""
import sys, numpy as np
r, beta, m = 4.8763e-5, 0.03239384615384615, 64
def start(d):
    f = open(d+'/head', 'rb'); k = int(np.fromfile(f, np.int64, 2)[0]); own, c, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; car = np.array([l.split()[0] for l in open(d+'/head.txt')]); w = 1/(r*beta*cost); s = c+w
    f = open(d+'/Y1.part1of1', 'rb'); k1, l = np.fromfile(f, np.int64, 2); assert (k1, l) == (k, m); f.seek(8*5*k, 1); Y = np.fromfile(f, float, k*m).reshape(m, k).T
    Om = np.random.default_rng(1).choice([-1., 1.], (k, m)); Y = s[:, None]*(Y-own[:, None]*(s[:, None]*Om)); G = Om.T@Y; g = np.sqrt(np.abs(np.diag(G))); print(f"{d}: asymmetry {(np.abs(G-G.T)/g/g[:, None]).max():.1e}")
    e, V = np.linalg.eigh((G+G.T)/2); Gi = (V/np.maximum(e, 1e-10*e[-1]))@V.T; low = np.einsum('ij,ij->i', Y@Gi, Y); D = np.zeros(k)
    for j in range(m): b = Y@Gi[:, j]; D += low-b**2/Gi[j, j]+(Y[:, j]-(Y@(Gi@(Y.T@Om[:, j]))-b*(b@Om[:, j])/Gi[j, j]))*Om[:, j]
    d2 = np.maximum(D/m, 1e-2/r)/s**2; return car, c, w, np.minimum(np.minimum(1/np.sqrt(r*d2+s**-2.)/(-np.expm1(-c/w)), 3*w+c), 25*w)
(car, c0, w, a), (_, c1, _, b) = map(start, sys.argv[1:3]); x = np.log(b/a); n = np.abs(x) < np.log(1.15)
print(f"widths within 15 %: {100*n.mean():.1f} % of the capacities (95): {n.mean() >= .95}")
for k in np.unique(car): i = car == k; print(f"  {k}: within 15 % {100*n[i].mean():.0f} %, median ratio {np.exp(np.median(x[i])):.2f}, 5 % to 95 % {np.exp(np.quantile(x[i], .05)):.2f} to {np.exp(np.quantile(x[i], .95)):.2f}; capacity {c0[i].sum()/1e3:.1f} to {c1[i].sum()/1e3:.1f} GW")
