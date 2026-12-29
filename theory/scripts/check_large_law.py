"""27 par. 27.14 (X53): widths, stiff directions, their number m and the step length for the full grid, from the curvature at a centre alone (8 688 capacities: too many for check_few_solves.py, the same recipe).
  check_large_law.py CENTRE.bin.inverse NET.f64 OUT.f64 [r=3.11e-4] [beta=5.08e-3] [wide=25] [m=1,3,6,12] [eps=.1,.15] [keep=24] [chains=48] [names: CENTRE.bin.inverse.txt]
NET: check_centre_prices.jl of the same centre. OUT: for make_direction.jl. 1. eigenvalues with diagonal 1. 2. The model law is learned: shared part P (off the diagonal as it is, the largest correlation left on the diagonal), the rest local as 1/kappa^2.
3. The step of 27 par. 27.9, 27.10 with m directions and length eps in that law, 120 units of time: squared velocity and times. 256 nodes: a minute; full grid: 32 cores, 15 minutes."""
import sys, time
import numpy as np
from scipy.linalg import eigh
opt = dict(a.split('=') for a in sys.argv if '=' in a); cen, netf, out = [a for a in sys.argv[1:] if '=' not in a]; g = lambda n, d: float(opt.get(n, d)); r, beta, wide, keep, nc = g('r', 3.11e-4), g('beta', 5.08e-3), g('wide', 25), int(g('keep', 24)), int(g('chains', 48)); t0 = time.time(); say = lambda *a: print(*a, f"[{time.time()-t0:.0f} s]", flush=True)
f = open(cen, 'rb'); k, most = np.fromfile(f, np.int64, 2); assert k == most; N = np.fromfile(f, float, k*k).reshape(k, k); own, c0, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; car = np.array([l.split()[0] for l in open(cen+'.txt')])
H = np.linalg.inv((N+N.T)/2); del N; H = (H+H.T)/2; H[np.diag_indices(k)] -= own; dH = np.diag(H).copy(); say(f"{k} capacities; smallest diagonal without the own bounds {dH.min():.2e}, as a share of the whole {np.min(dH/(dH+own)):.1e}, below a half {int((dH < own).sum())}, not positive {int((dH <= 0).sum())}")
dH = np.maximum(dH, 1e-6*own); w = 1/(r*beta*cost); net = np.fromfile(netf); assert abs(net[k:]/c0-1).max() < 1e-6, 'net at other capacities'; net = net[:k]
q = 1/np.sqrt(dH); R = H*q[:,None]*q[None]; R[np.diag_indices(k)] = 1; e = np.linalg.eigvalsh(R)[::-1]; say('eigenvalues, diagonal 1: number 1, 2, 3, 5, 10, 20, 50, 100, 200:', e[[0, 1, 2, 4, 9, 19, 49, 99, 199]].round(1), 'smallest', e[-1].round(4), '; above 2, 4, 10:', [int((e > x).sum()) for x in (2, 4, 10)])
R[np.diag_indices(k)] = 0; p = np.clip(R.max(1), 0, 1)*dH; del R; P = H; P[np.diag_indices(k)] = p; nu = (dH-p)*c0**2; P = P.astype(np.float32)
kap = lambda z: w*np.logaddexp(0, z/w); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))); zhi = inv(np.minimum(hi, 1e9)); lcar = np.unique(car); rng = np.random.default_rng(1)
def force(z): c = np.maximum(kap(z), 1e-12); g_ = -np.expm1(-c/w); return g_*(-r*(((c-c0).astype(np.float32)@P).astype(float)-nu*(1/c-1/c0))-r*net)+(1-g_)/w
def step(z, v, f_, D, Q, rho, eps, o):
    low = lambda u: u-((u@Q)*(1-rho))@Q.T; v = v+eps/2*low(D*f_); z = z+eps/2*D*low(v); v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps/2*D*low(v); hit = z > zhi; z = np.where(hit, 2*zhi-z, z); v = np.where(hit, -v, v); f_ = force(z); return z, v+eps/2*low(D*f_), f_
D = np.minimum(np.minimum(1/np.sqrt(r*dH+(c0+w)**-2.)/(-np.expm1(-c0/w)), 3*w+c0), wide*w); z = np.tile(inv(np.maximum(c0, 1e-2*w)), (nc, 1)); Q, rho, gam = np.zeros((k, 1)), np.ones(1), .5
for turn in range(7):
    v = rng.standard_normal(z.shape); f_ = force(z); Z, G = [], []; eps = .06
    for i in range(400):
        z, v, f_ = step(z, v, f_, D, Q, rho, eps, np.exp(-gam*eps))
        if i > 133 and i % 5 == 0: Z.append(z.astype(np.float32)); G.append(f_.astype(np.float32))
    Z, G = np.concatenate(Z).astype(float), np.concatenate(G).astype(float); D = np.minimum(Z.std(0), wide*w); X = (G-G.mean(0))*D; g2, U = eigh(X@X.T/len(X), subset_by_index=[len(X)-keep, len(X)-1]); g2, U = g2[::-1], U[:,::-1]; Q = X.T@U; Q /= np.sqrt((Q*Q).sum(0)); fr = np.sqrt(g2); rho = np.minimum(1, np.sqrt((Z/D@Q).std(0)/fr)); say(f"turn {turn+1}: squared velocity {np.mean(v**2):.3f}, largest over capacities {(v**2).mean(0).max():.1f}; frequencies", fr[[0, 1, 2, 5, 11, keep-1]].round(1))
open(out, 'wb').write(np.array([k, keep], np.int64).tobytes()+D.tobytes()+w.tobytes()+rho.tobytes()+Q.T.tobytes()); say(f"{int((D >= wide*w*.999).sum())} widths at the bound of {wide} w; medians in w:", {str(a): round(float(np.median((D/w)[car == a])), 2) for a in lcar})
for a in range(min(4, keep)): b = Q[:,a]**2; j = np.argsort(-b)[:4]; print(f"  direction {a+1}: rho {rho[a]:.3f}; share by kind", {str(c): round(float(b[car == c].sum()), 2) for c in lcar}, f"; takes {1/np.sum(b*b):.0f} capacities; same sign {100*max((Q[:,a]>0)@b, (Q[:,a]<0)@b):.0f} %")
def tau(X):
    n = len(X); y = X-X.mean((0, 1)); F_ = np.fft.rfft(y, 2*n, axis=0); a = np.fft.irfft(np.abs(F_)**2, axis=0)[:n].mean(1)/np.arange(n, 0, -1)[:,None]; a /= a[0]; t = 2*np.cumsum(a, 0)-1; m = np.argmax(np.arange(n)[:,None] >= 5*t, 0); m[m == 0] = n-1; return t[m, range(X.shape[2])]
z0 = z
for m in [int(x) for x in opt.get('m', '1,3,6,12').split(',')]:
    for eps in [float(x) for x in opt.get('eps', '.1,.15').split(',')]:
        z, v, f_ = z0, rng.standard_normal(z0.shape), force(z0); o, n = np.exp(-gam*eps), int(120/eps); L, V2, S, ok = [], np.zeros(k), [], True
        for i in range(n):
            z, v, f_ = step(z, v, f_, D, Q[:,:m], rho[:m], eps, o)
            if i > n//6: V2 += (v**2).mean(0); c = kap(z); L.append(np.log(np.maximum(c, 1e-9)).astype(np.float32)); S.append(np.stack([c[:,car == a].sum(1) for a in lcar], 1))
            if i % 50 == 0 and not np.mean(v**2) < 20: ok = False; break
        if not ok: say(f"m {m}, eps {eps}: runs away"); continue
        L, a = np.array(L), V2/len(L); T = np.concatenate([tau(L[:,:,j:j+200].astype(float)) for j in range(0, k, 200)]); hot = np.argsort(-a)[:3]
        say(f"m {m}, eps {eps}: squared velocity mean {a.mean():.3f}, 99 % {np.quantile(a, .99):.2f}, largest {a.max():.2f} ({', '.join(f'{car[j]} {j}' for j in hot)}); times in steps: median {np.median(T):.0f}, 90 % {np.quantile(T, .9):.0f}; sums", dict(zip(lcar.tolist(), tau(np.array(S)).round(0).astype(int).tolist())))
