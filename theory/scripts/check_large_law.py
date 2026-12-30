"""27 par. 27.14 (X53): widths, stiff directions, their number m and the step length for the full grid, from the curvature at a centre alone (8 688 capacities: too many for check_few_solves.py, the same recipe).
  check_large_law.py CENTRE.bin.inverse NET.f64 OUT.f64 [r=3.11e-4] [beta=5.08e-3] [wide=25] [m=1,3,6,12] [eps=.1,.15] [few=64+160] [with=LAW.f64] [use=LAW.f64] [keep=24] [chains=48] [names: CENTRE.bin.inverse.txt]
NET: check_centre_prices.jl of the same centre, or `bounds`: from the own bounds, for a centre of the capacity solver (form with burning). OUT: for make_direction.jl. 1. eigenvalues with diagonal 1. 2. The model law is learned: shared part P (off the diagonal as it is, the largest correlation left on the diagonal), the rest local as 1/kappa^2.
save=FILE.npz: write the law for check_full_metric.py and stop. few: only so many columns are used, H times random signs, as in check_few_solves.py.
In stages, when only products H v can be had (barrier/gpu/scripts/curvature.jl rhs=; X62 b). CENTRE is then a HEAD, a part file with any number of columns, none is enough (Int64 k, Int64 m, own, c, lo, hi, cost; names in HEAD.txt); r, beta, few, seed the same in all three:
  check_large_law.py HEAD NET OUT few=64+160 ask=V1 …              writes the 64 vectors and stops        -> curvature.jl DATA Y1 part=i/q rhs=V1
  check_large_law.py HEAD NET OUT few=64+160 got=Y1 ask=V2 …       reads Y1.part*of*, writes the 160      -> curvature.jl DATA Y2 part=i/q rhs=V2
  check_large_law.py HEAD NET OUT few=64+160 got=Y1,Y2 …           learns the law and goes on as ever
  HEAD from prepare_curvature.jl's file: julia -e 'using Serialization; d = deserialize(ARGS[1]); open(io -> write(io, Int64(length(d.c)), Int64(0), d.own, d.c, d.lo, d.hi, d.cost), ARGS[2], "w"); open(io -> foreach(x -> println(io, x), d.names), ARGS[2] * ".txt", "w")' DATA.jls HEAD
Products of other vectors than those asked for are noticed: the signs times the products are then not symmetric (7 at 40 nodes hourly; errors of 1e-3 in the products give 4e-3 and change the law by 1 to 2 %). Checked there: from products the same law as from the matrix, 5e-10; the widths after the chains differ by 6 % at most, round-off grown in the chains, other signs by up to 1.9 times.
with: a law file to compare the widths with. use: after the learning, step 3 runs in this law with the widths and directions of that file (OUT keeps the learned ones).
3. The step of 27 par. 27.9, 27.10 with m directions and length eps in that law, 120 units of time: squared velocity and times. 256 nodes: a minute; full grid: 32 cores, 15 minutes."""
import sys, time, glob, re
import numpy as np
from scipy.linalg import eigh
opt = dict(a.split('=') for a in sys.argv if '=' in a); cen, netf, out = [a for a in sys.argv[1:] if '=' not in a]; g = lambda n, d: float(opt.get(n, d)); r, beta, wide, keep, nc = g('r', 3.11e-4), g('beta', 5.08e-3), g('wide', 25), int(g('keep', 24)), int(g('chains', 48)); t0 = time.time(); say = lambda *a: print(*a, f"[{time.time()-t0:.0f} s]", flush=True)
staged = 'ask' in opt or 'got' in opt; assert not staged or 'few' in opt, 'stages need few='; f = open(cen, 'rb'); k, most = np.fromfile(f, np.int64, 2); assert staged or k == most; N = None if staged else np.fromfile(f, float, k*k).reshape(k, k); own, c0, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; f.close(); car = np.array([l.split()[0] for l in open(cen+'.txt')])
if not staged: H = np.linalg.inv((N+N.T)/2); del N; H = (H+H.T)/2; H[np.diag_indices(k)] -= own; dH = np.diag(H).copy(); say(f"{k} capacities; smallest diagonal without the own bounds {dH.min():.2e}, as a share of the whole {np.min(dH/(dH+own)):.1e}, below a half {int((dH < own).sum())}, not positive {int((dH <= 0).sum())}")
w = 1/(r*beta*cost); net = np.concatenate([1/c0-1/(hi-c0), c0]) if netf == 'bounds' else np.fromfile(netf); assert abs(net[k:]/c0-1).max() < 1e-6, 'net at other capacities'; net = net[:k]
if not staged: dH = np.maximum(dH, 1e-6*own); q = 1/np.sqrt(dH); R = H*q[:,None]*q[None]; R[np.diag_indices(k)] = 1; e = np.linalg.eigvalsh(R)[::-1]; say('eigenvalues, diagonal 1: number 1, 2, 3, 5, 10, 20, 50, 100, 200:', e[[0, 1, 2, 4, 9, 19, 49, 99, 199]].round(1), 'smallest', e[-1].round(4), '; above 2, 4, 10:', [int((e > x).sum()) for x in (2, 4, 10)])
rng = np.random.default_rng(int(g('seed', 1)))
def times(V, turn):
    "H V without the own bounds: from the matrix, from the products of this turn, or asked for"
    if not staged: return H@V
    got = opt['got'].split(',') if 'got' in opt else []; m = V.shape[1]
    if turn >= len(got): open(opt['ask'], 'wb').write(np.array([k, m], np.int64).tobytes()+V.T.tobytes()); say(f"{opt['ask']}: {m} vectors, products wanted"); sys.exit(0)
    parts = [(int(a), int(b), x) for x in glob.glob(glob.escape(got[turn])+'.part*of*') for a, b in re.findall(r'\.part(\d+)of(\d+)$', x)]; q = {b for _, b, _ in parts}; assert len(q) == 1 and len(parts) == max(q), f'{got[turn]}: parts missing or of two divisions'; Y = np.full((k, m), np.nan)
    for a, b, x in parts:
        with open(x, 'rb') as f: k1, l = np.fromfile(f, np.int64, 2); assert k1 == k and l == len(range(a-1, m, b)), f'{x}: {l} columns of {k1}'; five = np.fromfile(f, float, 5*k).reshape(5, k); assert np.allclose(five[[0, 1, 4]], [own, c0, cost], rtol=1e-6), f'{x}: of another centre'; Y[:,a-1::b] = np.fromfile(f, float, k*l).reshape(l, k).T
    assert np.isfinite(Y).all(); return Y-own[:,None]*V
def nystroem(s, m, turn):
    Om = rng.choice([-1., 1.], (k, m)); Y = s[:,None]*times(s[:,None]*Om, turn); G = Om.T@Y
    if staged: g_ = np.sqrt(np.abs(np.diag(G))); a = (np.abs(G-G.T)/g_/g_[:,None]).max(); say(f"products {turn+1}: asymmetry of signs times products {a:.1e}"); assert a < .3, 'products of other vectors, or solved too loosely'
    e, V = np.linalg.eigh((G+G.T)/2); Gi = (V/np.maximum(e, 1e-10*e[-1]))@V.T; low = np.einsum('ij,ij->i', Y@Gi, Y); d = np.zeros(k)
    for j in range(m): b = Y@Gi[:,j]; d += low-b**2/Gi[j,j]+(Y[:,j]-(Y@(Gi@(Y.T@Om[:,j]))-b*(b@Om[:,j])/Gi[j,j]))*Om[:,j]
    return d/m, Y, Gi
if 'few' in opt:
    m1, m2 = map(int, opt['few'].split('+')); s = c0+w; s2 = s/np.sqrt(np.maximum(nystroem(s, m1, 0)[0], 1e-2/r)); d, Y, Gi = nystroem(s2, m2, 1); d = np.maximum(d/s2**2, 1e-2/r/s**2); e, V = np.linalg.eigh(Gi); F = Y@(V*np.sqrt(np.maximum(e, 0)))/s2[:,None]; low = (F*F).sum(1)
    if not staged: x = np.log(d/dH); say(f"{m1} + {m2} columns: diagonal within 1.5 of the true one {100*(abs(x) < np.log(1.5)).mean():.0f} %, within 2 {100*(abs(x) < np.log(2)).mean():.0f} %")
    H = F@F.T; R = H/np.sqrt(d)[:,None]/np.sqrt(d)[None]; R[np.diag_indices(k)] = 0; dH = np.maximum(d, np.maximum(np.minimum(R.max(1), 1)*d, low)); p_few = np.maximum(np.minimum(R.max(1), 1)*d, low)
R[np.diag_indices(k)] = 0; p = p_few if 'few' in opt else np.clip(R.max(1), 0, 1)*dH; del R; P = H; P[np.diag_indices(k)] = p; nu = (dH-p)*c0**2; P = P.astype(np.float32)
('save' in opt) and (np.savez(opt['save'], P=P, nu=nu, net=net, c0=c0, hi=hi, w=w, car=car), say('law written'), sys.exit(0))
kap = lambda z: w*np.logaddexp(0, z/w); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))); zhi = inv(np.minimum(hi, 1e9)); lcar = np.unique(car)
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
if 'with' in opt:
    D1 = np.fromfile(opt['with'], float, k, offset=16); f1 = np.fromfile(opt['with'], float, k, offset=16+8*(2*k+keep)); x = np.log(D/w/(D1/np.fromfile(opt['with'], float, k, offset=16+8*k))); say(f"widths in units of w against {opt['with'].split('/')[-1]}: within 1.5 {100*(abs(x) < np.log(1.5)).mean():.0f} %, within 2 {100*(abs(x) < np.log(2)).mean():.0f} %, largest {np.exp(x.max()):.2f}, smallest 1/{np.exp(-x.min()):.2f}; medians", {str(a): round(float(np.exp(np.median(x[car == a]))), 2) for a in lcar}, f"; overlap of the first direction {abs(Q[:,0]@f1):.3f}")
def tau(X):
    n = len(X); y = X-X.mean((0, 1)); F_ = np.fft.rfft(y, 2*n, axis=0); a = np.fft.irfft(np.abs(F_)**2, axis=0)[:n].mean(1)/np.arange(n, 0, -1)[:,None]; a /= a[0]; t = 2*np.cumsum(a, 0)-1; m = np.argmax(np.arange(n)[:,None] >= 5*t, 0); m[m == 0] = n-1; return t[m, range(X.shape[2])]
z0 = z
if 'use' in opt: D, rho, Q = np.fromfile(opt['use'], float, k, offset=16), np.fromfile(opt['use'], float, keep, offset=16+16*k), np.fromfile(opt['use'], float, k*keep, offset=16+16*k+8*keep).reshape(keep, k).T; say('from here on with the widths of', opt['use'].split('/')[-1])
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
