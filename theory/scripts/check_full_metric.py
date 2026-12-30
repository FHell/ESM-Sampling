"""35 §35.2: the capacity step with a full matrix as metric in place of one width per capacity and one stiff direction. In the model law of check_large_law.py (curvature at a centre, mirror coordinate, own laws as 1/kappa^2).
  check_full_metric.py CENTRE.bin|LAW.npz r wide [eps=.15,.3,.5,.8] [arm=diag|full] [chains=32] [wrong=1.0] [units=90] [upper=smooth|wall: the upper bound inside the coordinate, or a wall with the velocity turned round, as today; the latter for arm=diag] [spread=true: every capacity's width in the metric is its spread in the law, only the correlations are those of A]
CENTRE.bin: as written by check_capacity_curvature.jl. LAW.npz: P, nu, net, c0, hi, w, car (from check_large_law.py, save=). wrong: the metric is made from a law whose shared part and own parts are multiplied, pair by pair, by random factors of up to this size either way (kept symmetric and positive): how good must it be?
diag: widths = spread in the law, one stiff direction in a width of its own, as today. full: A = mean curvature of the law in z; the step is that of a law with identity curvature: z = L^-T y, A = L L'."""
import sys, time, numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular
opt = dict(a.split('=') for a in sys.argv if '=' in a); src, r, wide = [a for a in sys.argv[1:] if '=' not in a]; r, wide = float(r), float(wide); nc = int(opt.get('chains', 32)); arm = opt.get('arm', 'full'); t0 = time.time(); say = lambda *a: print(*a, f"[{time.time()-t0:.0f} s]", flush=True)
if src.endswith('.npz'): f = np.load(src); P, nu, net, c0, hi, w, car = [f[x] for x in ('P', 'nu', 'net', 'c0', 'hi', 'w', 'car')]
else:
    f = open(src, 'rb'); k, m = np.fromfile(f, np.int64, 2); N = np.fromfile(f, float, k*k).reshape(k, k); own, c0, lo, hi, cost = [np.fromfile(f, float, k) for _ in range(5)]; H = np.linalg.inv((N+N.T)/2); H = (H+H.T)/2; H[np.diag_indices(k)] -= own; dH = np.maximum(np.diag(H), 1e-6*own); q = 1/np.sqrt(dH); R = H*q[:,None]*q[None]; R[np.diag_indices(k)] = 0
    p = np.clip(R.max(1), 0, 1)*dH; P = H; P[np.diag_indices(k)] = p; nu = (dH-p)*c0**2; net = 1/c0-1/(hi-c0); w = 1/(r*float(opt['beta'])*cost); car = np.array([l.split()[0] for l in open(src+'.txt')])
k = len(c0); P32 = P.astype(np.float32); fold = opt.get('upper', 'smooth') == 'wall'; hs = np.minimum(hi, 1e9)/w; h = np.full(k, 1e12) if fold else hs; sig = lambda x: .5*(1+np.tanh(x/2)); zhi = w*(hs+np.log(-np.expm1(-hs))) if fold else None; rng = np.random.default_rng(1); lcar = np.unique(car)
kap = lambda z: w*(np.logaddexp(0, z/w)-np.logaddexp(0, z/w-h)); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))-np.log(-np.expm1(np.minimum(c/w-h, -1e-9))))      # the whole line onto (0, hi): no wall is left to be reflected at, which one capacity at a time would be wrong in a full metric
def slopes(z): a, b = sig(z/w), sig(z/w-h); p, q = a*(1-a), b*(1-b); return np.maximum(sig(z/w)*-np.expm1(-h)*sig(h-z/w), 1e-300), (p-q)/w, (p*(1-2*a)-q*(1-2*b))/w**2      # g = dc/dz, g', g''
def fc(c): return -r*(((c-c0).astype(np.float32)@P32).astype(float)-nu*(1/c-1/c0))-r*net
def force(z): g, g1, _ = slopes(z); return g*fc(np.maximum(kap(z), 1e-12))+g1/g
def run(z, pull, move, eps, n, gam=.5, save=1):      # pull: force -> kick, move: velocity -> way
    o = np.exp(-gam*eps); v = rng.standard_normal(z.shape); f_ = force(z); Z, G, V2 = [], [], 0
    for i in range(n):
        v = v+eps/2*pull(f_); z = z+eps/2*move(v); v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps/2*move(v)
        if fold: hit = z > zhi; z = np.where(hit, 2*zhi-z, z); v = np.where(hit, -v, v)      # as in check_large_law.py; for arm=diag only
        f_ = force(z); v = v+eps/2*pull(f_)
        if i % 50 == 0 and not np.mean(v**2) < 20: return None
        if i >= n//5 and i % save == 0: Z.append(z.astype(np.float32)); G.append(f_.astype(np.float32)); V2 = V2+(v**2).mean(0)
    return np.array(Z), np.array(G), V2/len(Z), z
def tau(X): n = len(X); y = X-X.mean((0, 1)); F_ = np.fft.rfft(y, 2*n, axis=0); a = np.fft.irfft(np.abs(F_)**2, axis=0)[:n].mean(1)/np.arange(n, 0, -1)[:,None]; a /= a[0]; t = 2*np.cumsum(a, 0)-1; m = np.argmax(np.arange(n)[:,None] >= 5*t, 0); m[m == 0] = n-1; return t[m, range(X.shape[2])]
D = np.minimum(np.minimum(1/np.sqrt(r*(np.diag(P)+nu/c0**2)+(c0+w)**-2.)/(-np.expm1(-c0/w)), 3*w+c0), wide*w); z = np.tile(inv(np.minimum(np.maximum(c0, 1e-2*w), .99*hs*w)), (nc, 1)); Q, rho = np.zeros((k, 1)), np.ones(1)
low = lambda u: u-((u@Q)*(1-rho))@Q.T
for turn in range(5):      # the widths and the stiff direction are learned as today
    Z, G, v2, z = run(z, lambda f: low(D*f), lambda v: D*low(v), .06, 400, save=5); Z, G = Z.reshape(-1, k).astype(float), G.reshape(-1, k).astype(float); D = np.minimum(Z.std(0), wide*w); Y = (G-G.mean(0))*D; g2, U = eigh(Y@Y.T/len(Y), subset_by_index=[len(Y)-1, len(Y)-1]); Q = Y.T@U; Q /= np.sqrt((Q*Q).sum(0)); rho = np.minimum(1, np.sqrt((Z/D@Q).std(0)/np.sqrt(g2)))
say(f"{k} capacities; stiff direction: frequency {np.sqrt(g2[0]):.1f}, rho {rho[0]:.3f}")
if arm == 'full':
    C = np.maximum(kap(Z), 1e-12); g, g1, g2_ = slopes(Z); gm = g.mean(0); x = float(opt.get('wrong', 1)); E_ = np.exp(np.log(x)*rng.uniform(-1, 1, k)) if x > 1 else np.ones(k)
    own_ = (g*g*r*(np.diag(P)+nu/C**2)-g1*fc(C)-g2_/g+(g1/g)**2).mean(0); A = r*gm[:,None]*P*gm[None]; A[np.diag_indices(k)] = np.maximum(own_, 1/(wide*w)**2+r*gm**2*np.diag(P)*1.0001); A = A*np.sqrt(E_)[:,None]*np.sqrt(E_)[None]
    d = 1/np.sqrt(np.diag(A)); A = A*d[:,None]*d[None]; e = np.linalg.eigvalsh(A) if k < 3000 else np.array([np.nan]*3); say('eigenvalues of the metric with diagonal 1: smallest, largest', e[[0, -1]].round(3)); L = cholesky(A+1e-6*np.eye(k), lower=True); Li = solve_triangular(L, np.eye(k), lower=True)*1.0; Li32 = Li.astype(np.float32); C_ = (Li*Li).sum(0)*d*d; s_ = np.minimum(Z.std(0), wide*w)/np.sqrt(C_); say('spread in the law over that of the metric: quantiles', np.quantile(s_, [.05, .5, .95]).round(2)); d = d*s_ if opt.get('spread', 'true') == 'true' else d; pull = lambda f: ((f*d).astype(np.float32)@Li32.T).astype(float); move = lambda v: (v.astype(np.float32)@Li32).astype(float)*d
else: pull = lambda f: low(D*f); move = lambda v: D*low(v)
z0 = z
for eps in [float(x) for x in opt.get('eps', '.15,.3,.5,.8').split(',')]:
    q = run(z0, pull, move, eps, max(60, int(float(opt.get('units', 90))/eps)))
    if q is None: say(f"{arm} eps {eps}: runs away"); continue
    Z, G, a, _ = q; C = kap(Z.astype(float)); L_ = np.log(np.maximum(C, 1e-9)); T = np.concatenate([tau(L_[:,:,j:j+200]) for j in range(0, k, 200)]); S = np.stack([C[:,:,car == x].sum(2) for x in lcar], 2); Sm = S.mean((0, 1)); z = z0
    vir = -((Z-Z.mean((0, 1)))*G).mean((0, 1)); say(f"  position times force, must be 1: mean {vir.mean():.3f}, 1 % {np.quantile(vir, .01):.2f}, 99 % {np.quantile(vir, .99):.2f}")
    say(f"{arm} eps {eps}: squared velocity mean {a.mean():.3f}, 99 % {np.quantile(a, .99):.2f}, largest {a.max():.2f}; times in steps: median {np.median(T):.1f}, 90 % {np.quantile(T, .9):.1f}; sums", dict(zip(lcar.tolist(), tau(S).round(1).tolist())), "means of the sums, GW", (Sm/1e3).round(1).tolist(), "their spreads", (S.std((0, 1))/1e3).round(2).tolist())
