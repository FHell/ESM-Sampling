"""35 §35.3: independent samples by equal forces. A state z' of the cheap model law with its force s = f_model(z'); the state z of the true law with f_true(z) = s is the sample. Exact if the model is right, and for two quadratic laws that differ in their centre only.
  check_equal_force.py LAW.npz r wide every=8 [wrong=2] [own=2] [shift=1] [chains=16] [samples=320]
Here the law of LAW.npz (every so many-th capacity) is the true one; the model has its shared part and own parts wrong by random factors of up to `wrong` and `own` either way, and its centre off by `shift` spreads at random.
Printed: errors of the means in spreads and ratios of spreads, for the model itself and for the equal-force samples, by sums and single capacities; the residual after each force evaluation (Anderson over the model's mean curvature)."""
import sys, time, numpy as np
from scipy.linalg import cho_factor, cho_solve
opt = dict(a.split('=') for a in sys.argv if '=' in a); src, r, wide = [a for a in sys.argv[1:] if '=' not in a]; r, wide = float(r), float(wide); t0 = time.time(); say = lambda *a: print(*a, f"[{time.time()-t0:.0f} s]", flush=True)
f = np.load(src); j = np.arange(0, len(f['c0']), int(opt.get('every', 8))); P0, nu0, net0, c0, hi, w, car = f['P'][np.ix_(j, j)], *[f[x][j] for x in ('nu', 'net', 'c0', 'hi', 'w', 'car')]; k = len(j); rng = np.random.default_rng(3); h = np.minimum(hi, 1e9)/w; sig = lambda x: .5*(1+np.tanh(x/2)); lcar = np.unique(car)
kap = lambda z: np.maximum(w*(np.logaddexp(0, z/w)-np.logaddexp(0, z/w-h)), 1e-12); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))-np.log(-np.expm1(np.minimum(c/w-h, -1e-9))))
def slopes(z): a, b = sig(z/w), sig(z/w-h); p, q = a*(1-a), b*(1-b); return np.maximum(a*-np.expm1(-h)*sig(h-z/w), 1e-300), (p-q)/w, (p*(1-2*a)-q*(1-2*b))/w**2
class Law:
    def __init__(s, P, nu, net): s.P, s.nu, s.net = P, nu, net
    def fc(s, c): return -r*((c-c0)@s.P-s.nu*(1/c-1/c0))-r*s.net
    def force(s, z): g, g1, _ = slopes(z); return g*s.fc(kap(z))+g1/g
    def curv(s, Z):
        g, g1, g2 = slopes(Z); C = kap(Z); gm = g.mean(0); A = r*gm[:,None]*s.P*gm[None]; A[np.diag_indices(k)] = np.maximum((g*g*r*(np.diag(s.P)+s.nu/C**2)-g1*s.fc(C)-g2/g+(g1/g)**2).mean(0), (wide*w)**-2.+r*gm**2*np.diag(s.P)); return A
    def chain(s, nc, n, eps=.12):      # full metric, two turns of learning
        z = np.tile(inv(np.minimum(np.maximum(c0, 1e-2*w), .99*h*w)), (nc, 1)); A = s.curv(z)
        for m in (n//4, n//4, n):
            d = 1/np.sqrt(np.diag(A)); L = np.linalg.cholesky(A*d[:,None]*d[None]+1e-6*np.eye(k)); Li = np.linalg.solve(L, np.eye(k)); o = np.exp(-.5*eps); v = rng.standard_normal(z.shape); f_ = s.force(z); Z = []
            for i in range(m):
                v = v+eps/2*(f_*d)@Li.T; z = z+eps/2*(v@Li)*d; v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps/2*(v@Li)*d; f_ = s.force(z); v = v+eps/2*(f_*d)@Li.T
                if i >= m//5 and i % 4 == 0: Z.append(z)
            Z = np.array(Z); A = s.curv(Z.reshape(-1, k))
        return Z, A
x, y, sh = [float(opt.get(a, b)) for a, b in (('wrong', 2), ('own', 2), ('shift', 1))]; e = np.exp(np.log(x)*rng.uniform(-1, 1, k)/1); T = Law(P0, nu0, net0); nc, ns = int(opt.get('chains', 16)), int(opt.get('samples', 320))
ZT, AT = T.chain(nc, 900); sd = kap(ZT).reshape(-1, k).std(0); M = Law(P0*np.sqrt(e)[:,None]*np.sqrt(e)[None], nu0*np.exp(np.log(y)*rng.uniform(-1, 1, k)), net0.copy()); M.net = net0-(sh*sd*rng.standard_normal(k)*.3)@M.P; ZM, AM = M.chain(nc, 900); say(k, 'capacities; both chains done')
zp = ZM.reshape(-1, k)[rng.choice(ZM.shape[0]*nc, ns, replace=False)]; s = M.force(zp); F = cho_factor(AM+1e-9*np.diag(np.diag(AM))); sc = 1/np.sqrt(np.diag(AM)); z = zp.copy(); X, R, res = [], [], []
for it in range(12):      # Anderson, sample by sample; a step of at most 3 widths
    d = T.force(z)-s; g = cho_solve(F, d.T).T; res.append(np.sqrt((g/sc)**2).mean(1)); X.append(z); R.append(g); X, R = X[-6:], R[-6:]; zn = np.empty_like(z)
    for a in range(ns):
        dR = np.array([R[i+1][a]-R[i][a] for i in range(len(R)-1)]).reshape(-1, k)/sc; dX = np.array([X[i+1][a]-X[i][a] for i in range(len(X)-1)]).reshape(-1, k); c = np.linalg.lstsq(dR.T, g[a]/sc, rcond=1e-6)[0] if len(dR) else np.zeros(0); zn[a] = z[a]+np.clip(g[a]-c@(dX+dR*sc), -3*sc, 3*sc)
    if it < 11: z = zn
say('distance left, widths, after each force evaluation: median', [float(f'{np.median(q):.2g}') for q in res], 'worst', [float(f'{q.max():.2g}') for q in res])
def show(name, Z):
    C, B = kap(Z.reshape(-1, k)), kap(ZT.reshape(-1, k)); S, U = [np.stack([q[:,car == x].sum(1) for x in lcar], 1) for q in (C, B)]; m = (C.mean(0)-B.mean(0))/B.std(0); q = C.std(0)/B.std(0)
    say(f"{name}: sums, error in spreads", dict(zip(lcar.tolist(), ((S.mean(0)-U.mean(0))/U.std(0)).round(2).tolist())), 'ratio of spreads', (S.std(0)/U.std(0)).round(2).tolist(), f"| single: error rms {np.sqrt((m**2).mean()):.2f}, 99 % {np.quantile(abs(m), .99):.2f}; ratio of spreads 5, 50, 95 %", np.quantile(q, [.05, .5, .95]).round(2).tolist())
half = ZT.shape[0]//2; show('true law, its first half (noise of this test)', ZT[:half]); show('model law', zp); show('equal forces', z)
