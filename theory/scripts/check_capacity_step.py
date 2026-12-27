"""27 §27.11: does a capacity chain with the metric P + diag(nu / kappa^2) from the solver's centre need fewer steps than the present one (27 §27.10)? On a model law of the 219 capacities, not on dispatch.
  check_capacity_step.py CENTRE.bin TRUE.bin RECORDDIR MODE CHAINS STEPS EPS [F [PART]]      MODE present | new | widths (widths and stiff direction from the centre alone, against those of the run, RECORDDIR none: without; written to CENTRE_widths_F.txt; F: factor of the model law, 1 is best; TRUE not used); F: factor of the metric's curvature (0.22 = that of the law); PART: longest part of the free motion (0.025)
Law U = r f [D'P D / 2 - sum nu (log(kappa/kappa0) - D/kappa0)], D = kappa - kappa0, f = 0.22, P and nu from TRUE.bin (another state than the centre), kappa <= hi. Coordinate z, kappa = w log(1 + e^(z/w)). Force noise as recorded."""
import os, sys, time
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_capacity_groups.py')).read(); exec(src.split("if sys.argv[1] == 'two':")[0])
cen, tru, rec, mode = sys.argv[1:5]; nc, ns = int(sys.argv[5]), int(sys.argv[6]); eps = float(sys.argv[7]); fm = float(sys.argv[8]) if len(sys.argv) > 8 else .22; part = float(sys.argv[9]) if len(sys.argv) > 9 else .025
r, beta, f, gam = 1e-3, 4e-5, .22, 1.0; rng = np.random.default_rng(7)
def split(path):
    H, _, c, car, _, cost = load(path); q = 1/np.sqrt(np.diag(H)); R = H*q[:,None]*q[None]; np.fill_diagonal(R, 0); p = R.max(1)*np.diag(H); return H-np.diag(np.diag(H))+np.diag(p), (np.diag(H)-p)*c**2, c, car, cost, p
Pc, nuc, c0, car, cost, pc = split(cen); Pt, nut, *_ = split(tru); k = len(c0); w = 1/(r*beta*cost); q_ = 1/np.sqrt(pc); Q = r*fm*tree(Pc*q_[:,None]*q_[None])/(q_[:,None]*q_[None]); nuq = r*fm*nuc
g_ = open(cen, 'rb'); kk = np.fromfile(g_, np.int64, 2); np.fromfile(g_, float, kk[0]*kk[1]+3*kk[0]); hi = np.fromfile(g_, float, k)
kap = lambda z: w*np.logaddexp(0, z/w); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))); zhi = inv(np.minimum(hi, 1e9))
if os.path.isdir(rec): R_ = {a: np.concatenate([np.fromfile(f'{rec}/{run}_{a}.f64').reshape(-1, k)[1001:] for run in ('E68', 'big')]) for a in ('kap', 'noise')}
sn = r*np.sqrt((R_['noise']**2).mean(0)/3) if os.path.isdir(rec) else 0*w      # mean of three rounds
def force(z, noise=True):      # of the law of z
    c = np.maximum(kap(z), 1e-12); g = -np.expm1(-c/w); F = -r*f*((c-c0)@Pt-nut*(1/c-1/c0))
    return g*(F+(sn*rng.standard_normal(z.shape) if noise else 0))+(1-g)/w
if mode == 'widths':
    Pt, nut, f = Pc, nuc, fm; A = r*f*(np.diag(Pc)+nuc/c0**2)+(c0+w)**-2.; Dg = np.minimum(1/np.sqrt(A)/(-np.expm1(-c0/w)), 3*w+c0); z = np.tile(inv(np.maximum(c0, 1e-2*w)), (nc, 1)); q, rho = np.zeros(k), 1.0
    for turn in range(6):
        v = rng.standard_normal(z.shape); F = force(z, False); Z, G = [], []; o = np.exp(-gam*eps); L = lambda v: Dg*(v-(1-rho)*(v@q)[:,None]*q); LT = lambda F: (lambda u: u-(1-rho)*(u@q)[:,None]*q)(Dg*F)
        for s in range(ns):
            v = v+eps/2*LT(F); z = z+eps*L(v)/2; v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps*L(v)/2; hit = z > zhi; z = np.where(hit, 2*zhi-z, z); v = np.where(hit, -v, v); F = force(z, False); v = v+eps/2*LT(F)
            if s > ns//3 and s % 5 == 0: Z.append(z.copy()); G.append(F.copy())
        Z, G = np.concatenate(Z), np.concatenate(G); new = Z.std(0); print(f"  turn {turn}: squared velocity {(v**2).mean():.2f}, widths changed by {np.median(np.abs(np.log(new/Dg))):.2f} (median of logs)"); Dg = new
        ev, vec = np.linalg.eigh(np.cov((G*Dg).T)); q = vec[:,-1]*np.sign(vec[:,-1].sum()); freq = np.sqrt(ev[-1]); rho = min(1, np.sqrt((Z/Dg@q).std()/freq))
    names = [l.split()[:2] for l in open(cen+'.txt')]; out_ = cen[:-4]+f'_widths_{fm:g}.txt'; open(out_, 'w').write(f"# stiff direction's width rho {rho:.6g}, r {r:g}, beta {beta:g}, factor {f:g}; carrier node width-of-z(MW) w(MW) direction-in-units-of-the-widths\n"+''.join(f"{a} {b} {x:.8g} {y:.8g} {u:.8g}\n" for (a, b), x, y, u in zip(names, Dg, w, q/np.linalg.norm(q)))); print('written', out_)
    if not os.path.isdir(rec): sys.exit()      # RECORDDIR "none": a grid without runs
    D0 = np.fromfile(f'{rec}/E68_sig.f64')[:k]; Zr = inv(np.maximum(R_['kap'], 1e-6)); parts = [np.concatenate([np.fromfile(f'{rec}/{a}_{x}.f64').reshape(-1, k)[1001:] for a in ('E68', 'big')]) for x in ('force', 'noise')]; g = -np.expm1(-R_['kap']/w)
    def learned(D): C = np.cov((parts[0]*D).T)-np.diag(((r*g*parts[1])**2).mean(0)/3*D**2); e, V_ = np.linalg.eigh(C); a = V_[:,-1]*np.sign(V_[:,-1].sum()); return a, min(1, np.sqrt((Zr/D@a).std()/np.sqrt(e[-1])))
    for name, D in (('widths H67 used', D0), ('spreads of H67', Zr.std(0))):
        a, ra = learned(D); a2 = a*Dg/D; b = q*D/Dg; print(f"f {f}: model width / {name}: within 1.5 for {100*(np.abs(np.log(Dg/D)) < np.log(1.5)).mean():.0f} %, within 2 for {100*(np.abs(np.log(Dg/D)) < np.log(2)).mean():.0f} %;", {str(x): round(float(np.median((Dg/D)[car == x])), 2) for x in np.unique(car)}, f"; overlap of the directions {q@a:.3f}; its width: model {rho:.3f}, run {ra:.3f}")
    print("   share by kind, model and run:", {str(x): (round(float((q[car == x]**2).sum()), 2), round(float((a[car == x]**2).sum()), 2)) for x in np.unique(car)}); sys.exit()
z0 = inv(np.maximum(R_['kap'], 1e-6)); z = z0[rng.integers(0, len(z0), nc)].copy(); out = np.empty((ns, nc, k)); o = np.exp(-gam*eps); t0 = time.time(); calls = 0
if mode == 'present':
    Dg = z0.std(0); X = z0[rng.integers(0, len(z0), 1000)]; G = np.array([force(x[None], False)[0] for x in X])*Dg; ev, vec = np.linalg.eigh(np.cov(G.T)); q = vec[:,-1]; freq = np.sqrt(ev[-1]); rho = min(1, np.sqrt((z0/Dg@q).std()/freq)); print(f"stiff direction: frequency {freq:.1f}, width {rho:.3f}; next {np.sqrt(ev[-2]):.1f}")
    L = lambda v: Dg*(v-(1-rho)*(v@q)[:,None]*q); LT = lambda F: (lambda u: u-(1-rho)*(u@q)[:,None]*q)(Dg*F); v = rng.standard_normal(z.shape); F = force(z)
    def drift(z, v, h):
        z = z+h*L(v)
        for a, i in zip(*np.where(z > zhi)): l = -(1-rho)*q[i]*q; l[i] += 1; v[a] -= 2*(l@v[a])/(l@l)*l; z[a, i] = 2*zhi[i]-z[a, i]
        return z, v
    for s in range(ns):
        v = v+eps/2*LT(F); z, v = drift(z, v, eps/2); v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z, v = drift(z, v, eps/2); F = force(z); v = v+eps/2*LT(F); out[s] = z
    sq = 0
else:
    def geo(z):
        c = np.maximum(kap(z), 1e-12); g = -np.expm1(-c/w); a = (1-g)/w; D = nuq*(g/c)**2+(c+w)**-2.; dD = g*(2*nuq*(g/c)*(a/c-g/c**2)-2*(c+w)**-3.); B = g[:,:,None]*Q*g[:,None,:]; C = B.copy(); C[:,range(k),range(k)] += D; return C, B, D, dD, a
    def rates(z, p):
        C, B, D, dD, a = geo(z); I = np.linalg.inv(C); v = np.einsum('aij,aj->ai', I, p); d = np.einsum('aii->ai', I); return v, a*(1-d*D-v*np.einsum('aij,aj->ai', B, v))+.5*dD*(d-v*v), d
    def flow(z, p, h):      # implicit midpoint of p'G^-1 p / 2 + log det G / 2
        zm, pm = z, p
        for _ in range(6): v, dT, d = rates(zm, pm); zm, pm = z+h/2*v, p-h/2*dT
        z, p = 2*zm-z, 2*pm-p; bad = z > zhi
        if bad.any():
            I = np.linalg.inv(geo(np.minimum(z, zhi))[0])
            for a, i in zip(*np.where(bad)): p[a, i] -= 2*(I[a, i]@p[a])/I[a, i, i]; z[a, i] = 2*zhi[i]-z[a, i]
        return z, p
    def way(z, p):      # half the step, in parts of at most `part`: with one part of 0.1 and four iterations the midpoint was not solved, the means were off
        m = int(np.ceil(eps/2/part-1e-9))
        for _ in range(m): z, p = flow(z, p, eps/2/m)
        return z, p
    draw = lambda z: np.einsum('aij,aj->ai', np.linalg.cholesky(geo(z)[0]), rng.standard_normal(z.shape)); p = draw(z); F = force(z)
    for s in range(ns): p = p+eps/2*F; z, p = way(z, p); p = o*p+np.sqrt(1-o*o)*draw(z); z, p = way(z, p); F = force(z); p = p+eps/2*F; out[s] = z
print(f"{mode}, eps {eps}, metric factor {fm}, parts {part}: {nc} chains, {ns} steps, {time.time()-t0:.0f} s, finite {np.isfinite(out).all()}")
def tau(x):      # integrated time, steps, common mean; x (steps, chains)
    n = len(x); y = x-x.mean(); F_ = np.fft.rfft(y, 2*n, axis=0); a = np.fft.irfft(np.abs(F_)**2, axis=0)[:n].mean(1)/np.arange(n, 0, -1); a /= a[0]; t = 2*np.cumsum(a)-1; m = np.argmax(np.arange(n) >= 5*t); return t[m if m else -1]
b = ns//5; C = kap(out[b:]); LC = np.log(np.maximum(C, 1e-9)); T = np.array([tau(LC[:,:,i]) for i in range(k)]); Rk = R_['kap']; cs = C.reshape(-1, k)
print("  time of log kappa, steps: median %.1f, 90 %% %.1f, largest %.1f" % tuple(np.quantile(T, (.5, .9, 1))))
for x in np.unique(car): i = car == x; print(f"  {x}: time {np.median(T[i]):.1f}; spread/mean {np.median(cs[:,i].std(0)/cs[:,i].mean(0)):.2f} (records {np.median(Rk[:,i].std(0)/Rk[:,i].mean(0)):.2f}); sum: mean {cs[:,i].sum(1).mean()/1e3:.2f} GW, spread {cs[:,i].sum(1).std()/1e3:.3f} (records {Rk[:,i].sum(1).mean()/1e3:.2f}, {Rk[:,i].sum(1).std()/1e3:.3f}), time {tau(C[:,:,i].sum(2)):.1f}")
G = np.where(car == 'gas')[0]; pr = [rng.choice(G, 2, replace=False) for _ in range(40)]; print("  contrasts of two gas units: time, median %.1f, largest %.1f" % tuple(np.quantile([tau(C[:,:,i]-C[:,:,j]) for i, j in pr], (.5, 1))))
np.save(f'/p/tmp/hellmann/esm/theory/step_{mode}_{eps}_{fm}_{part}.npy', np.stack([cs.mean(0), cs.std(0), T]))
