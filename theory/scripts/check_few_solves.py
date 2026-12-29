"""27 §27.11: widths and stiff directions of the capacities from few solves instead of one per capacity? On the full curvature of check_capacity_curvature.jl, against the spreads of real runs. 15 s per arm.
  check_few_solves.py CENTRE.bin WIDTHS.txt ARM SEED KAP.f64 [KAP.f64 …] [r=2.93e-4] [beta=8.36e-4] [first=201] [net=FILE] [out=FILE.f64]
ARM: exact (every column) or M1+M2: H times M1 random signs in units of kappa0 + w for a first diagonal, then times M2 in units of that diagonal: a Nystroem form F F' and the rest of the diagonal by leaving
one probe out at a time (XDiag). Shared part P = F F' + diag(rest), rest from the largest correlation of a capacity with any other, local part nu / kappa^2 = what is left of the diagonal; then the model law as in
check_capacity_step.py widths. WIDTHS: those of the run, for w, its direction and a first line to compare with. KAP: capacities x columns, Float64, `kap` of the records of capacity_steps.jl."""
import os, sys, time
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_capacity_groups.py')).read(); exec(src.split("if sys.argv[1] == 'assemble':")[0])
opt = dict(a.split('=') for a in sys.argv if '=' in a); cen, wid, arm, seed, *files = [a for a in sys.argv[1:] if '=' not in a]
r, beta, first = float(opt.get('r', 2.93e-4)), float(opt.get('beta', 8.36e-4)), int(opt.get('first', 201)); rng = np.random.default_rng(int(seed))
H, _, c0, car, _, cost = load(cen); k = len(c0); w = 1/(r*beta*cost); f = open(cen, 'rb'); kk = np.fromfile(f, np.int64, 2); np.fromfile(f, float, kk[0]*kk[1]+3*kk[0]); hi = np.fromfile(f, float, k); net = 1/c0-1/(hi-c0)
if 'net' in opt: g_ = np.fromfile(opt['net']); assert abs(g_[k:]/c0-1).max() < 1e-6, 'net at other capacities'; net = g_[:k]      # of check_centre_prices.jl: the chain's own form, or capacities other than the solver's
used, w0, qu = np.array([[float(x) for x in l.split()[2:5]] for l in open(wid) if l[0] != '#']).T; assert abs(w/w0-1).max() < 1e-4, 'another r, beta or cost'
kap = lambda z: w*np.logaddexp(0, z/w); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))); zhi = inv(np.minimum(hi, 1e9)); sd = np.concatenate([inv(np.maximum(np.fromfile(a).reshape(-1, k)[first:], 1e-9)) for a in files]).std(0)
def show(name, D): x = np.log(D/sd); print(f"{name:34s} over the runs' spreads: within 1.5 {100*(abs(x) < np.log(1.5)).mean():.1f} %, within 2 {100*(abs(x) < np.log(2)).mean():.1f} %, largest {np.exp(x.max()):.2f}, smallest 1/{np.exp(-x.min()):.2f}; medians", {str(a): round(float(np.exp(np.median(x[car == a]))), 2) for a in np.unique(car)})
def nystroem(s, m):
    Om = rng.choice([-1., 1.], (k, m)); Y = s[:,None]*(H@(s[:,None]*Om)); G = Om.T@Y; e, V = np.linalg.eigh((G+G.T)/2); Gi = (V/np.maximum(e, 1e-10*e[-1]))@V.T; low = np.einsum('ij,ij->i', Y@Gi, Y); d = np.zeros(k)
    for j in range(m): b = Y@Gi[:,j]; d += low-b**2/Gi[j,j]+(Y[:,j]-(Y@(Gi@(Y.T@Om[:,j]))-b*(b@Om[:,j])/Gi[j,j]))*Om[:,j]
    return d/m, Y, Gi
if arm == 'exact':
    dH = np.diag(H); q = 1/np.sqrt(dH); R = H*q[:,None]*q[None]; print('eigenvalues of H, diagonal 1: number 1, 2, 3, 5, 10, 20, 50, 100, 200', np.linalg.eigvalsh(R)[::-1][[0, 1, 2, 4, 9, 19, 49, 99, 199]].round(1)); np.fill_diagonal(R, 0); p = R.max(1)*dH; P = H-np.diag(dH-p); nu = (dH-p)*c0**2; mul = lambda X: X@P
else:
    m1, m2 = map(int, arm.split('+')); s = c0+w; s2 = s/np.sqrt(np.maximum(nystroem(s, m1)[0], 1e-2/r)); d, Y, Gi = nystroem(s2, m2); d = np.maximum(d/s2**2, 1e-2/r/s**2)      # stiffness below a hundredth of the law's own 1 / (r s^2) does not matter
    e, V = np.linalg.eigh(Gi); F = Y@(V*np.sqrt(np.maximum(e, 0)))/s2[:,None]; low = (F*F).sum(1); q = 1/np.sqrt(d); R = (F@F.T)*q[:,None]*q[None]; np.fill_diagonal(R, 0); p = np.maximum(np.minimum(R.max(1), 1)*d, low); nu = (np.maximum(d, p)-p)*c0**2; mul = lambda X: (X@F)@F.T+X*(p-low)
def force(z): c = np.maximum(kap(z), 1e-12); g = -np.expm1(-c/w); return g*(-r*(mul(c-c0)-nu*(1/c-1/c0))-r*net)+(1-g)/w
nc, ns, eps, gam = 48, 400, .06, .5; D = np.minimum(1/np.sqrt(r*(p+nu/c0**2)+(c0+w)**-2.)/(-np.expm1(-c0/w)), 3*w+c0); z = np.tile(inv(np.maximum(c0, 1e-2*w)), (nc, 1)); Q, rho, o, t0 = np.zeros((k, 1)), np.ones(1), np.exp(-gam*eps), time.time()
for turn in range(7):
    v = rng.standard_normal(z.shape); f_ = force(z); Z, G = [], []; low_ = lambda u: u-((u@Q)*(1-rho))@Q.T
    for i in range(ns):
        v = v+eps/2*low_(D*f_); z = z+eps/2*D*low_(v); v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps/2*D*low_(v); hit = z > zhi; z = np.where(hit, 2*zhi-z, z); v = np.where(hit, -v, v); f_ = force(z); v = v+eps/2*low_(D*f_)
        if i > ns//3 and i % 5 == 0: Z.append(z.copy()); G.append(f_.copy())
    Z, G = np.concatenate(Z), np.concatenate(G); D = Z.std(0); ev, V = np.linalg.eigh(np.cov((G*D).T)); Q = V[:,::-1][:,:12]; fr = np.sqrt(ev[::-1][:12]); rho = np.minimum(1, np.sqrt((Z/D@Q).std(0)/fr))
if 'out' in opt: open(opt['out'], 'wb').write(np.array([k, Q.shape[1]], np.int64).tobytes()+D.tobytes()+w.tobytes()+rho.tobytes()+Q.T.tobytes())      # for make_direction.jl
show('used in the run', used); show(f'{arm}, seed {seed}', D); print(f"  first direction: overlap with the run's {abs(Q[:,0]@qu):.3f}, rho {rho[0]:.3f}; frequencies 1, 2, 3, 4, 6, 10:", fr[[0, 1, 2, 3, 5, 9]].round(1), f"; squared velocity {(v**2).mean():.2f}, {time.time()-t0:.0f} s")
