"""H112: the spread of every kind's sum in the model law of H109's 224 products (the "one spread" of the arrival's rule), by the chains of theory/scripts/check_large_law.py (its step, 48 chains, eps 0.1, 120 units of time), which prints times alone.
  spread.py LAW.npz (its save=) WIDTHS.f64 OUT.txt"""
import sys, numpy as np
q = np.load(sys.argv[1]); P, nu, net, c0, hi, w, car = [q[a] for a in ('P', 'nu', 'net', 'c0', 'hi', 'w', 'car')]; k = len(w); r = 4.8763e-5; f = sys.argv[2]; keep = int(np.fromfile(f, np.int64, 2)[1]); D = np.fromfile(f, float, k, offset=16); assert abs(np.fromfile(f, float, k, offset=16+8*k)/w-1).max() < 1e-9
rho = np.fromfile(f, float, 1, offset=16+16*k); Q = np.fromfile(f, float, k, offset=16+16*k+8*keep)[:, None]; kap = lambda z: w*np.logaddexp(0, z/w); inv = lambda c: w*(c/w+np.log(-np.expm1(-c/w))); zhi = inv(np.minimum(hi, 1e9)); kinds = np.unique(car); rng = np.random.default_rng(1)
def force(z): c = np.maximum(kap(z), 1e-12); g = -np.expm1(-c/w); return g*(-r*(((c-c0).astype(np.float32)@P).astype(float)-nu*(1/c-1/c0))-r*net)+(1-g)/w
low = lambda u: u-((u@Q)*(1-rho))@Q.T; z = np.tile(inv(np.maximum(c0, 1e-2*w)), (48, 1)); v = rng.standard_normal(z.shape); F = force(z); eps = .1; o = np.exp(-.5*eps); S = []
for i in range(1200):
    v = v+eps/2*low(D*F); z = z+eps/2*D*low(v); v = o*v+np.sqrt(1-o*o)*rng.standard_normal(v.shape); z = z+eps/2*D*low(v); hit = z > zhi; z = np.where(hit, 2*zhi-z, z); v = np.where(hit, -v, v); F = force(z); v = v+eps/2*low(D*F)
    if i >= 300: c = kap(z); S.append(np.stack([c[:, car == a].sum(1) for a in kinds], 1))
S = np.array(S)/1e3; h = len(S)//2
with open(sys.argv[3], 'w') as g:
    for j, a in enumerate(kinds): print(a, f"{S[:,:,j].std():.4f} {S[:,:,j].mean():.3f}", file=g); print(f"{a}: spread {S[:,:,j].std():.3f} GW (halves {S[:h,:,j].std():.3f} {S[h:,:,j].std():.3f}), mean {S[:,:,j].mean():.2f}")
