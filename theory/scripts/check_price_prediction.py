# 34 §34.6. check_price_prediction.py ROOT RUN     ROOT/RUN: extract_steps.jl of a run at 1 730 nodes daily; ROOT/P1730.npy: H of G5 (curvature_1730_chain.bin) without the own bounds, on its diagonal the shared part of check_large_law.py, single precision
import sys, time, numpy as np
t0 = time.time(); root, name = sys.argv[1:3]; d = f"{root}/{name}/"; g_ = lambda n: np.fromfile(d+n); D, w, W, q = g_('D'), g_('w'), g_('wall'), g_('q'); n = len(D); r, beta, rho = g_('rb'); kap, F = [g_(x).reshape(-1, n) for x in ('kap', 'force')]; ran = g_('ran') > 0; car = np.array(open(d+'car').read().split('\n')); kinds = np.unique(car); q = q/np.linalg.norm(q); last = int(np.max(np.where(np.abs(F).sum(1) > 0)[0]))
g = -np.expm1(-kap/W); s = (F-(1-g)/W)/np.maximum(g, 1e-9)/r; unit = g*r*D; P = np.load(root+'/P1730.npy', mmap_mode='r'); low = lambda e: e-(1-rho)*np.outer(e@q, q)
def feats(b, e):
    dk = (kap[e]-kap[b]).astype(np.float32); u = unit[e]; own = np.stack([(1/np.maximum(kap[e], 1e-3)-1/np.maximum(kap[b], 1e-3))*np.sqrt(kap[b]*kap[e])*1., dk/D], 2)*u[:,:,None]/(r*D)[None,:,None]
    pr = [-(dk[:,car == c]@P[car == c]).astype(float)*u for c in kinds]; return own, np.stack(pr, 2)
for lag in (1, 3, 7):
    b = np.array([t for t in range(201, last-lag) if not ran[t] and not ran[t+lag]]); b = b[::max(1, len(b)//240)]; e = b+lag; y = (s[e]-s[b])*unit[e]; own, pr = feats(b, e); half = len(b)//2; est = np.zeros_like(y)
    for c in kinds:          # per receiving kind: six couplings, common; per capacity: two own coefficients
        i = car == c; X = pr[:,i]; Y = y[:,i].copy(); O = own[:,i]; th = np.zeros(6); o = np.zeros((i.sum(), 2))
        for it in range(6):
            R = Y[:half]-np.einsum('tia,ia->ti', O[:half], o); wt = 1/np.maximum((R**2).mean(0), 1e-6)**.5; A = (X[:half]*wt[None,:,None]).reshape(-1, 6); th = np.linalg.solve(A.T@A+1e-6*np.trace(A.T@A)*np.eye(6), A.T@(R*wt).ravel())
            R = Y[:half]-X[:half]@th; M = np.einsum('tia,tib->iab', O[:half], O[:half]); M += (1e-3*np.einsum('iaa->i', M)[:,None,None]+1e-12)*np.eye(2); o = np.linalg.solve(M, np.einsum('tia,ti->ia', O[:half], R)[:,:,None])[:,:,0]
        est[:,i] = X@th+np.einsum('tia,ia->ti', O, o)
        if lag == 1: print(f"   {c:8s} scale of the coupling from", ' '.join(f"{a} {x:.1f}" for a, x in zip(kinds, th)))
    te = slice(half, None); m = lag+1; f0, f1 = low(y[te]), low(y[te]-est[te]); q_ = lambda x: np.quantile((x**2).mean(0), [.5, .9, .99]).round(3)
    print(f"lag {lag}, {len(b)-half} pairs of the second half: rms held {np.sqrt((f0**2).mean()):.3f}, predicted {np.sqrt((f1**2).mean()):.3f}; mean square per capacity (50, 90, 99 %): held {q_(f0)}, predicted {q_(f1)} [{time.time()-t0:.0f} s]")
    print('      heat along the sums at a share of 1/'+str(m)+', %, held > predicted:', ' '.join(f"{c} {15*(m-1)*((f0[:,car == c].sum(1))**2).mean()/(car == c).sum():.0f}>{15*(m-1)*((f1[:,car == c].sum(1))**2).mean()/(car == c).sum():.0f}" for c in kinds))
