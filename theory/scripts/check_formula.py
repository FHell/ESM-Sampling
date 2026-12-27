"""31 §31.29: any multiplier formula in the matrix inequality of Prop. 81, derivatives by complex steps (so a formula is only its fields V_a, w_a).
Z = G - A + eta P (+ a stiffness pays for itself); printed: largest eigenvalue of Z relative to G over rooms and stiffnesses, by a search.
Usage: check_formula.py CASE SECONDS FORMULA ALPHA ETA [name=value ...]      CASE as in check_master.py; FORMULA: soft | size | share | geo"""
import numpy as np, sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import check_master as cm
PAR = dict(K0=1., K2=10., c=3., q=2., th=1., m=0., B=0., B0=0., cM=1., w=0., s=1., p=1., pay=2.)      # B=1: largest against M (this is B of Prop. 81) instead of against G; pay=1: a stiffness K is a limit at about its mean room and pays K, not K^2
def fields(F, u, n, var, thf, alpha):
    """V (limits x d), w (limits x d) at complex rooms u; thf(u) = theta''"""
    th = thf(u); M = (n.T * th) @ n; tau = np.linalg.inv(M); m, d = n.shape; V = []; w = []
    for a in var:
        kap = np.zeros(m, complex); kap[var] = PAR['K0'] * u[a] / u[var]; kap[a] = 0; M0 = (n.T * (th * (1 + kap))) @ n; z0 = np.linalg.solve(M0, n[a]); z = z0
        if F == 'geo':                       # hold by rooms: cM M + K0 (rooms' own matrix G without a), the size of the near corner as in 'size'; w: 0 as before, 1 leverage^s n_a / u_a, 2 what a nearer limit does not explain
            hold = np.zeros(m, complex); hold[var] = PAR['K0'] * (u[a] / u[var])**PAR['p'] / u[var]; hold[a] = 0; chi = np.zeros(m, complex); chi[var] = 1 / (1 + (u[var] / (PAR['c'] * u[a]))**PAR['q']); p = chi @ n; r = chi @ u
            nn = np.outer(n[a], n[a]); N0 = PAR['cM'] * M + (n.T * hold) @ n + PAR['K2'] * chi.sum()**PAR['m'] / r * np.outer(p, p) + 1e-9 * M + nn / u[a]; z = np.linalg.solve(N0, n[a])
            if PAR['w'] == 0: ww = M @ z0 / u[a]
            else:
                Gh = (n[var].T / u[var]**2) @ n[var]; e = np.linalg.solve(Gh, n[a]) / u[a]**2; lev = n[a] @ e; ww = lev**PAR['s'] * n[a] / u[a] if PAR['w'] == 1 else (n[a] / u[a] * (1 + PAR['s']) - PAR['s'] * ((Gh - nn / u[a]**2) @ e) * u[a])
            V.append(alpha * u[a] * z / (n[a] @ z)); w.append(ww); continue
        if F == 'size':                      # hold also the size of the near corner, r_a = sum chi_b u_b over limits with a variable, a included
            chi = np.zeros(m, complex); chi[var] = 1 / (1 + (u[var] / (PAR['c'] * u[a]))**PAR['q']); p = chi @ n; r = chi @ u; z = np.linalg.solve(M0 + PAR['K2'] * chi.sum()**PAR['m'] / r * np.outer(p, p), n[a])
        if F == 'share':                     # soft, then without its part along the size: V = u_a xi - th (u_a / r) x (field that shrinks the near corner as a whole)
            chi = np.zeros(m, complex); chi[var] = 1 / (1 + (u[var] / (PAR['c'] * u[a]))**PAR['q']); p = chi @ n; r = chi @ u; e = np.linalg.solve(M0, p); V.append(alpha * (u[a] * z / (n[a] @ z) - PAR['th'] * u[a] * (p @ z) / (n[a] @ z) * e / (p @ e))); w.append(M @ z0 / u[a]); continue
        V.append(alpha * u[a] * z / (n[a] @ z)); w.append(M @ z0 / u[a])
    return np.array(V), np.array(w)
def Zmat(F, u, n, var, thf, alpha, eta, parts=False):
    d = n.shape[1]; h = 1e-40; V, w = fields(F, u.astype(complex), n, var, thf, alpha); V, w = V.real, w.real; dV = np.zeros((d,) + V.shape); dw = np.zeros((d,) + w.shape)
    for i in range(d): a, b = fields(F, u + 1j * h * n[:, i], n, var, thf, alpha); dV[i], dw[i] = a.imag / h, b.imag / h
    div = np.einsum('iai->a', dV); dwV = np.einsum('iaj,ai->aj', dw, V); th = thf(u.astype(complex)).real; M = (n.T * th) @ n; tau = np.linalg.inv(M); G = (n[var].T / u[var]**2) @ n[var]
    A = -(np.einsum('a,ai,aj->ij', div, w, w) + np.einsum('ai,aj->ij', w, dwV) + np.einsum('ai,aj->ij', dwV, w)); B = np.einsum('ai,aj->aij', V @ M, w); S = np.einsum('ai,ajk->ijk', w, (B + B.transpose(0, 2, 1)) / 2); P = np.einsum('ijk,lmn,jm,kn->il', S, S, tau, tau, optimize=True)
    return (G - A + eta * P, G, M, A, P) if parts else (G - A + eta * P, G)
def graded(u, n, var):
    """the same problem in coordinates made of the rows that matter most, each measured in its room: digits survive rooms that differ by 1e6 and rows that are almost parallel (the result does not depend on the coordinates)"""
    d = n.shape[1]; W = (n[var] / u[var][:, None]).copy(); B = []
    for _ in range(d):
        l = (W**2).sum(1); i = int(np.argmax(l)); B.append(var[i]); W = W - np.outer(W @ W[i], W[i]) / l[i]; W[i] = 0
    T = np.linalg.solve(n[B].T, n.T).T; T[abs(T) < 1e-13 * abs(T).max(1, keepdims=True)] = 0; return T * u[B]
def search(name, T, F, alpha, eta, seed=0):
    rng = np.random.default_rng(seed); d, f = (cm.case if name == 'pair' or name[:4] == 'kink' else cm.more)(name); best = (-9e9, None); t0 = time.time(); k = 0
    def ev(z):
        if abs(z).max() > 7: return -9e9
        g = one(z, graded); return min(g, one(z, lambda u, n, var: n), one(z, lambda u, n, var: graded(u, n[:, ::-1] + .37 * n, var))) if g > 1 else g      # a large value has to show in three systems of coordinates, or it is round-off
    def one(z, coord):
        u, n, var, th, _ = f(z); o = np.setdiff1d(np.arange(len(u)), var); fix = th[o]
        def thf(v): t = np.zeros(len(v), complex); t[var] = 1 / v[var]; t[o] = fix; return t
        try: n = coord(u, n, var); Z, G = Zmat(F, u, n, var, thf, alpha, eta)
        except np.linalg.LinAlgError: return -9e9
        Y = (n[o].T * fix**PAR['pay']) @ n[o]; r = cm.rel(Z - Y - PAR['B0'] * (n.T * thf(u).real) @ n, G + Y) if PAR['B0'] else cm.rel(Z - Y, G + Y) if len(o) else cm.rel(Z, (n.T / u) @ n if PAR['B'] else G); return r if np.isfinite(r) else -9e9
    while time.time() - t0 < T:
        z = rng.normal(size=d) * rng.choice([1, 3]); g = ev(z); q = 1.; k += 1
        for _ in range(120):
            y = z + q * rng.normal(size=d) * (rng.random(d) < .6); h = ev(y)
            if h > g: z, g = y, h; q = min(2, 1.3 * q)
            else: q = max(.01, .95 * q)
            if time.time() - t0 > T: break
        if g > best[0]: best = (g, z)
    return best, k, f(best[1])
if __name__ == '__main__':
    name, T, F, al, eta = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    for z in sys.argv[6:]: k_, v = z.split('='); PAR[k_] = float(v)
    b, k, s = search(name, T, F, al, eta); print('%s %s alpha %g eta %g %s: largest %.3f (%d starts) at rooms %s, stiffness %s' % (name, F, al, eta, ' '.join(sys.argv[6:]), b[0], k, s[0][:len(s[2])].round(3), s[3][len(s[2]):].round(3)), flush=True)
