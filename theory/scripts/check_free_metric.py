"""theory/31 par. 31.19: the constant c_p cannot be bounded by Theta_P for an arbitrary metric P. One store, flat prices, power 1, year of T steps: lower bound of c_p from h = w.x, Var h / E w' G^-1 w, beside Theta at P = 1 and at the covariance of the law.  python -W ignore -I check_free_metric.py   (some 20 s)"""
import numpy as np, time
from scipy.linalg import solveh_banded
def paths(E, T, K, rng, n=20):   # exact draws: backward weights on a grid, then forward
    N = round(E*n); x = (np.arange(N)+.5)/n; ker = np.ones(2*n-1); b = np.ones(N); B = [b]
    for t in range(T): b = np.convolve(b, ker, "same"); b /= b.max(); B.append(b)
    B = B[::-1]; X = np.empty((K, T+1)); i = rng.choice(N, K, p=B[0]/B[0].sum()); X[:,0] = x[i]
    for t in range(1, T+1):
        off = np.arange(-n+1, n); J = i[:,None]+off; ok = (J >= 0) & (J < N); w = np.where(ok, B[t][np.clip(J, 0, N-1)], 0); c = w.cumsum(1); i = J[np.arange(K), (c < rng.random(K)[:,None]*c[:,-1:]).sum(1)]; X[:,t] = x[i]
    return X + (rng.random(X.shape)-.5)/n*.5
def run(E, T, every, rng, K=1500):
    X = paths(E, T, K, rng); D = np.diff(X, axis=1); D = np.clip(D, -1+1e-3, 1-1e-3); e2 = 1/(1-D)**2+1/(1+D)**2; u2 = 1/X**2+1/(E-X)**2; on = np.zeros(T+1); on[::every] = 1; best = 0
    t = np.arange(T+1)
    for m in range(0, 9):
        w = np.cos(np.pi*m*(t+.5)/(T+1)); h = X@w; q = 0.0
        for k in range(300):
            d = np.r_[e2[k], 0]+np.r_[0, e2[k]]+on*u2[k]+1e-12; ab = np.vstack([np.r_[0, -e2[k]], d]); q += w@solveh_banded(ab, w)
        best = max(best, h.var()/(q/300))
    C = np.cov(X.T); A = np.vstack([np.eye(T+1)[1:]-np.eye(T+1)[:-1], np.eye(T+1)]); p = np.r_[np.ones(T), on]
    def theta(P): Q = A@P@A.T; d = np.diag(Q); g = np.sqrt(p); return 2*np.linalg.eigvalsh(g[:,None]*Q**2/d[:,None]/d[None,:]*g[None,:])[-1]
    return best, theta(np.eye(T+1)), theta(C)
if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(3)
    for E, T in ((3, 200), (10, 400), (20, 800)):
        for every in (1, max(1, round(E*E/4))): c, a, b = run(E, T, every, rng); print("E %3d T %4d  variable on every %3d. level:  c_p at least %7.1f | 4 Theta at P = 1 %5.1f | 4 Theta at the covariance %7.1f" % (E, T, every, c, 4*a, 4*b), flush=True)
    print("%.0f s" % (time.time()-t0))
