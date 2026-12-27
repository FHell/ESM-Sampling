"""31 §31.31, Prop. 84: n walls u_1..u_n (independent coordinates of R^N), metric M = K + sum du_c^2/u_c, K constant with K e = 0 for the common shift e, flat law. (1) the pointwise facts of the proof at random K, rooms and n;
(2) n = 3 consecutive levels of a store near empty (K = k (change^2 + change^2)): largest ratio of int sum p^2 to int ||H||^2 over trial functions, Gauss quadrature in logarithms of the rooms (a lower bound of the constant).
Usage: check_many_walls.py"""
import numpy as np
rng = np.random.default_rng(0)
def points(n, extra, trials=20000):
    N = n + extra; w = np.zeros(5); e = np.r_[np.ones(n), np.zeros(extra)]
    for _ in range(trials):
        m = rng.integers(N - 1, N + 4); F = rng.normal(size=(m, N)) * np.exp(rng.uniform(-3, 3, (m, 1))); F -= np.outer(F @ e, e) / n; K = F.T @ F * np.exp(rng.uniform(-8, 8)); u = np.exp(rng.uniform(-12, 6, n)); a = int(np.argmin(u)); b = int(rng.choice([c for c in range(n) if c != a]))
        M = K + np.diag(np.r_[1 / u, np.zeros(extra)]); d = np.sqrt(np.diag(M)); tau = np.linalg.inv(M / np.outer(d, d)) / np.outer(d, d); s = np.zeros(N); s[b], s[a] = 1, -1
        Ki = np.linalg.pinv(K, rcond=1e-13); sig2 = s @ Ki @ s; T = s @ tau @ s; ea, eb = np.eye(N)[a], np.eye(N)[b]
        w = np.maximum(w, [tau[a, a] / u[a], (e @ M @ e) * u[a] / n, tau[b, b] / u[b], T / (2 * u[b]), T / sig2])
    print('n = %d, %d more coordinates: tau_aa <= u_a: %.4f | M(e,e) <= n/u_a: %.4f | tau_bb <= u_b: %.4f | T_b <= 2 u_b: %.4f | T_b <= sigma^2: %.4f   (all must be <= 1)' % (n, extra, *w), flush=True)
def store(k=1., m=34):
    g, w = np.polynomial.legendre.leggauss(m); lo, hi = np.log(1e-4 / k), np.log(60. / k); l = (g + 1) / 2 * (hi - lo) + lo; U = np.exp(l); W1 = U * w / 2 * (hi - lo)
    u = np.stack([z.ravel() for z in np.meshgrid(U, U, U, indexing='ij')], 1); W = np.einsum('i,j,k->ijk', W1, W1, W1).ravel(); D = np.array([[-1., 1, 0], [0, -1, 1]]); K = k * D.T @ D
    M = K[None] + np.eye(3)[None] / u[:, :, None]; tau = np.linalg.inv(M); P = []
    scale = (.05 / k, .3 / k, 1.5 / k, 6. / k)
    for t in scale:                                                             # u = exp(-sum u/t) x polynomial in the rooms
        for p in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2)):
            v = u / t; E = np.exp(-v.sum(1)); f = [v[:, i]**p[i] for i in range(3)]; d1 = [p[i] * v[:, i]**max(p[i] - 1, 0) for i in range(3)]; d2 = [p[i] * (p[i] - 1) * v[:, i]**max(p[i] - 2, 0) for i in range(3)]
            G = np.empty((len(u), 3)); H = np.empty((len(u), 3, 3)); pr = lambda q: q[0] * q[1] * q[2]
            for i in range(3):
                a = list(f); a[i] = d1[i] - f[i]; G[:, i] = E * pr(a) / t
                for j in range(3):
                    b = list(a)
                    if i == j: b[i] = d2[i] - 2 * d1[i] + f[i]
                    else: b[j] = d1[j] - f[j]
                    H[:, i, j] = E * pr(b) / t**2
            P.append((G, H))
    q = np.array([np.einsum('ijk,ik->ij', tau, G) for G, H in P]); C = np.linalg.cholesky(tau); sw = np.sqrt(W)
    HH = []
    for (G, H), qf in zip(P, q):                                                # d_l q = tau (d_l grad u - (d_l M) q), d_l M = -e_l e_l'/u_l^2; D = grad q tau, ||H||^2 = |M^(1/2) D M^(1/2)|^2 = |L^-1 D L^-T|^2 with tau = L L'
        B = H.copy(); idx = np.arange(3); B[:, idx, idx] += qf / u**2; Lt = np.swapaxes(C, 1, 2); HH.append((Lt @ B @ C).reshape(len(u), 9) * sw[:, None])      # D = tau B tau
    HH = np.array(HH).reshape(len(P), -1); p = (q / u[None] * sw[None, :, None]); near = np.argmin(u, 1)[:, None] == np.arange(3)[None]
    def top(X): A, Bm = X @ X.T, HH @ HH.T; s = 1 / np.sqrt(np.diag(Bm)); A, Bm = s[:, None] * A * s, s[:, None] * Bm * s; e, V = np.linalg.eigh(Bm); i = e > 1e-9 * e[-1]; V = V[:, i] / np.sqrt(e[i]); return np.linalg.eigvalsh(V.T @ A @ V)[-1]
    n, R = 3, 2; print('three levels, %d nodes per room, %d functions: all limits %.2f | nearest only %.2f (proved 12) | farther ones %.2f | proved in total %d' % (m, len(P), top(p.reshape(len(P), -1)), top((p * near).reshape(len(P), -1)), top((p * ~near).reshape(len(P), -1)), 12 * n + (n - 1) * (8 * n + 80 + 40 * (n + 1) * R)), flush=True)
if __name__ == '__main__':
    for n, extra in ((2, 0), (3, 0), (3, 2), (5, 1), (8, 0)): points(n, extra)
    for m in (26, 34): store(m=m)
