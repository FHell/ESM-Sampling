"""31 §31.30, Prop. 82: walls y = 0 and y + e x = 0, metric M = k dx^2 + dy^2/y + (dy + e dx)^2/(y + e x), flat law. (1) the pointwise facts of the proof at random states and matrices H;
(2) the integral estimates over a set of trial functions u (Gauss quadrature, x > 0 and x < 0), largest ratios by an eigenvalue problem: each must stay below the proved constant.
Usage: check_two_walls.py [slope ...]"""
import numpy as np, scipy.linalg as sl, sys
rng = np.random.default_rng(0)
def points(n=200000):
    e, k = np.exp(rng.uniform(-9, 1, n)), np.exp(rng.uniform(-6, 6, n)); x, y = np.exp(rng.uniform(-14, 6, n)), np.exp(rng.uniform(-20, 4, n)); ub = y + e * x
    M = np.zeros((n, 2, 2)); M[:, 0, 0] = k + e**2 / ub; M[:, 1, 1] = 1 / y + 1 / ub; M[:, 0, 1] = M[:, 1, 0] = e / ub; det = k / y + k / ub + e**2 / ub / y; txx, tyy, txy = M[:, 1, 1] / det, M[:, 0, 0] / det, -M[:, 0, 1] / det
    T = e**2 / k / ub; print('tau_xx k (1 + e^2/(k (u_b + y))) - 1: %.1e' % abs(txx * k * (1 + e**2 / k / (ub + y)) - 1).max()); print('(i) nearer wall, tau_yy M_yy <= 2: largest %.3f' % (tyy * M[:, 1, 1]).max())
    tbb = tyy + 2 * e * txy + e**2 * txx; print('(ii) farther wall, tau_bb M_xx / e^2 <= 1 + k u_b/e^2: largest ratio %.3f' % (tbb * M[:, 0, 0] / e**2 / (1 + k * ub / e**2)).max())
    a, b = txx - txx / 4, tyy - txx * k * y / 4; print('(iii) tau - (k tau_xx / 4) diag(1/k, y) >= 0: smallest diagonal ratio %.3f, smallest det / product %.3f' % (min((a / txx).min(), (b / tyy).min()), ((a * b - txy**2) / (txx * tyy)).min()))
    out = ub >= e**2 / k; print('(iv) where u_b >= e^2/k: (e^2/u_b^2) (x^2 + 4 y/k) <= 5: largest %.3f' % ((e**2 / ub**2 * (x**2 + 4 * y / k))[out].max()))
def integrals(e, k=1.):
    c = e**2 / k; m = 60; g, w = np.polynomial.legendre.leggauss(m); R = {}
    S = [c / e * 10.**j for j in np.arange(-1, 1 + np.log10(max(1, 3 * e / c)) + .1, 1.)]                       # scales of x around the corner scale e/k up to 3
    lx = (g + 1) / 2 * (np.log(60 * S[-1]) - np.log(1e-5 * S[0])) + np.log(1e-5 * S[0]); X = np.exp(lx); WX = X * w / 2 * (np.log(60 * S[-1]) - np.log(1e-5 * S[0]))
    h0, h1 = 1e-6 * c, 60 * max(c, (S[-1])**2 * k); ly = (g + 1) / 2 * np.log(h1 / h0) + np.log(h0); Y = np.exp(ly); WY = Y * w / 2 * np.log(h1 / h0)
    x, y = [z.ravel() for z in np.meshgrid(X, Y, indexing='ij')]; W = np.outer(WX, WY).ravel(); x = np.r_[x, -x]; d = np.r_[y, y]; y = np.where(x > 0, d, d - e * x); W = np.r_[W, W]; ua, ub = y, y + e * x                   # d = nearer room
    P = []                                                                                                          # u = F(x/s) G(room/t): F = exp(-z^2/2) (1, z), G = exp(-r/t) for the rooms of both walls
    for s in S:
        for t in sorted({s * e, s * s * k}):
            for i in (0, 1):
                for r_, rx in ((ua, 0.), (ub, e)):
                    z = x / s; E = np.exp(-z * z / 2); F, F1, F2 = (E, -z * E, (z * z - 1) * E) if i == 0 else (z * E, (1 - z * z) * E, (z**3 - 3 * z) * E); G = np.exp(-r_ / t); F1, F2 = F1 / s, F2 / s**2; G1, G2 = -G / t, G / t**2
                    P.append((F1 * G + F * G1 * rx, F * G1, F2 * G + 2 * F1 * G1 * rx + F * G2 * rx**2, F1 * G1 + F * G2 * rx, F * G2))
    ux, uy, uxx, uxy, uyy = [np.array([p[j] for p in P]) for j in range(5)]
    Mxx, Myy, Mxy = k + e**2 / ub, 1 / ua + 1 / ub, e / ub; det = k / ua + k / ub + e**2 / ub / ua; t = np.array([[Myy, -Mxy], [-Mxy, Mxx]]) / det; M = np.array([[Mxx, Mxy], [Mxy, Myy]])
    qx, qy = t[0, 0] * ux + t[0, 1] * uy, t[1, 0] * ux + t[1, 1] * uy
    zero = 0 * ua; dM = np.array([[[-e**3 / ub**2, -e**2 / ub**2], [-e**2 / ub**2, -e / ub**2]], [[-e**2 / ub**2, -e / ub**2], [-e / ub**2, -1 / ua**2 - 1 / ub**2]]])                                          # dM[i,j,l] = d_l M_ij
    dq = [[None] * 2 for _ in range(2)]; H2 = [[uxx, uxy], [uxy, uyy]]; q = [qx, qy]
    for l in range(2):
        b = [H2[i][l] - dM[i, 0, l] * qx - dM[i, 1, l] * qy for i in range(2)]                                        # d_l q = tau (d_l grad u - (d_l M) q)
        for i in range(2): dq[i][l] = t[i, 0] * b[0] + t[i, 1] * b[1]
    tr = [(1., 0, 0, 0, 0)]
    def gram(f, wt, side): v = f * np.sqrt(np.maximum(wt, 0) * W * side); return v @ v.T
    def hs(side): v = [[dq[i][j] * np.sqrt(W * side) for j in range(2)] for i in range(2)]; return v[0][0] @ v[0][0].T + v[1][1] @ v[1][1].T + v[0][1] @ v[1][0].T + v[1][0] @ v[0][1].T            # ||H||^2 = tr (grad q)^2
    r = (x > 0) * 1.; H = hs(r); Hall = hs(1 + 0 * r); far = ub >= e**2 / k
    def top(A, B): s = 1 / np.sqrt(np.diag(B)); A, B = s[:, None] * A * s, s[:, None] * B * s; w_, V = np.linalg.eigh(B); i = w_ > 1e-9 * w_[-1]; V = V[:, i] / np.sqrt(w_[i]); return np.linalg.eigvalsh(V.T @ A @ V)[-1]
    fb = qy + e * qx; pa, pb = gram(qy, 1 / ua**2, r), gram(fb, 1 / ub**2, r)
    print('slope %g, %d functions: nearer wall %.2f (8) | farther wall at u_b < e^2/k %.2f (8) | q_x^2 k/(k x^2 + 4 y) %.2f (16) | farther wall, rest %.2f (176) | both walls, both sides %.2f' % (e, len(P), top(pa, H), top(gram(fb, 1 / ub**2, ~far), Hall), top(gram(qx, k / (k * x**2 + 4 * np.maximum(y, 0)), r) * k, H), top(gram(fb, 1 / ub**2, r * far), H), top(gram(qy, 1 / ua**2, 1.) + gram(fb, 1 / ub**2, 1.), Hall)), flush=True)
if __name__ == '__main__':
    points()
    for e in [float(v) for v in sys.argv[1:]] or [1., .1, .01, .001]: integrals(e)
