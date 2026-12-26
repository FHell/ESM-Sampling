"""theory/31 par. 31.20: digits of the correction of Lemma 55 when two capped limits have the same dispatch coordinates (two branches of a dump) and three stores enter both. F = Fc + J'M^-1 J in doubles, with the smallest second pivot
of M at 1e-14 as in `small_factor!`, against exact fractions. Printed: the values of F^ against F (all 1 if right), and the same if the limits enter as one limit and a difference that no dispatch sees.
  python -I theory/scripts/check_correction_digits.py"""
import numpy as np
from fractions import Fraction as Q
q = lambda M: [[Q(float(v)) for v in r] for r in np.atleast_2d(M)]; mul = lambda X, Y: [[sum(a * b for a, b in zip(r, c)) for c in zip(*Y)] for r in X]; tr = lambda X: [list(r) for r in zip(*X)]
A = np.array([[1., 1, 1, 1], [1, 1, 1, 1]]); g = np.array([[1., .97, .3], [1.04, 1.1, .31]]); 
def solve(H, C):
    M = [r[:] + c[:] for r, c in zip(H, C)]; n = len(H)
    for k in range(n):
        for i in range(n):
            if i != k: f = M[i][k] / M[k][k]; M[i] = [a - f * b for a, b in zip(M[i], M[k])]
    return [[v / M[i][i] for v in M[i][n:]] for i in range(n)]
def exact(W, h, soft):
    a, gg = q(A), q(g); H = mul(tr(a), a); H = [[W * v + (Q(h[i]) if i == j else 0) for j, v in enumerate(r)] for i, r in enumerate(H)]; C = [[W * v for v in r] for r in mul(tr(a), gg)]; X = solve(H, C); K = mul(tr(C), X)
    return [[W * v - K[i][j] + (Q(soft[i]) if i == j else 0) for j, v in enumerate(r)] for i, r in enumerate(mul(tr(gg), gg))]
def double(W, c, h, soft, turn):
    b, gg, D = A.copy(), g.copy(), np.full(2, 1 / (W - c)); T = np.array([[1, 0], [-1, 1.]]) if turn else np.eye(2)
    L = np.linalg.cholesky(np.diag(h) + c * b.T @ b); s = lambda r: np.linalg.solve(L.T, np.linalg.solve(L, r)); Gc = c * b.T @ gg; Y = -s(Gc); r1 = c**.5 * (b @ Y + gg); Fc = r1.T @ r1 + (h[:, None]**.5 * Y).T @ (h[:, None]**.5 * Y) + np.diag(soft)
    b2, g2 = T @ b, T @ gg; U = s(b2.T); M = T @ np.diag(D) @ T.T + b2 @ U; J = g2 - U.T @ Gc; M = (M + M.T) / 2; l = np.zeros((2, 2)); l[0, 0] = M[0, 0]**.5; l[1, 0] = M[1, 0] / l[0, 0]; p = M[1, 1] - l[1, 0]**2; l[1, 1] = max(p, 1e-14 * M[1, 1])**.5
    X = np.linalg.solve(l, J); return Fc + X.T @ X
def compare(F, Fh):      # eigenvalues of F^-1 Fh, by an exact elimination of F
    n = len(F); F = [r[:] for r in F]; K = q(Fh)
    for k in range(n):
        for i in range(k + 1, n):
            f = F[i][k] / F[k][k]; F[i] = [a - f * b for a, b in zip(F[i], F[k])]; K[i] = [a - f * b for a, b in zip(K[i], K[k])]
            for r in K: r[i] -= f * r[k]
    d = [float(F[k][k])**.5 for k in range(n)]; return np.linalg.eigvalsh([[float(K[i][j]) / d[i] / d[j] for j in range(n)] for i in range(n)])
for W, c, note in ((1e13, 1e5, "as in round 79"), (1e15, 1e5, ""), (1e17, 1e5, "heaviest room seen"), (1e17, 1e3, "deeper cap"), (1e19, 1e3, ""), (1e21, 1e3, "beyond")):
    h = np.array([3., 40, .5, 7]) * 1e2; soft = np.array([1e-5, 1e-3, 1e-1]); F = exact(Q(W), h, soft); a, b = (compare(F, double(W, c, h, soft, t)) for t in (False, True))
    print(f"W {W:.0e}, cap {c:.0e} (ratio {W/c:.0e}) {note:20s}: values " + " ".join("%.6g" % v for v in a) + "   | as sum and difference: " + " ".join("%.6g" % v for v in b))
