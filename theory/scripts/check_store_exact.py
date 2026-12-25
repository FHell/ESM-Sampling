"""theory/31 par. 31.18: check of Prop. 56 by a second route: a store with two levels, exact best constant c_p in Var h <= c_p E grad h' G_p^-1 grad h (sparse eigenvalue problem on a grid) beside 8 C.   python -W ignore check_store_exact.py   (2 s)"""
import sys, time, numpy as np; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); import check_store_martingale as M
import scipy.sparse as sp, scipy.sparse.linalg as sl
def exact2(E, c, rule, n):
    h = 1 / n; N = round(E * n); x = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(x, x, indexing="ij"); d = Y - X; ok = np.abs(d) < 1 - 1e-9; id_ = -np.ones((N, N), int); id_[ok] = np.arange(ok.sum()); m = ok.sum(); rho = np.exp(-c * d) * ok; rho /= rho.sum()
    # quadratic form: on each plaquette of 4 cells inside: gradient at its centre, G at the centre
    a = id_[:-1, :-1]; b = id_[1:, :-1]; cc = id_[:-1, 1:]; dd = id_[1:, 1:]; q = (a >= 0) & (b >= 0) & (cc >= 0) & (dd >= 0); xc = (x[:-1] + h / 2)[:, None] * np.ones(N - 1); yc = xc.T; D = (yc - xc)[q]; xc, yc = xc[q], yc[q]; w = np.exp(-c * D); w /= w.sum()
    ep, em = 1 - D, 1 + D; e2 = 1 / ep**2 + 1 / em**2; e = np.minimum(ep, em); lv = lambda u, first: {"0": 0.0, "1": 1.0}.get(rule, 1.0 if first else np.minimum(1, e**2 / u**2)) / u**2
    g1 = e2 + lv(xc, True) + lv(E - xc, True); g2 = e2 + lv(yc, False) + lv(E - yc, False); det = g1 * g2 - e2**2; I11, I22, I12 = g2 / det, g1 / det, e2 / det; k = len(D); r = np.arange(k); A, B, C_, D_ = a[q], b[q], cc[q], dd[q]
    gx = sp.csr_matrix((np.r_[-np.ones(k), np.ones(k), -np.ones(k), np.ones(k)] / 2 / h, (np.r_[r, r, r, r], np.r_[A, B, C_, D_])), (k, m)); gy = sp.csr_matrix((np.r_[-np.ones(k), -np.ones(k), np.ones(k), np.ones(k)] / 2 / h, (np.r_[r, r, r, r], np.r_[A, B, C_, D_])), (k, m))
    d1 = sp.diags(w * I11); d2 = sp.diags(w * I22); d3 = sp.diags(w * I12); K = gx.T @ d1 @ gx + gy.T @ d2 @ gy + gx.T @ d3 @ gy + gy.T @ d3 @ gx; p = np.zeros(m); np.add.at(p, np.r_[A, B, C_, D_], np.tile(w / 4, 4)); keep = p > 0; K = K[keep][:, keep]; p = p[keep]
    # checkerboard mode of the corner gradient: tiny extra stiffness of its own (raises K, so lowers c): keep it at 1e-3 of the local size
    e_ = sp.csr_matrix((np.r_[np.ones(k), -np.ones(k), -np.ones(k), np.ones(k)] / 2 / h, (np.r_[r, r, r, r], np.r_[A, B, C_, D_])), (k, m))[:, keep]; K = K + e_.T @ sp.diags(w * np.minimum(I11, I22) * 0.05) @ e_
    K = K.tocsc(); val = sl.eigsh(K + 1e-9 * sp.diags(p), k=2, M=sp.diags(p).tocsc(), sigma=0.0, which="LM", return_eigenvectors=False); return 1 / np.sort(val)[1]
if __name__ == "__main__":
    t0 = time.time()
    for E in (1.0, 2.0, 5.0):
        for c in (0.0, 1.0, 5.0):
            for r in ("own", "1"):
                ex = [exact2(E, c, r, n) for n in (20, 40)]; print("E %.0f price %.0f rule %-3s exact c_p (n = 20, 40): %.2f %.2f | 8 C = %.1f" % (E, c, r, *ex, 8 * M.constant(E, np.array([c]), r, 20)))
    print("%.0f s" % (time.time() - t0))
