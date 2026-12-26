"""theory/31 par. 31.28, Prop. 78, on polygons {u_b >= 0}: M = sum_b th_b n_b n_b', th_b = 1 / (mean u_b x u_b), tau = 1/M, xi_a = tau n_a / tau_aa, r_b = tau_ab / (tau_aa u_b),
tau^a the inverse with u_a held. (1) law exp(-c x): E sum_{b != a} (th_b tau^a_bb - lambda_b u_b) r_b = 0 for every a. (2) trace formula E Y^2 = E sum_bb' r_b r_b' th_b th_b' (tau^a_bb')^2
+ 3 E sum_b r_b^2 for Y = div xi - c xi + 3 sum_b r_b, on the law exp(-c x) prod_b u_b^3 (no wall terms, finite; with a smaller power the own term 1 / u_a^2 is not integrable); and the first sum <= sum_b r_b^2 th_b tau^a_bb.
python -I theory/scripts/check_score.py [Gauss points per direction]        seconds"""
import sys
import numpy as np
K_ = int(sys.argv[1]) if len(sys.argv) > 1 else 64; rng = np.random.default_rng(2); y, w = np.polynomial.legendre.leggauss(K_); y = (y + 1) / 2; gx, gw = y * y * (3 - 2 * y), w / 2 * 6 * y * (1 - y)        # crowded at both ends
S, R = np.meshgrid(gx, gx, indexing="ij"); W2 = np.outer(gw, gw) * S
def fields(u, ub, n, a):
    th = 1 / (ub * u); tau = np.linalg.inv(np.einsum("kb,bi,bj->kij", th, n, n)); T = np.einsum("bi,kij,cj->kbc", n, tau, n); d = T[:, a, a]
    Ta = T - T[:, :, a, None] * T[:, a, None, :] / d[:, None, None]; return np.einsum("kij,j->ki", tau, n[a]) / d[:, None], T[:, a] / (d[:, None] * u), th, Ta
e1, e2, sq = [], [], []
for _ in range(60):
    m = rng.integers(4, 8); ang = np.sort(rng.uniform(0, 2 * np.pi, m)); n = np.c_[np.cos(ang), np.sin(ang)] * rng.lognormal(0, 0.7, m)[:, None]; g = rng.lognormal(0, 0.7, m); c = rng.normal(size=2)
    if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() > 0.9 * np.pi: continue
    V = [np.linalg.solve(n[[a, b]], -g[[a, b]]) for a in range(m) for b in range(a) if abs(np.linalg.det(n[[a, b]])) > 1e-9]; V = np.array([x for x in V if (n @ x + g > -1e-9).all()])
    o = V.mean(0); V = V[np.argsort(np.arctan2(*(V - o).T[::-1]))]; X, W = [], []
    for i in range(len(V)):
        p, q = V[i] - o, V[(i + 1) % len(V)] - o; X.append((o + S[..., None] * ((1 - R)[..., None] * p + R[..., None] * q)).reshape(-1, 2)); W.append((W2 * abs(p[0] * q[1] - p[1] * q[0])).ravel())
    X = np.concatenate(X); W = np.concatenate(W) * np.exp(-(X - o) @ c); Z = W.sum(); W /= Z; u = X @ n.T + g; ub = W @ u; w3 = W * np.prod(u / ub, axis=1)**3; w3 /= w3.sum(); ub3 = w3 @ u
    for i in range(len(V)):
        p, q = V[i], V[(i + 1) % len(V)]; a = np.argmin(np.abs(n @ p + g) + np.abs(n @ q + g)); lam = (gw * np.exp(-(p + gx[:, None] * (q - p) - o) @ c)).sum() * np.linalg.norm(q - p) / np.linalg.norm(n[a]) / Z
        xi, r, th, Ta = fields(u, ub, n, a); push = np.einsum("kb,kbb->k", r * th, Ta); e1.append(abs(W @ (push - xi @ c) + lam) / (W @ np.abs(push) + lam))
        xi, r, th, Ta = fields(u, ub3, n, a); Y = np.einsum("kb,kbb->k", r * th, Ta) - xi @ c + 3 * r.sum(1); tr = w3 @ np.einsum("kb,kbc,kc->k", r * th, Ta**2, r * th); rhs = tr + 3 * (w3 @ (r**2).sum(1))
        e2.append(abs(w3 @ Y**2 / rhs - 1)); sq.append(tr / (w3 @ np.einsum("kb,kbb->k", r**2 * th, Ta)))
print("%d limits: (1) mean of pushes minus prices against its parts, largest %.1e | (2) trace formula, relative: median %.1e, largest %.1e; trace / its bound: %.2f to %.2f" % (len(e1), max(e1), np.median(e2), max(e2), min(sq), max(sq)))
