"""28 §28.7, Lemma 86: a coarse space that contains another one, projected, gives eigenvalues inside those of the smaller one; added, it need not. Random block systems with a few common stiff rows, one vector per block against one for all.
Usage: check_nested.py   (1 s)"""
import numpy as np
rng = np.random.default_rng(1); w = np.zeros(2); up = 0.
def ends(S, B, Z, way):
    Q = Z @ np.linalg.inv(Z.T @ S @ Z) @ Z.T; n = len(S); L = np.linalg.cholesky(S); P = B + Q if way == 'added' else Q + (np.eye(n) - Q @ S) @ B @ (np.eye(n) - S @ Q); e = np.linalg.eigvalsh(L.T @ P @ L); return e[0], e[-1]
for i in range(300):
    J = int(rng.integers(3, 9)); m = 6; n = J * m; A = rng.normal(size=(n, n)) * np.exp(rng.uniform(-3, 3, (n, 1))); C = rng.normal(size=(2, n)) * np.exp(rng.uniform(0, 4)); S = A.T @ A + C.T @ C; B = np.zeros((n, n)); v = rng.uniform(.1, 1, n); Z = np.zeros((n, J))
    for j in range(J): s = slice(j * m, j * m + m); B[s, s] = np.linalg.inv(S[s, s]); Z[s, j] = v[s]
    one = (v * np.repeat(rng.uniform(.2, 1, J), m))[:, None]                                       # another scale per block: still in the span of Z
    a, b = ends(S, B, Z, 'projected'), ends(S, B, one, 'projected'); w = np.maximum(w, [a[1] / b[1], b[0] / a[0]]); up = max(up, ends(S, B, Z, 'added')[1] / ends(S, B, one, 'added')[1])
print('projected: largest(per block) / largest(one) at most %.4f, smallest(one) / smallest(per block) at most %.4f (both must be <= 1); added: largest(per block) / largest(one) up to %.3f' % (*w, up))
