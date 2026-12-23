"""Check of theory/05_joint_exchanges.md, Proposition 1 (sharp corner): three units, one binding line, low temperature.

Coordinates at the optimum: g = output of unit 3 (reduced cost r), s = slack of the line (shadow price m); law exp(-r g - m s) on g, s >= 0.
Pair exchanges: (0, 1) units 1-2; (1, a) units 3-1; (1, -b) units 3-2 (a, b: differences of the line loadings). Joint exchange: (1, 0), units 3, 1, 2
with the line flow held. On a lattice with a, b integers all of them are lattice directions, so the spectral gaps are exact (Lanczos, no sampling).
Prints 1/gap in draws (moves chosen uniformly). Run: env/venv/bin/python theory/scripts/check_corner.py   (seconds)"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def relax(r, m, dirs):
    G, S = int(14 / r), int(14 / m)
    gi, si = np.divmod(np.arange(G * S), S)
    w = np.exp(-(r * gi + m * si)); w /= w.sum(); h = np.sqrt(w)
    lines = []                                                  # one projection per direction: E( . | line)
    for dg, ds in dirs:
        key = np.unique(gi if dg == 0 else si - ds * gi, return_inverse=True)[1]
        lines.append((key, np.bincount(key, w)))
    project = lambda f, key, tot: (np.bincount(key, w * f) / tot)[key]
    def apply(v):                                               # the mean of the projections, symmetrised, constants removed
        v = np.ravel(v); f = v / h
        return h * sum(project(f, *l) for l in lines) / len(lines) - h * (h @ v)
    e = eigsh(LinearOperator((G * S, G * S), matvec=apply, dtype=float), k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0]
    f = gi - w @ gi; var = w @ f**2
    cut = var / (sum(var - w @ project(f, *l) ** 2 for l in lines) / len(lines))      # 1 / (Rayleigh quotient of the output g)
    return 1 / (1 - e), cut


print("price step / reduced cost | pairs: 1/gap   Rayleigh bound   Prop. 1 | pairs + joint exchange | the two tableau directions", flush=True)
for r, m, a, b in ((.2, .1, 2, 3), (.1, .1, 2, 3), (.05, .1, 2, 3), (.025, .1, 2, 3), (.0125, .1, 2, 3)):
    ga, gb = r + m * a, abs(r - m * b)
    pairs, cut = relax(r, m, [(0, 1), (1, a), (1, -b)])
    both = relax(r, m, [(0, 1), (1, a), (1, -b), (1, 0)])[0]
    tableau = relax(r, m, [(0, 1), (1, 0)])[0]
    prop = 3 / (r**2 * (1 / ga**2 + 1 / gb**2))
    print(f"     {ga / r:5.1f}, {gb / r:5.1f}         | {pairs:13.2f} {cut:16.2f} {prop:9.2f} | {both:22.2f} | {tableau:10.2f}", flush=True)
    assert pairs >= cut * (1 - 1e-4) and cut >= prop * 0.9
