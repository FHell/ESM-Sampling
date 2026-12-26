"""theory/31 par. 31.21: conjugate gradients whose product U = A f + a0 is carried along drift from the f they return. One heavy limit with large terms. Printed for a good preconditioner: the energy D = sum g^2 (U carried - U from f)^2,
the error's true energy, the solver's own measure from f, the log factor of the accept test and sqrt(k D), with and without going on from f; and the same measure with a preconditioner that is wrong in one direction.
  python -I theory/scripts/check_drift.py"""
import numpy as np
rng = np.random.default_rng(3); n, m, k, al = 60, 400, 38.0, .85; kap = (1 + al) / (1 - al); c = 1 + 1 / kap; tol = .03
def setup(room):
    A = rng.normal(size=(m, n)) * (rng.random((m, n)) < .1); A[0] = 0; A[0, :9] = [1, -1, .9, 1.04, -.97, 1, .5, -.4, 1]; x = rng.normal(size=n) * 3e5; u = 10 ** rng.uniform(0, 4, m); u[0] = room; a0 = u - A @ x; t = np.maximum(1 + rng.normal(size=m) / k**.5, .3); r = k * t / u; return A, x, u, a0, t, r
def run(room, wrong=0, again=0, starts_most=5, most=300):   # again: the drift energy allowed, in units of tol^2 (0: never on from f)
    A, x, u, a0, t, r = setup(room); g = r / k**.5; s = k**.5 * t + kap**.5 * rng.normal(size=m); M = (A * (g**2)[:, None]).T @ A; q = 1 / np.sqrt(np.diag(M)); w, V = np.linalg.eigh(M * q * q[:, None]); d = 10 ** rng.uniform(-.7, .7, n)
    e = 1 / np.maximum(w, 1e-15 * w[-1]) * d; e[0] *= 10.0 ** wrong; P = lambda R: q * (V @ (e * (V.T @ (q * R)))); up = lambda f: A @ f + 2 * a0; res = lambda U: A.T @ (g * (2 * k**.5 + 2 * s / kap - c * g * U))
    f = 2 * (x + rng.normal(size=n) * 1e5); U = up(f); R = res(U); p = 0; rz = 0; gains = []; starts = 0
    for i in range(most):
        z = P(R); new = z @ R / c; b = new / rz if rz else 0; rz = new; p = z + b * p; d_ = A @ p; al_ = rz / (g**2 * d_**2).sum(); gains.append(al_ * rz); f = f + al_ * p; U = U + al_ * d_; R = res(U)
        if len(gains) > 3 and sum(gains[-3:]) < tol**2:
            D = (g**2 * (U - up(f))**2).sum()
            if again and c * D > again * tol**2 and starts < starts_most: starts += 1; U = up(f); R = res(U); rz = 0; gains = []; continue
            break
    Uf = np.array([float(np.dot(A[i].astype(np.longdouble), f.astype(np.longdouble)) + 2 * np.longdouble(a0[i])) for i in range(m)]); D = (g**2 * (U - Uf)**2).sum(); R = res(Uf); dl = A @ (f - 2 * x); err = q * (V @ (V.T @ (q * R) / np.maximum(w, 1e-15 * w[-1]))) @ R / c**2
    return i + 1, D, err, P(R) @ R / c, (dl * g * (2 * k**.5 + 2 * s / kap - c * g * Uf)).sum() / 2, starts
for name, kw in (("carried", {}), ("on from f if c D > 10 tol^2", dict(again=10)), ("on from f if c D > tol^2", dict(again=1)), ("carried, preconditioner wrong by 1e4 in one direction", dict(wrong=4))):
    for room in (1e-3, 1e-6, 1e-8, 1e-9):
        z = np.array([run(room, **kw) for _ in range(60)]); a = np.abs(z); print(f"{name:55s} room {room:.0e}: iterations {np.median(z[:,0]):4.0f}, starts anew {z[:,5].mean():.1f} | medians: D {np.median(a[:,1]):.1e}, true error {np.median(a[:,2]):.1e}, own measure from f {np.median(a[:,3]):.1e}, |log factor| {np.median(a[:,4]):.2g} (90 % {np.quantile(a[:,4],.9):.2g}), sqrt(k D) {np.sqrt(k*np.median(a[:,1])):.2g}")
