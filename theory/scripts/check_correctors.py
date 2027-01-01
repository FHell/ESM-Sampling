# theory/43 §43.5 (k): short steps on the way to the centre; more solves with the same matrix (Gondzio's correctors of centrality, 1996), on the linear program of check_next_draw.py.
# Counted until the centre at n/beta = 0.015 % of the cost, from nothing, straight: matrices, solves, steps shorter than 0.15.   python3 -I theory/scripts/check_correctors.py R T   (4 8: 10 s)
import os; [os.environ.setdefault(k, "3") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")]
import sys, pathlib, time
import numpy as np
src = (pathlib.Path(__file__).parent / "check_next_draw.py").read_text(); exec(src[:src.index("def centres(")])
def go(c, start, mu, ncor=0, frac=0.995, lo=0.1, hi=10.0, wide=0.3, cut=3, most_its=400):
    x, y, s, z = (a.copy() for a in start); its = solves = short = 0; track = []
    while its < most_its:
        rd, rp, rg = c - A.T @ y - G.T @ z, b - A @ x, s - G @ x; comp = s @ z / m
        if max(abs(rd).max(), abs(rp).max(), abs(rg).max()) < 1e-7 and np.linalg.norm(s * z / mu - 1) < 1e-2: return its, solves, short, c @ x, track
        M = kkt(z / s); Mi = np.linalg.inv(M); its += 1
        def solve(w, rd, rp):
            nonlocal solves
            solves += 1; q = np.concatenate([G.T @ w - rd, rp]); d = Mi @ q; d += Mi @ (q - M @ d); d += Mi @ (q - M @ d); return d
        def step(t):                        # t: wanted products, one per limit (corrections already taken off)
            w = (t - s * z) / s + z / s * rg; d = solve(w, rd, rp); ds = G @ d[:n] - rg; return [d[:n], -d[n:], ds, (t - s * z - z * ds) / s]
        most = lambda a, da: min(1.0, float(np.min(np.where(da < 0, -a / np.where(da < 0, da, -1), np.inf))))
        t = mu
        d = step(np.full(m, 0.0 if comp > 1.5 * mu else mu))
        if comp > 1.5 * mu:
            ap, ad = most(s, d[2]), most(z, d[3]); aff = (s + ap * d[2]) @ (z + ad * d[3]) / m; t = max(mu, comp * np.clip((aff / comp) ** cut, 1e-3, 1)); d = step(t - d[2] * d[3])
        ap, ad = most(s, d[2]), most(z, d[3])
        for _ in range(ncor):
            if min(ap, ad) > 0.9: break
            bp, bd = min(1, ap + wide), min(1, ad + wide); v = (s + bp * d[2]) * (z + bd * d[3]); want = np.clip(v, lo * t, hi * t) - v; want = np.maximum(want, -hi * t)
            w = want / s; e = solve(w, np.zeros(n), np.zeros(ne)); es = G @ e[:n]; f = [d[0] + e[:n], d[1] - e[n:], d[2] + es, d[3] + (want - z * es) / s]
            fp, fd = most(s, f[2]), most(z, f[3])
            if fp + fd < ap + ad + 0.1 * wide: break
            d, ap, ad = f, fp, fd
        ap, ad = min(1, frac * ap), min(1, frac * ad); short += min(ap, ad) < 0.15; track.append((round(ap, 2), round(ad, 2)))
        x += ap * d[0]; s += ap * d[2]; y += ad * d[1]; z += ad * d[3]
    return its, solves, short, c @ x, track
if __name__ == "__main__":
    t0 = time.time(); cap = c[ny:].copy(); cs = []
    for k in range(3): e = c.copy(); e[ny:] *= 1 + 0.15 * np.clip(rng.standard_normal(nK), -2.5, 2.5); cs.append(e)
    best = [go(e, nothing(e), 1e-6)[3] for e in cs]; print(f"{n} variables, {m} limits; three draws: matrices / solves / steps below 0.15")
    for name, kw in (("as built", {}), ("one corrector", dict(ncor=1)), ("two", dict(ncor=2)), ("three", dict(ncor=3)), ("five", dict(ncor=5)), ("two, wider 0.5", dict(ncor=2, wide=0.5)), ("step 0.9 of the way", dict(frac=0.9)), ("two, 0.95 of the way", dict(ncor=2, frac=0.95)), ("target by the square", dict(cut=2))):
        r = [go(e, nothing(e), 0.00015 * q / m, **kw) for e, q in zip(cs, best)]; print(f"   {name:24s}", "   ".join(f"{a[0]:4d} /{a[1]:4d} /{a[2]:3d}" for a in r), f"   cost apart by {max(abs(a[3]/b0[3]-1) for a, b0 in zip(r, r0 if name != 'as built' else r)):.0e}", flush=True)
        if name == "as built": r0 = r
    print(f"{time.time()-t0:.0f} s")
