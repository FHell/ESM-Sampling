"""Checks for theory/12_sparsity.md: a capacity that limits every time step (small, fixed seed, exact draws, no chains).

One unit, dispatch 0 <= g_t <= min(K, D_t), gain lam per MW over its partner (which covers p_t = D_t - g_t), capital cost a per MW:
density exp(-a K + lam sum_t g_t). Given K the steps are independent, so the law of K is explicit (quadrature) and g can be
drawn exactly.
1. One capacity: Var K; E Var(K | dispatch) = 1/a^2, whose ratio is what alternating draws need; c(K) = Var K / E room^2,
   room^2 = 1 / sum_t 1/(u_t^2 + v_t^2), the room when the dispatch follows with the best weights.
2. Two equal units: room of the contrast K1 - K2 with both capacities eliminated jointly, and one at a time.
"""
from multiprocessing import Pool
import numpy as np
rng = np.random.default_rng(1)
D, lam = 1e4, 0.1                     # MW; 1/MW (beta * 24 h * 20 EUR/MWh = 0.1)


def texp(hi, n=None):                 # exact draw of g on [0, hi] with density exp(lam g)
    q = rng.random(np.shape(hi)); return hi + np.log(q + (1 - q) * np.exp(-lam * hi)) / lam


def one(load, a, draws=2000):
    lo, hi = 0.0, 1.5 * D             # find the mode, then a fine grid around it
    for _ in range(4):
        K = np.linspace(lo, hi, 6001)[1:]
        m = np.minimum(K[:, None], load)
        L = -a * K + (lam * m + np.log1p(-np.exp(-lam * m))).sum(1)
        L -= L.max(); ok = K[L > -40]; d = K[1] - K[0]; lo, hi = max(ok[0] - d, 0), ok[-1] + d
    w = np.exp(L); w /= w.sum(); mean = w @ K; var = w @ (K - mean)**2
    Ks = np.interp(rng.random(draws), np.cumsum(w), K)
    g = texp(np.minimum(Ks[:, None], load[None]))
    u2, p2, g2 = (Ks[:, None] - g)**2, (load - g)**2, g**2
    follow = 1 / (1 / (u2 + 1 / (1 / p2 + 1 / g2))).sum(1)
    held = 1 / (1 / u2).sum(1)
    return mean, var, var * a * a, var / held.mean(), var / follow.mean()


def case(arg):
    name, T, np_ = arg
    load = D * (np.arange(T) + .5) / T if name == "uniform" else np.full(T, D)
    m, v, alt, ch, cf = one(load, lam * np_)
    return f"{name:>8} {T:5d} {np_:7.1f} | {m:7.0f} {v**.5:7.2f} {1/(lam*np_):7.2f} | {alt:12.0f} | {ch:9.0f} | {cf:8.2f}"


def two(arg):
    """two equal units: sum S and contrast C on a grid, then s = g1 + g2 on a fine grid of its depth x below the top, then g1"""
    T, nS, nC, nx, draws = arg
    load = D * (np.arange(T) + .5) / T; a = lam * (T / 2 + .3)
    S = D / 2 + np.linspace(-8, 8, nS) * (D / lam / T)**.5; r = min(.99, 8 / T**.5); C = np.linspace(-r, r, nC)
    x = np.concatenate([[0], np.geomspace(1e-3, 40, nx)]) / lam; e = np.exp(-lam * x)
    def cum(s, c, ld):                # cumulative weight over the depth x; the leading axes are those of c and ld
        K1, K2 = s * (1 + c) / 2, s * (1 - c) / 2; y = np.minimum(ld, s) - x
        f = np.clip(np.minimum(K1, y) - np.maximum(0, y - K2), 0, None) * e * (y > 0)
        return np.concatenate([np.zeros(f.shape[:-1] + (1,)), np.cumsum((f[..., 1:] + f[..., :-1]) / 2 * np.diff(x), -1)], -1)
    L = np.zeros((nS, nC))
    for i, s in enumerate(S):
        L[i] = -a * s + np.log(s) + lam * np.minimum(load, s).sum()
        for ld in np.array_split(load, max(1, T // 25)):
            L[i] += np.log(cum(s, C[None, :, None], ld[:, None, None])[..., -1]).sum(0)
    w = np.exp(L - L.max()); w /= w.sum(); con = S[:, None] * C
    var = (w * con**2).sum() - (w * con).sum()**2
    rng = np.random.default_rng(T); joint, single = [], []
    for q in rng.choice(w.size, draws, p=w.ravel()):
        s, c = S[q // nC], C[q % nC]; K1, K2 = s * (1 + c) / 2, s * (1 - c) / 2
        F = cum(s, c, load[:, None]); z = rng.random(T) * F[:, -1]
        tot = np.minimum(load, s) - np.array([np.interp(z[t], F[t], x) for t in range(T)])
        lo, hi = np.maximum(0, tot - K2), np.minimum(K1, tot); g1 = lo + rng.random(T) * (hi - lo); g2 = tot - g1
        a1, a2, c1, c2, p = (1 / np.maximum(z, 1e-9)**2 for z in (K1 - g1, K2 - g2, g1, g2, load - tot))
        m1, m2 = a1 + c1, a2 + c2; det = m1 * m2 + p * (m1 + m2)     # dispatch eliminated step by step, without cancellation
        H = np.array([[(a1 * (c1 * m2 + p * (c1 + m2)) / det).sum(), (a1 * a2 * p / det).sum()],
                      [0, (a2 * (c2 * m1 + p * (c2 + m1)) / det).sum()]]); H[1, 0] = H[0, 1]
        f = np.array([1., -1]); joint.append(f @ np.linalg.solve(H, f)); single.append(1 / H[0, 0] + 1 / H[1, 1])
    j, o = np.mean(joint), np.mean(single)
    return (f"  T {T:4d}, grid {nS}x{nC}x{nx}: sd {var**.5:6.0f} | room, both followed {j**.5:6.0f}, c {var/j:6.2f}"
            f" | one at a time {o**.5:6.1f}, c {var/o:8.1f}")


def run(job): return globals()[job[0]](job[1])


if __name__ == "__main__":
    ones = [("uniform", T, T / 2 + .3) for T in (50, 200, 365, 800, 3200)] + [("uniform", T, 3.3) for T in (50, 365, 3200)]
    ones += [("flat", T, T / 2 + .3) for T in (50, 365, 3200)] + [("flat", T, 3.3) for T in (50, 365, 3200)]
    twos = [(50, 81, 61, 150, 300), (200, 81, 61, 150, 300), (200, 161, 121, 300, 300), (800, 81, 61, 150, 300)]
    with Pool(4) as pool:
        out = pool.map(run, [("two", t) for t in twos[::-1]] + [("case", o) for o in ones], chunksize=1)
    print("1. one capacity; n_p = a/lam pressed steps; alternating: Var K / E Var(K | dispatch)")
    print("    load     T     n_p |  mean K    sd K sd|disp | alternating  |  c, held  | c, following")
    print("\n".join(out[len(twos):])); print("2. two equal units, uniform load, the contrast K1 - K2"); print("\n".join(out[:len(twos)][::-1]))
