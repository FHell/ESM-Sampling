"""Memory of a store (theory/24): how strongly do the levels at t - L and t + L, both fixed, move the mean level at t? alpha_L = largest derivative, over all pairs of ends and all t.
Theorem 21 needs 2 alpha_L < 1. Exact recursion on a grid of levels, one store: level 0..E (in steps of full power), change per step |d| <= 1, density exp(-price_t d) with a price per full step.
  python -I theory/scripts/check_memory.py      60 s
"""
import numpy as np

def kernel(p, E, n):
    e = (np.arange(n) + .5) * E / n; d = e[None] - e[:, None]; h = E / n
    return np.where(np.abs(d) <= 1 + 1e-9, np.exp(-p * d - abs(p)), 0.)           # from the row level to the column level
def alpha(prices, E, L, n=160):
    T = len(prices); e = (np.arange(n) + .5) * E / n; Ks = {p: kernel(p, E, n) for p in set(prices)}; best = 0.; typical = []
    starts = range(T) if len(set(prices)) > 1 else [0]
    for s in starts:
        def run(a):
            M = np.eye(n)
            for i in range(L): M = M @ Ks[prices[(a + i) % T]]; M /= M.max()          # by ONE number: a factor per row would change the law of the middle level
            return M
        A, B = run(s), run(s + L); m = np.zeros((n, n)); Z = A @ B; ok = Z > 1e-280; num = (A * e) @ B; m[ok] = num[ok] / Z[ok]
        g = np.where(ok[1:] & ok[:-1], np.abs(np.diff(m, axis=0)), 0) / (E / n); g2 = np.where(ok[:, 1:] & ok[:, :-1], np.abs(np.diff(m, axis=1)), 0) / (E / n); best = max(best, g.max(), g2.max()); typical.append(np.median(g))
    return best, np.median(typical)
rng = np.random.default_rng(0); T = 96
cases = {"flat price": [0.] * T, "price up 6 steps, down 6 steps, force 1": [1. if t % 12 < 6 else -1. for t in range(T)], "the same, force 5": [5. if t % 12 < 6 else -5. for t in range(T)],
         "random sign in blocks of 1 to 10 steps, force 3": sum(([float(rng.choice([-3, 0, 3]))] * int(rng.integers(1, 11)) for _ in range(40)), [])[:T]}
for E in (4, 12):
    print(f"store of {E} steps of full power; 2 alpha_L (largest over all ends and times)")
    for nm, pr in cases.items(): print(f"   {nm:50s} " + "  ".join(f"L {L}: {2 * alpha(pr, E, L)[0]:.3f}" for L in (E // 2, E, 2 * E, 4 * E, 8 * E)))
print("flat price: smallest L with 2 alpha_L <= 1/2")
for E in (8, 12, 16, 24, 32):
    L = E
    while 2 * alpha([0.], E, L)[0] > .5: L = int(np.ceil(L * 1.06))
    print(f"   E {E}: L {L} = {L / E:.1f} E = {L / E**2:.2f} E^2")
