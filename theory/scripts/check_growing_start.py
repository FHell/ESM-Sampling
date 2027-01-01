"""theory/44 §44.7: the law is built up balance by balance; after each new balance only
the flows within r steps are drawn anew, for a time t. Exact, no random numbers: the
whole law of a line of nodes is carried as a tensor (flows on a few values).
Usage: python3 -I check_growing_start.py [PRICE]"""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "2"
import numpy as np
T0 = time.time()
p = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0      # price of shedding x limit
q, m = p / 3, 5
val = np.linspace(-1, 1, m)

def cost(z, c, w):           # cheapest way to cover a lack z: unit (price c, width w), shed, dump
    g = np.clip(z, 0, w)
    return c * g + p * np.maximum(z - g, 0) + q * np.maximum(-z, 0)

def terms(n, rng):           # n flows on a line, n+1 balances; each a tensor that broadcasts
    V, S = [], []
    for a in range(n + 1):
        load, c, w = rng.uniform(-.5, 1.5), rng.uniform(.2, .8) * p, rng.uniform(.2, .8)
        L, R = a - 1, a      # flow coming in, flow going out
        z = np.full([1] * n, load)
        if L >= 0: z = z - val.reshape([m if i == L else 1 for i in range(n)])
        if R < n:  z = z + val.reshape([m if i == R else 1 for i in range(n)])
        V.append(cost(z, c, w)); S.append([i for i in (L, R) if 0 <= i < n])
    return V, S

def evolve(f, mu, B, t):     # density f against mu, flows B drawn at rate 1 each, time t
    cond = [mu / mu.sum(axis=j, keepdims=True) for j in B]
    rate = t * len(B); out = np.zeros_like(f); w = np.exp(-rate); k = 0; done = 0.
    while done < 1 - 1e-12 and k < 10 * rate + 60:
        out += w * f; done += w
        f = sum(np.broadcast_to((f * c).sum(axis=j, keepdims=True), f.shape) for j, c in zip(B, cond)) / len(B)
        k += 1; w *= rate / k
    return out

def slowest(mu, n):          # K: 1/gap of the full dynamics with rate 1 per flow
    cond = [mu / mu.sum(axis=j, keepdims=True) for j in range(n)]
    f = np.random.default_rng(1).standard_normal(mu.shape)
    for _ in range(250):
        f = f - (f * mu).sum(); f /= np.sqrt((f * f * mu).sum())
        g = sum(np.broadcast_to((f * c).sum(axis=j, keepdims=True), f.shape) for j, c in zip(range(n), cond)) / n
        lam = (f * g * mu).sum(); f = g
    return 1 / (n * (1 - lam))

def reach(n=61, M=41, tries=20):   # t -> infinity: what is left of a new balance in the middle if only r flows each side move
    rs = (1, 2, 4, 8, 12, 16, 24); out = np.zeros((tries, len(rs))); x = np.linspace(-1, 1, M)
    for k in range(tries):
        rng = np.random.default_rng(k); W = []
        for a in range(n):
            load, c, w = rng.uniform(-.5, 1.5), rng.uniform(.2, .8) * p, rng.uniform(.2, .8)
            W.append(np.exp(-cost(load - x[:, None] + x[None, :], c, w)))
        mid = n // 2
        for i, r in enumerate(rs):
            lo, hi = mid - r, mid + r                     # balances that lie inside
            A = np.eye(M); O = np.eye(M)
            for a in range(lo, hi + 1):
                A = A @ W[a]; O = O @ (np.ones((M, M)) if a == mid else W[a]); sc = A.max(); A /= sc; O /= sc
            l = np.ones(M); g = np.ones(M)
            for a in range(lo): l = l @ W[a]; l /= l.max()
            for a in range(n - 1, hi, -1): g = W[a] @ g; g /= g.max()
            P = l[:, None] * A * g[None, :]; Z = P.sum(); F = l[:, None] * O * g[None, :]; F = F / F.sum(); P = P / Z
            out[k, i] = 0.5 * np.abs(F - P).sum()
    return rs, out

rs, out = reach()
print(f"price x limit {p}: line of 61 balances, 41 values a flow, 20 random lines; error left by a new balance when only r flows on each side move, for any time")
print("   " + "; ".join(f"r={r}: mean {o.mean():.1e}, largest {o.max():.1e}" for r, o in zip(rs, out.T)), flush=True)
print(f"price x limit {p}, {m} values a flow")
for n in (4, 6, 8):
    V, S = terms(n, np.random.default_rng(7))
    full = np.zeros([m] * n)
    for v in V: full = full + v
    mu = np.exp(-full); mu /= mu.sum()
    K = slowest(mu, n)
    row = []
    for t, r in ((2, 1), (2, 3), (5, 1), (5, 2), (5, 3), (10, 3), (10, 5)) if n == 8 else ((5, 2), (10, 3)):
        law = np.full([m] * n, m ** -float(n)); W = np.zeros([m] * n)
        for v, s in zip(V, S):
            W = W + v; nu = np.exp(-W); nu /= nu.sum()
            B = [j for j in range(n) if min(abs(j - i) for i in s) < r]
            law = evolve(law / nu, nu, B, t) * nu
        row.append(f"t={t} r={r}: {0.5 * np.abs(law - mu).sum():.1e}")
    print(f"{n} flows, K={K:.2f}; distance of the built-up law from the true one: " + "; ".join(row), flush=True)
print(f"start (all flows even) is {0.5*np.abs(m**-8. - mu).sum():.2f} away; {time.time()-T0:.0f} s")
