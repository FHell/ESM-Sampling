"""theory/31 par. 31.13: one node, one step: renewable output r in [0, R] free, gas g in [0, G] at a cost, s stores with net change d_i in [-p, p] and losses; dump = r + g - L - sum c_i(d_i) >= 0 written as 2^s linear limits (branches).
Gaussian rounds (theory/22) with reflections, a variable on every branch or only on those that the named ones and the power limits do not imply (theory/26). Relaxation times over many chains; means of both arms agree if exact.
  python -I theory/scripts/check_kink_rule.py [R=3] [force=5] [stores=3] [alpha=0.85] [k=32] [kw=50] [z=5] [rounds=3000] [seed=1] [plain=0: share of rounds without reflection, 31 par. 31.15]        20 s. Chains start from exact draws"""
import sys, itertools
import numpy as np
from scipy.special import ndtr, ndtri
o = dict(R=3., force=5., stores=3, alpha=.85, k=32., kw=50., z=5., rounds=3000, seed=1, plain=0., L=1.5, G=1., p=.5); o.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:]}); S = int(o["stores"]); C = 400; al = o["alpha"]
def table(k):
    t = np.linspace(1e-6, 1 + 12 / k**.5, 40001); g = np.exp(-k * (1 - t)**2 / 2) * -np.expm1(-2 * k * t) / t; c = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2)]; return t, np.clip(c / c[-1], 1e-15, 1 - 1e-12), g / g.sum()
n = 2 + S; br = np.array(list(itertools.product([1 / .9, .9], repeat=S))); nb = len(br); A = np.zeros((4 + 2 * S + nb, n)); a0 = np.zeros(len(A)); A[0, 0] = A[2, 1] = 1; A[1, 0] = A[3, 1] = -1; a0[1], a0[3] = o["R"], o["G"]
for i in range(S): A[4 + 2 * i, 2 + i] = -1; A[5 + 2 * i, 2 + i] = 1; a0[4 + 2 * i:6 + 2 * i] = o["p"]
B = np.arange(4 + 2 * S, len(A)); A[B, 0] = A[B, 1] = 1; A[B, 2:] = -br; a0[B] = -o["L"]; m = len(A); cost = np.zeros(n); cost[1] = o["force"]
def exact(N, rng):                                                                   # independent draws by rejection
    out = []
    while sum(map(len, out)) < N:
        q = 2_000_000; x = np.empty((q, n)); x[:, 0] = rng.random(q) * o["R"]; x[:, 1] = -np.log1p(-rng.random(q) * -np.expm1(-o["force"] * o["G"])) / o["force"]; x[:, 2:] = (2 * rng.random((q, S)) - 1) * o["p"]; out.append(x[((x @ A[B].T + a0[B]) > 0).all(1)])
    return np.concatenate(out)[:N]
def run(rule, seed):
    rng = np.random.default_rng(seed); K = np.full(m, o["k"]); K[B] = o["kw"] if rule else o["k"]; tk, ck, gk = table(o["k"]); tw, cw, gw = table(K[B[0]]); gw = np.where(tw > .15, gw, 0); gw = gw / gw.sum(); i1 = (gw / tw).sum(); rel = ((gw * (1 / tw - i1)**2).sum())**.5 / i1; nB = B[0]
    to_t = lambda s: np.c_[np.interp(ndtr(s[:, :nB]), ck, tk), np.interp(ndtr(s[:, nB:]), cw, tw)]; to_s = lambda t: np.c_[ndtri(np.interp(t[:, :nB], tk, ck)), ndtri(np.interp(t[:, nB:], tw, cw))]
    x = exact(C, rng); s = rng.standard_normal((C, m)); obs = []; acc = named = 0.
    for it in range(int(o["rounds"])):
        al = 0. if rng.random() < o["plain"] else o["alpha"]
        U = x @ A.T + a0; s = -al * s + (1 - al**2)**.5 * rng.standard_normal(s.shape); tt = to_t(s); r = tt / U; on = np.ones((C, m), bool)
        if rule:
            a, b = r[:, 4:nB:2] * o["p"], r[:, 5:nB:2] * o["p"]; w = a**2 + b**2; d = (a**2 * (1 - 1 / a) + b**2 * (1 / b - 1)) / w * o["p"]; v = o["p"]**2 / (o["k"] * w); est = 1 / r[:, B] / i1; order = np.argsort(rng.random((C, nb)), 1); c = np.arange(C); on[:, B] = False; have = np.zeros((C, nb), bool)
            for q in range(nb):
                j = order[:, q]; db = -(br[j][:, None, :] - br[None]); e = est + (db * d[:, None]).sum(2); va = (rel * est)**2 + (db**2 * v[:, None]).sum(2); imp = (have & (e > o["z"] * np.sqrt(va))).any(1); have[c, j] = ~imp
            on[:, B] = have
        named += on[:, B].sum(1).mean(); r = np.where(on, r, 0); W = K * r**2; M = np.einsum("ca,ai,aj->cij", W, A, A); G = (K * r * (1 - r * U)) @ A - cost; nu = (np.sqrt(W) * rng.standard_normal(U.shape)) @ A
        y = x + np.linalg.solve(M, ((1 + al) * G + (1 - al**2)**.5 * nu)[..., None])[..., 0]; Y = y @ A.T + a0; good = (Y > 0).all(1); lw = np.where(on, np.log(-np.expm1(-2 * K * r * np.where(good[:, None], Y, U) - 1e-300)) - np.log(-np.expm1(-2 * K * r * U - 1e-300)), 0).sum(1)
        g = good & (np.log(rng.random(C)) < lw); acc += g.mean(); x = np.where(g[:, None], y, x); s = to_s(np.where(on, r * (x @ A.T + a0), tt)); obs.append(np.c_[(x @ A.T + a0)[:, B].min(1), x])
    q = np.array(obs); T = []; env = []
    for j in range(q.shape[2]):
        v = q[:, :, j] - q[:, :, j].mean(); N = len(v); f = np.fft.rfft(v, 2 * N, axis=0); c = np.fft.irfft((abs(f)**2).mean(1))[:N] / (N - np.arange(N)); c /= c[0]; Q = 2 * np.cumsum(c) - 1; w = np.nonzero(np.arange(N) > 5 * np.maximum(Q, 1))[0]
        T.append(Q[w[0]] if len(w) else np.nan); env.append(np.nonzero(np.abs(c[:N // 3]) > .05)[0][-1] + 1)      # env: last distance with a correlation above 0.05 in size: reflections make tau alone too kind
    print(f"{'rule' if rule else 'all '}: accepted {acc / o['rounds']:.3f}, branches named {named / o['rounds']:.2f} of {nb}; tau dump {T[0]:.1f}, renewable {T[1]:.1f}, gas {T[2]:.1f}, store {T[3]:.1f}; correlation below 0.05 after: dump {env[0]}, renewable {env[1]}, gas {env[2]}, store {env[3]}; means dump {q[:, :, 0].mean():.4f} +- {q[:, :, 0].mean(0).std() / C**.5:.4f}, gas {q[:, :, 2].mean():.4f} +- {q[:, :, 2].mean(0).std() / C**.5:.4f}", flush=True)
sd = int(o["seed"]); e = exact(4_000_000, np.random.default_rng(99)); w = (e @ A[B].T + a0[B]).min(1); print(f"exact: dump {w.mean():.4f}, gas {e[:, 1].mean():.4f} (+- {w.std() / 2000:.4f}, {e[:, 1].std() / 2000:.4f})"); run(False, 2 * sd); run(True, 2 * sd + 1)
