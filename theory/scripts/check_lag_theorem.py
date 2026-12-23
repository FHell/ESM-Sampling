"""Check of theory/15_lag_theorem.md, Theorem 13 (deterministic: laws on a grid, no sampling).

The algorithm: Langevin step of the capacity k with a sampled score, the dispatch g carried along by a following map, then sweeps
that contract the relative entropy of the dispatch by q (here: with probability 1 - q a redraw from its law at the new k).
Cost with kinks: one unit with gain 1 per MW up to the load D, violation of g <= k at the price PV, capital, a weak curvature.
Printed: both sides of (i) the entropy of the dispatch, (ii) the bias of the score, (iii) the distance of the capacity law from
that of the ideal chain (exact mean score), in thermal widths; and the decay from a far start.
"""
from multiprocessing import Pool
import numpy as np

NK, NG, D, PV, C, CURV = 201, 260, 14., 12., .45, .05
k = np.linspace(4, 24, NK); dk = k[1] - k[0]


def proxy(s, p):
    """sub-Gaussian constant: sup over x of 2 log E exp(x s) / x^2, s centred"""
    sd = np.sqrt(p @ s**2)
    if sd < 1e-10: return 0.
    x = np.concatenate([-np.geomspace(1e-3, 60, 200), np.geomspace(1e-3, 60, 200)]) / sd
    e = x[:, None] * s; m = e.max(1); return max(((m + np.log(np.exp(e - m[:, None]) @ p)) * 2 / x**2).max(), sd**2)


def cost(k, g): return C * k + .5 * CURV * (k - 12)**2 - np.minimum(g, D) + 40 * np.maximum(g - D, 0) + PV * np.maximum(g - k, 0) + 3 * np.maximum(-g, 0)
def slope(k, g): return C + CURV * (k - 12) - PV * (g > k)
def kl(p, lq): i = p > 1e-290; return float((p[i] * (np.log(p[i]) - lq[i])).sum())          # lq: logarithm of the reference


def w2(p, q):                                                             # one dimension: quantiles, linear within a cell
    u = (np.arange(20000) + .5) / 20000; e = np.r_[k - dk / 2, k[-1] + dk / 2]
    f = lambda z: np.interp(u, np.r_[0, np.cumsum(z)] + np.arange(NK + 1) * 1e-15, e); return np.sqrt(np.mean((f(p) - f(q))**2))


def gauss(mean, eta):                                                     # Langevin noise, folded at the ends of the box
    out = 0.
    for x in (k, 2 * k[0] - dk - k, 2 * k[-1] + dk - k): out = out + np.exp(-(x - mean[..., None])**2 / (4 * eta))
    return out / out.sum(-1, keepdims=True)


def case(a):
    r, sd, q, follow, score = a; eta = sd**2 / 2
    gg = np.linspace(-10, 28, 7601) + .0025; lg = -cost(k[:, None], gg); mx = lg.max(1, keepdims=True); w = np.exp(lg - mx)
    G = -(mx[:, 0] + np.log(w.sum(1) * (gg[1] - gg[0]))); w /= w.sum(1, keepdims=True); dG = (w * slope(k[:, None], gg)).sum(1)
    if follow == "exact":
        cdf = np.cumsum(w, 1); g = np.array([np.interp((np.arange(NG) + .5) / NG, cdf[i], gg) for i in range(NK)]); lpi = np.full((NK, NG), -np.log(NG))
    else:
        f = 0. if follow == "held" else .8; y = np.linspace(-3 - f * 14, 20, NG); g = y + f * np.minimum(k, D)[:, None]   # y stays fixed
        lpi = -cost(k[:, None], g) - mx; lpi = lpi - np.log(np.exp(lpi).sum(1, keepdims=True))
    pi = np.exp(lpi)
    s = slope(k[:, None], g) if score == "held" else np.tile(dG[:, None], (1, NG)); s = s - (np.exp(lpi) * s).sum(1, keepdims=True)
    V1 = r * dG; m, L = (np.diff(V1) / dk).min(), (np.diff(V1) / dk).max()                     # curvature of beta_k G
    K = gauss((k[:, None] - eta * (V1[:, None] + r * s)).T, eta)                                 # (y, k, k'): one step at frozen y
    K0 = gauss(k - eta * V1, eta)
    rho = np.linalg.matrix_power(K0, 20000)[0]
    def step(mu):
        nu = np.einsum("ky,yko->oy", mu, K); return q * nu + (1 - q) * nu.sum(1, keepdims=True) * pi, nu
    # stationary law: mu = sum over n of (q K)^n applied to the redrawn part: solve for the marginal
    X = np.zeros((NK, NK, NG))                                                                   # response to a redraw at k_i
    B = np.zeros((NK, NG)); P = np.zeros((NK, NK, NG)); P[np.arange(NK), np.arange(NK)] = pi; now, tot = P, 0.
    for n in range(4000):
        tot = tot + now; now = q * np.einsum("iky,yko->ioy", now, K, optimize=True)
        if now.sum() < 1e-13 * NK: break
    red = (1 - q) * np.einsum("iky,yko->io", tot, K, optimize=True)                              # where the next redraw happens
    ev, vec = np.linalg.eig(red.T); z = np.real(vec[:, np.argmin(abs(ev - 1))]); mu = np.tensordot(z, tot, 1); mu /= mu.sum()
    mb = mu.sum(1); chk = abs(step(mu)[0] - mu).sum()
    Hu = kl(mu, np.log(np.maximum(mb, 1e-300))[:, None] + lpi)
    J = float(np.einsum("ky,yko,oky->", mu, K, lpi[None] - lpi[:, None], optimize=True))         # mean of log pi_k - log pi_k'
    S = float((mu * s**2).sum()); b = (mu * s).sum(1) / np.maximum(mb, 1e-300); Bb = np.sqrt(mb @ b**2); keep = mb > 1e-10
    s2 = max(proxy(s[i], pi[i]) for i in np.where(keep)[0]); F = max((mu[i] @ s[i]**2 / mb[i] - b[i]**2) for i in np.where(keep)[0])
    Jt = J + eta * r * r * S / 4; bi = q / (1 - q) * Jt; bii = np.sqrt(2 * s2 * Hu); dist = np.sqrt(m) * w2(mb, rho)
    biii = r * Bb / np.sqrt(m) + .85 * eta * r * r * F; full = r * np.sqrt(2 * s2 * bi / m) + .85 * eta * r * r * F
    ok = eta * L <= 1 and eta * r * r * abs(s[keep]).max()**2 <= .5; tol = 1e-9
    good = Hu <= bi + tol and Bb <= bii + tol and dist <= biii + .02 * np.sqrt(m) * dk + tol
    # decay from a far start with a relaxed dispatch: distance against (1 - eta m)^n W_0 + the constant part
    p = np.zeros((NK, NG)); p[8] = pi[8]; W0 = np.sqrt(m) * w2(p.sum(1), rho); worst = 0.; Bm = 0.; Fm = F; N = int(min(400, 5 / (eta * m)))
    for n in range(N):
        pb = p.sum(1); i = pb > 1e-10; bb = (p[i] * s[i]).sum(1) / pb[i]; Bm = max(Bm, np.sqrt(pb[i] @ bb**2))
        Fm = max(Fm, ((p[i] * s[i]**2).sum(1) / pb[i] - bb**2).max()); p, nu = step(p); pb = p.sum(1)
        worst = max(worst, np.sqrt(m) * w2(pb, rho) / ((1 - eta * m)**(n + 1) * W0 + r * Bm / np.sqrt(m) + .85 * eta * r * r * Fm + .02 * np.sqrt(m) * dk))
    return (f"{r:5g} {sd:5g} {q:6g} {follow:>6s} {score:>8s} | {J:9.2e} {eta * F:8.1e} | {Hu:9.2e} {bi:9.2e} | {r * Bb / np.sqrt(m):8.1e} {r * bii / np.sqrt(m):8.1e} | {dist:8.1e} {biii:8.1e} {full:8.1e} |"
            f" {worst:4.2f} | {'yes' if ok else 'no':3s} {'ok' if good and worst <= 1 else 'VIOLATED'}{'' if chk < 1e-9 else f' residual {chk:.0e}'}")


if __name__ == "__main__":
    jobs = [(r, sd, q, "held", "held") for r in (.1, .01) for sd in (.3, 1., 3.) for q in (.5, .1, .01)]
    jobs += [(r, 1., q, f, s) for r in (.1, .01) for q in (.5, .1) for f, s in (("0.8", "held"), ("exact", "held"), ("held", "response"), ("exact", "response"))]
    print("                                      |  jump J  eta*F     | (i) entropy of dispatch | (ii) force error | (iii) distance, with force error, all put together | decay | hyp.")
    with Pool(8) as p:
        for x in p.imap(case, jobs): print(x, flush=True)
