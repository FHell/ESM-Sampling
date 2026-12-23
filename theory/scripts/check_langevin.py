"""Checks for theory/14_capacity_chain.md (deterministic, linear algebra and closed formulas).

1. Prop. 12: stationary variance of a capacity k (temperature 1/bk) coupled to a dispatch coordinate v (temperature 1/bv) in the
   same quadratic cost, at finite separation of the time scales, when the dispatch follows a capacity step by W: formula against the
   Lyapunov equation; and with several dispatch coordinates, to first order.
2. Prop. 13: a noisy score raises the temperature by 1 + eta r^2 Sigma / 2: formula against the exact covariance recursion.
3. One pressed unit: noise of three unbiased scores, and the lag of the score after one capacity step with the output held.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap, solve_discrete_lyapunov as dlyap
rng = np.random.default_rng(1)

worst = 0.
for _ in range(2000):                                    # cost (a k^2 + 2 b k v + d v^2) / 2, positive definite
    d, a = np.exp(rng.normal(0, 1, 2)); b = rng.uniform(-1, 1) * np.sqrt(a * d) * .999; bv = np.exp(rng.normal()); r = np.exp(-rng.uniform(0, 8)); bk = r * bv
    al, de = np.exp(rng.normal(0, 2, 2)); W = -b / d * rng.choice([0, 1, rng.uniform(0, 1.2)]); S = a - b * b / d; A = a + b * W
    if A <= 0: continue
    M = np.array([[-al * A, -al * b], [-de * (b + d * W), -de * d]])       # k, u = v - W k; rates al = eta bk, de = gamma bv
    if np.linalg.eigvals(M).real.max() > -1e-6: continue
    X = lyap(M, -np.diag([2 * al / bk, 2 * de / bv]))[0, 0]; e = al * A / (de * d)
    worst = max(worst, abs(X * bk * S / (1 + e / (1 + e) * (S - A + r * (a - S)) / A) - 1))
print(f"1. Prop. 12, 2000 random cases: largest relative error {worst:.1e}")
n = 6; Q = rng.normal(size=(n + 1, n + 1)); H = Q @ Q.T + .3 * np.eye(n + 1); a, B, Dm = H[0, 0], H[0, 1:], H[1:, 1:]; S = a - B @ np.linalg.solve(Dm, B); bv, bk = 1., 1e-3
for sep in (1e-2, 1e-3, 1e-4):
    al = sep; M = -np.block([[al * H[:1]], [H[1:]]]); X = lyap(M, -np.diag([2 * al / bk] + [2 / bv] * n))[0, 0]
    w = np.linalg.solve(Dm, B); first = -al * (1 - bk / bv) * w @ w       # - al sum over the modes of (coupling / relaxation rate)^2
    print(f"   six dispatch coordinates, step rate {al:.0e}: Var/ideal - 1 = {X * bk * S - 1:+.3e}, first order {first:+.3e}")

err = 0.
for _ in range(200):                                     # w' = (1 - eta A) w + eta r y + sqrt(2 eta) xi,  y AR(1) with variance s2, rho
    A = np.exp(rng.normal()); eta = 10**rng.uniform(-5, -3) / A; r = 10**rng.uniform(-3, 0); rho = rng.uniform(0, .95); want = rng.uniform(0, 3)
    s2 = 2 * want / (eta * r * r * (1 + rho) / (1 - rho)); F = np.array([[1 - eta * A, eta * r], [0, rho]])
    X = dlyap(F, np.diag([2 * eta, s2 * (1 - rho**2)]))[0, 0]; err = max(err, abs(X * A / (1 + want) - 1))
print(f"2. Prop. 13, 200 random cases with eta A < 1e-3: largest relative error {err:.1e}")

bv, bk, dt, dp, cs, cv, cap, T = 4e-5, 4e-8, 24., 100., 3000., 3000., 43926., 365      # EUR, MW, h; daily steps
lam = bv * dt * dp; n_p = cap / (dt * dp)
print(f"3. gas unit, price gap {dp:.0f} EUR/MWh, limit and unserved load at {cs:.0f}: scarce in n_p = {n_p:.0f} of {T} steps")
q = dp / cv; held = n_p * (bv * dt * cv)**2 * q * (1 - q); mean = n_p * lam
print(f"   standard deviation / mean of one sampled score: output held {held**.5 / mean:.2f}, with the partner following 0 in scarce steps")
for name, k, off, capex, avail in (("gas", 3500., 300., cap, 1.), ("onwind", 7700., 500., 103713., .3)):
    G = (k + off) * bk * capex; eta = .02 / G; steps = n_p if name == "gas" else T; var = steps * (bv * dt * avail)**2 * cs * dp * (1 - dp / cs)
    print(f"   {name}: step eta {eta:.1e}, i.e. {np.sqrt(2 * eta) * (k + off):.0f} MW; temperature raised by {eta / 2 * (bk / bv)**2 * var * (k + off)**2:.2f} x (summed autocorrelation of the score)")
for s in (3., 30., 300.):                                # output held, capacity moves by +s or -s, scarce steps: u = k - g, exponential below k
    x = np.linspace(0, 40 / lam, 200001); u = np.exp(-lam * x) * lam; lv = bv * dt * cv      # neglects the thin part above k before the step
    down = np.trapezoid(u * (x < s), x) * cv / dp; up = 0.
    print(f"   lag of the score after one step of {s:.0f} MW, output held, before any sweep, in units of the capital cost: down {down - 1:+.1f}, up {up - 1:+.1f}, mean {(down + up) / 2 - 1:+.1f}")
