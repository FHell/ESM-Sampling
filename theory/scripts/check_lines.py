"""Checks for theory/13_line_expansion.md: line expansion with impedances that follow the capacity (small, deterministic).

Triangle A, B, C; utilisation of a line phi = (theta_i - theta_j) / length, |phi| <= 1, flow = k phi (reactance ~ length / k).
Two kinds of hours: demand at B or at C, cheap power at the other end, expensive power at the demand. Only line CB is expandable.
1. Yearly cost V(k) by linear programs: two local minima. 2. dV/dk = capital - sum_t phi_t (price difference), against differences.
3. PyPSA's iteration (impedance fixed, solve for k, update the impedance) from several starts.
4. A line that relieves its neighbour: only the hours with demand at B, line AC large. The iteration stops at the line's own peak flow.
5. Convex cases: a common factor on all lines of the cycle; the same line in a transport model (no voltage law).
"""
import numpy as np
from scipy.optimize import linprog
LINES = [(0, 1), (0, 2), (2, 1)]                         # AB, AC, CB
LEN = np.array([500., 275., 275.]) / 500                 # largest angle differences, proportional to km
K0 = np.array([1000., 1000., 1250.])                     # MW
HOURS = np.array([5000., 1200.]); LOW, HIGH = 20., 50.    # EUR/MWh
SINK, SOURCE = [1, 2], [0, 1]; DEMAND = np.array([3000., 4600.])
CAP = 15000.                                             # EUR/MW a for line CB


def solve(k, free=None, kirchhoff=True, x_from=None):
    """k: capacities. free: indices of lines with free capacity >= k (then the impedance is that of x_from). Returns cost
    without capital of k, capacities, utilisations or flows, prices"""
    S, n, m = len(HOURS), 3, len(LINES); free = [] if free is None else list(free)
    imp = k if x_from is None else x_from
    # per step: theta (n), flow (m), cheap, expensive; then the free extra capacities
    w = n + m + 2; N = S * w + len(free); c = np.zeros(N); Ae, be, Au, bu = [], [], [], []
    for s in range(S):
        o = s * w; c[o + n + m] = LOW * HOURS[s]; c[o + n + m + 1] = HIGH * HOURS[s]
        for v in range(n):                                # balance: production + inflow = demand
            r = np.zeros(N)
            for l, (i, j) in enumerate(LINES): r[o + n + l] += (v == j) - (v == i)
            r[o + n + m] = v == SOURCE[s]; r[o + n + m + 1] = v == SINK[s]; Ae.append(r); be.append(DEMAND[s] * (v == SINK[s]))
        for l, (i, j) in enumerate(LINES):
            if kirchhoff:
                r = np.zeros(N); r[o + n + l] = 1; r[o + i] = -imp[l] / LEN[l]; r[o + j] = imp[l] / LEN[l]; Ae.append(r); be.append(0.)
            for sg in (1, -1):
                r = np.zeros(N); r[o + n + l] = sg
                if l in free: r[S * w + free.index(l)] = -1
                Au.append(r); bu.append(k[l])
    c[S * w:] = CAP
    bounds = ([(None, None)] * (n + m) + [(0, None)] * 2) * S + [(0, None)] * len(free)
    R = linprog(c, np.array(Au), bu, np.array(Ae), be, bounds, method="highs"); assert R.status == 0, R.message
    y = R.eqlin.marginals.reshape(S, -1)[:, :n]           # EUR per MW of demand, times hours
    flow = np.array([R.x[s * w + n:s * w + n + m] for s in range(S)])
    knew = k.astype(float).copy(); knew[free] += R.x[S * w:]
    return R.fun, knew, flow, y


def V(kc, **a):
    k = K0.copy(); k[2] = kc; f, _, flow, y = solve(k, **a)
    slope = CAP - sum(flow[s, 2] / kc * (y[s, 1] - y[s, 2]) for s in range(len(HOURS)))      # line C -> B: price at B minus price at C
    return f + CAP * (kc - K0[2]), slope


def iterate(start):
    k = K0.copy(); k[2] = start; path = [start]
    for _ in range(200):
        _, new, _, _ = solve(K0, free=[2], x_from=k); path.append(new[2])
        if abs(new[2] - k[2]) < 1e-3: break
        k = new
    return path


if __name__ == "__main__":
    g = np.arange(1250, 5001, 10.); v = np.array([V(x)[0] for x in g]) / 1e6
    loc = [i for i in range(len(g)) if (i == 0 or v[i] < v[i - 1] - 1e-9) and (i == len(g) - 1 or v[i] < v[i + 1] - 1e-9)]
    print("1. local minima of V (MEUR/a) over line CB:", [(int(g[i]), round(v[i], 2)) for i in loc])
    if len(loc) > 1: i = loc[0] + np.argmax(v[loc[0]:loc[1]]); print(f"   top between them: {g[i]:.0f} MW, {v[i]:.2f}")
    e = max(abs(V(x)[1] - (V(x + .5)[0] - V(x - .5)[0])) for x in (1405., 1700., 2500., 3333., 4500.))
    print(f"2. largest error of the slope formula: {e:.2g} EUR/MW a, slopes", [round(V(x)[1]) for x in (1405., 2500., 3333., 4500.)])
    print("3. PyPSA's iteration, start -> end, true cost there")
    for start in (1250., 2000., 3000., 4500.):
        path = iterate(start)
        print(f"   {start:.0f} -> {path[-1]:.1f} ({len(path) - 1} rounds) true cost {V(path[-1])[0] / 1e6:.2f}; path {[round(p) for p in path[:6]]}")
    HOURS, SINK, SOURCE, DEMAND, K0 = np.array([5000.]), [1], [0], np.array([5000.]), np.array([1000., 3000., 1250.])
    g2 = np.arange(1250, 5001, 10.); v2 = np.array([V(x)[0] for x in g2]) / 1e6; best = v2.argmin()
    print(f"4. best line CB {g2[best]:.0f} MW, cost {v2[best]:.2f}; PyPSA's iteration, start -> end (cost, slope of the true cost there):")
    for start in (1250., 2000., 3500., 4500.):
        end = iterate(start)[-1]; print(f"   {start:.0f} -> {end:.0f} ({V(end)[0] / 1e6:.2f}, {V(end + 1)[1]:.0f} EUR/MW a; peak flow of the line {abs(solve(np.array([1000., 3000., end]))[2][:, 2]).max():.0f} MW)")
    HOURS, SINK, SOURCE, DEMAND, K0 = np.array([5000., 1200.]), [1, 2], [0, 1], np.array([3000., 4600.]), np.array([1000., 1000., 1250.])
    f = np.linspace(1, 4, 61); a = np.array([solve(K0 * x)[0] for x in f]) / 1e6
    b = np.array([V(x, kirchhoff=False)[0] for x in g]) / 1e6
    print(f"5. smallest second difference (>= 0: convex): common factor {np.diff(a, 2).min():.1e}, transport model {np.diff(b, 2).min():.1e}, "
          f"line CB with the voltage law {np.diff(v, 2).min():.1e}")
