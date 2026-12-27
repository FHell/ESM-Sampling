"""31 §31.36: shedding near 0 during a long charging run. Do the fields of all steps add up?

One node, one store that charges at (nearly) full power from empty to full in L steps, shedding
s_j tiny at every step, a_j = room of the charge, r_j = release. To lower s_j the charge falls and
a block of levels moves, up to a step where the change can rise (a door).
  old : doors on the scale of full power (first version of Theorem 93)
  new : doors on the scale of s_j itself, threshold sigma = C1 s e^y, y in [0, ln K] with density
        ~ e^(-y/2); the store is used only if a_j > 16 K sigma/4 (else p_s is paid by others).
        C1, K as in the proof (delta = eta^2/6), or smaller with a second argument
Rooms are the variables (no differences of large numbers). Prints the largest eigenvalue of
sum z z^T, the smallest gain, the largest price.
usage: check_long_runs.py [seed] [small]
"""
import sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
eta, hb, rb = 0.9, 1.0, 1.0


def phi(r, g):
    q = 4.0 ** (-g)
    return np.clip((np.minimum(r, 1.0) ** g - q) / (1 - q), 0.0, 1.0)


def ends(steps, a, r, sig, g):
    """law of the door: rows (step, kind) in the order given; kind 0 release falls, 1 charge rises"""
    out, left = [], 1.0
    for j in steps:
        for kind, room in ((0, r[j]), (1, a[j])):
            p = phi(room / sig, g)
            if left * p > 0:
                out.append((j, kind, left * p))
            left *= 1 - p
        if left <= 0:
            break
    return out, left


def weights(t, s, a, r, x, new, par):
    """dict direction -> weight for lowering s_t (after: ('A', j, kind), before: ('B', j, kind))"""
    C1, K, B, g, E = par
    n = len(s)
    side = np.clip((x[t] - E / 3) / (E / 3), 0, 1)            # share of the block after t
    ys = -2 * np.log(1 - (np.arange(NY) + 0.5) / NY * (1 - K ** -0.5)) if new else [0.0]   # equal shares of the law
    w = {}
    for y in ys:
        if new:
            sig = C1 * s[t] * np.exp(y)
            use = phi(a[t] / (B * sig), g)
        else:
            sig, use = min(eta ** 2 * hb / 4, rb / 2), 1.0
        if use == 0:
            continue
        for name, q, steps in (("A", side, range(t + 1, n)), ("B", 1 - side, range(t - 1, -1, -1))):
            if q > 0:
                e, left = ends(steps, a, r, sig, g)
                assert left < 1e-12, "block reaches the end of the window"
                for j, kind, p in e:
                    k = (name, j, kind)
                    w[k] = w.get(k, 0) + use * q * p / len(ys)
    return w


NY = 400


def direction(t, k):
    """moves of the rooms: dict name -> rate; and the raised set"""
    name, j, kind = k
    m = {("s", t): -1.0, ("a", t): 1.0}
    dl = -eta if name == "A" else eta                          # levels of the block
    lev = range(t, j) if name == "A" else range(j, t)
    for i in lev:
        m[("lo", i)] = dl
        m[("up", i)] = -dl
    if kind == 0:                                              # release falls by eta^2
        m[("r", j)] = -eta ** 2
        m[("s", j)] = eta ** 2
    else:
        m[("a", j)] = -1.0
        m[("s", j)] = 1.0
    last = j - 1 if name == "A" else j
    raised = [("s", j), ("up" if name == "A" else "lo", last), ("a", t)]
    return m, raised


def state(L, kind):
    """a run of L steps from empty to full, idle steps around it"""
    pad = 3
    n = L + 2 * pad
    s = 10 ** rng.uniform(-13.5, -12.5, n)
    a = np.ones(n) * hb
    r = np.zeros(n)
    run = slice(pad, pad + L)
    if kind == "equal":                                        # all shedding alike, charge with more room
        s[:] = 1e-17
        a[run] = 1e-3
    elif kind == "tight":                                      # everything alike, the referee's corner
        s[:] = 1e-13
        a[run] = 1e-13
    elif kind in ("low", "stairs", "steep"):                   # steps that send and are passed by all before
        g = 1 + np.log(2 + 8 * (L + 1) / 1.0) / np.log(4)
        c, q = {"low": (12 * KK, 1 / 13), "stairs": (16 * KK ** 1.5, KK ** -0.5 / 16), "steep": (17 * KK ** 2, 1 / (18 * KK))}[kind]
        send = c * CC * g                                      # share small; half; full
        a[run] = np.maximum(1e-3 * q ** np.arange(L), 1e-290)
        s[run] = a[run] / send
    else:
        s[run] = 10 ** rng.uniform(-40, -6, L)
        a[run] = 10 ** rng.uniform(-30, -2, L)
    r[run] = a[run] * rng.uniform(0, 1, L) * 0.1
    x = np.zeros(n)
    lo0 = 1e-13
    for j in range(n):
        c = eta * (hb - a[j]) - r[j] / eta if pad <= j < pad + L else 0.0
        x[j] = (x[j - 1] if j else lo0) + c
    E = x[-1] + 1e-13
    lo, up = x.copy(), E - x
    lo[:pad] = lo0
    up[pad + L - 1:] = 1e-13
    return s, a, r, lo, up, E


def run(L, kind, new):
    s, a, r, lo, up, E = state(L, kind)
    nd = 2 + 8 * E / (eta * min(hb, rb))
    g = 1 + np.log(nd) / np.log(4)
    C1 = CC * g
    par = (C1, KK, 16 * KK, g, E)
    room = {"s": s, "a": a, "r": r, "lo": lo, "up": up}
    rows, gains, prices, paid = [], [], [], 0
    idx = {}
    for t in range(3, 3 + L):
        w = weights(t, s, a, r, lo, new, par)
        tot = sum(w.values())
        if new and tot < 1 - 1e-9:                             # not (fully) sent: paid by neighbours
            paid += 1
        if not w:
            continue
        V, gain, dirs = {}, 0.0, {}
        for k, om in w.items():
            m, R = direction(t, k)
            inv = 1 / s[t] + sum(m[b] ** 2 / room[b[0]][b[1]] for b in R)
            f = 1 / inv
            y = f / s[t]
            gk = 2 * y - y * y + sum((m[b] ** 2 * f / room[b[0]][b[1]]) ** 2 / m[b] for b in R)
            gain += om * gk
            dirs[k] = f
            for b, v in m.items():
                V[b] = V.get(b, 0) + om * f * v
        # loss: sum f_k e_k . grad omega_k. s_t is common to all; the door's own room
        h = 1e-4
        s2 = s.copy(); s2[t] *= 1 - h
        w2 = weights(t, s2, a, r, lo, new, par)
        gain += sum(dirs[k] * (w2.get(k, 0) - w[k]) / (h * s[t]) for k in w)
        top = sorted(w, key=lambda k: -w[k])[:4]
        for k in top:
            j, knd = k[1], k[2]
            arr = r if knd == 0 else a
            old = arr[j]
            arr[j] = old * (1 - h)
            w2 = weights(t, s, a, r, lo, new, par)
            arr[j] = old
            gain += dirs[k] * (eta ** 2 if knd == 0 else 1) * (w2.get(k, 0) - w[k]) / (h * old)
        if tot > 1 - 1e-9:
            gains.append(gain)
        prices.append(sum((v / np.sqrt(room[b[0]][b[1]]) / np.sqrt(s[t])) ** 2 for b, v in V.items()))
        rows.append({b: v / np.sqrt(s[t]) / np.sqrt(room[b[0]][b[1]]) for b, v in V.items()})
        for b in V:
            idx.setdefault(b, len(idx))
    if not rows:
        return 0, 0.0, np.nan, 0.0, paid
    Z = np.zeros((len(rows), len(idx)))
    for i, row in enumerate(rows):
        for b, v in row.items():
            Z[i, idx[b]] = v
    return len(rows), np.linalg.norm(Z, 2) ** 2, min(gains) if gains else np.nan, max(prices), paid


DEL = eta ** 2 / 6
CC, KK = (40.0, 400.0) if len(sys.argv) > 2 else (96 / (eta ** 2 * DEL), (1 + 8 / DEL) ** 2)
if __name__ == "__main__":
    print(f"C1 = {CC:.0f} gamma, K = {KK:.0f}, gain needed {DEL/4:.3f}")
    print("kind    L  | old: eigenvalue gain price | new: sent paid eigenvalue gain price")
    for kind in ("tight", "equal", "low", "stairs", "steep", "random"):
        for L in (4, 8, 16, 32, 64):
            st = rng.bit_generator.state
            o = run(L, kind, False)
            rng.bit_generator.state = st
            q = run(L, kind, True)
            print(f"{kind:7s}{L:3d} | {o[1]:6.2f} {o[2]:6.2f} {o[3]:6.2f} | {q[0]:3d} {q[4]:3d} {q[1]:6.2f} {q[2]:6.2f} {q[3]:6.2f}", flush=True)
