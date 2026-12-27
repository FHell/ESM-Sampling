"""31 §31.37: one step of a grid with the voltage law, nearly every line at its limit.

Free: the angles. Lines k = (i -> j), flow b_k (th_i - th_j), oriented along the flow, room u_k = F_k - flow;
shedding s_i and dump d_i, d_i = s_i + supply - outflow. The rooms are given (log-uniform over many decades), the
limits F_k follow from them: so loops of lines that are all at their limits (ties) occur as often as we like.
Field of a line l = (i -> j): the angles of W go up together, W = nodes reached from i over lines k != l with
u_k/b_k < sigma, sigma = C1 (u_l/b_l) e^y, y in [0, ln K] with density ~ e^(-y/2). If j is in W: tied, paid by the
lines of the path. Field of s_i: the angles of W go down, W = nodes from which i is reached over lines with small
room; what is left lowers s_i and d_i together. The same for d_i with all signs changed.
Prints: number of fields, tied, smallest gain against what is needed (delta/4), largest price, largest eigenvalue of
sum z z^T, largest number of nodes S in a connected cluster of lines at their limits.
At the end: the case of review 18 (2), a long chain of full lines with two strong lines at its far end; with max b in
place of min b in the threshold of the shedding the gain turns negative.
usage: check_line_fields.py [seed] [networks]
"""
import sys
import heapq
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
NN = int(sys.argv[2]) if len(sys.argv) > 2 else 12
MAXB = False


def network(n, kind, decades):
    """nodes in the order of falling angle; every node but the first has a line from an earlier one"""
    L = []
    for j in range(1, n):
        if kind == "chain":
            L.append((j - 1, j))
        elif kind == "star":
            L.append((0, j))
        elif kind == "tree":
            L.append(((j - 1) // 2, j))
        else:
            L.append((int(rng.integers(max(0, j - 4), j)), j))
    if kind == "mesh":
        for _ in range(n // 2):
            i, j = sorted(rng.choice(n, 2, replace=False))
            if (i, j) not in L and j - i < 6:
                L.append((int(i), int(j)))
    full = len(L)
    if kind == "tree":                              # the ends of the tree go on over lines with room to spare
        tails = {i for i, _ in L}
        L += [(j, n) for j in range(1, n) if j not in tails]
        n += 1
    b = rng.uniform(0.5, 2.0, len(L))
    lo, hi = decades
    u = 10 ** rng.uniform(lo, hi, len(L))
    u[full:] = 0.5
    s = 10 ** rng.uniform(lo, hi, n)
    d = 10 ** rng.uniform(lo, hi, n)
    return n, L, b, u, s, d


def reach(n, adj, r, i, skip):
    """smallest sigma at which each node is reached from i (largest room on the best path)"""
    m = np.full(n, np.inf)
    m[i] = 0
    h = [(0.0, i)]
    while h:
        v, a = heapq.heappop(h)
        if v > m[a]:
            continue
        for k, o in adj[a]:
            if k != skip and max(v, r[k]) < m[o]:
                m[o] = max(v, r[k])
                heapq.heappush(h, (m[o], o))
    return m


def F(y, K):                                    # law of the threshold
    y = np.clip(y, 0, np.log(K))
    return (1 - np.exp(-y / 2)) / (1 - K ** -0.5)


def dF(y, K):
    return 0.5 * np.exp(-y / 2) / (1 - K ** -0.5) if 0 < y < np.log(K) else 0.0


def fields(n, L, b, u, s, d, C1, K):
    out = [[] for _ in range(n)]
    inn = [[] for _ in range(n)]
    for k, (i, j) in enumerate(L):
        out[i].append((k, j))
        inn[j].append((k, i))
    r = u / b
    room = {("u", k): u[k] for k in range(len(L))}
    room.update({("s", i): s[i] for i in range(n)})
    room.update({("d", i): d[i] for i in range(n)})
    res, need = [], []

    def cluster_field(a, ua, start, adj, skip, stop, up):
        """up=+1: angles of W rise (out-lines fill), -1: fall (in-lines fill)"""
        m = reach(n, adj, r, start, skip)
        scale = ua / b[skip] if skip is not None else ua / (b.max() if MAXB else b.min())
        lv = np.unique(m[np.isfinite(m)])                 # critical thresholds, W = {m <= lv}
        V, gain, left, tsum, dirs = {}, 0.0, 1.0, 1.0, []
        for c, v in enumerate(lv):
            W = m <= v
            nxt = lv[c + 1] if c + 1 < len(lv) else np.inf
            y0, y1 = (np.log(q / (C1 * scale)) if q > 0 else -np.inf for q in (v, nxt))
            om = F(y1, K) - F(y0, K)
            if om <= 0 and not (0 < y1 < np.log(K)):
                continue
            if stop is not None and W[stop]:
                continue
            e = {}                                        # moves for a rise by one unit of angle
            for k, (i, j) in enumerate(L):
                if W[i] != W[j]:
                    df = b[k] * (up if W[i] else -up)     # change of the flow
                    e[("u", k)] = -df
                    for node, sg in ((i, 1), (j, -1)):    # outflow of i grows by df
                        e[("n", node)] = e.get(("n", node), 0) + sg * df
            mv, R = {}, []
            for key, x in e.items():
                if key[0] == "u":
                    mv[key] = x
                    if x > 0:
                        R.append(key)
                elif x > 0:                               # more outflow: shedding rises
                    mv[("s", key[1])] = x
                    R.append(("s", key[1]))
                elif x < 0:                               # less outflow: dump rises
                    mv[("d", key[1])] = -x
                    R.append(("d", key[1]))
            if a[0] in "sd":                              # the node itself: a falls instead of the other rising
                other = ("d" if a[0] == "s" else "s", a[1])
                if other not in mv:
                    continue                              # no line at i can bring more: share left
                x = mv.pop(other)
                R.remove(other)
                mv[a] = -x
            nrm = -mv[a]
            mv = {q: x / nrm for q, x in mv.items()}
            f = 1 / (1 / ua + sum(mv[q] ** 2 / room[q] for q in R))
            g = 2 * f / ua - (f / ua) ** 2 + sum((mv[q] ** 2 * f / room[q]) ** 2 / mv[q] for q in R)
            rate = 1 / nrm                                # speed of the angle
            loss = 0.0                                    # e . grad omega; scale falls with ua at rate 1
            if np.isfinite(y1):
                loss += dF(y1, K) * (-rate / nxt + 1 / ua)
            if np.isfinite(y0):
                loss -= dF(y0, K) * (1 / ua)
            gain += om * g + f * loss
            left -= om
            tsum = max(tsum, sum(mv[q] for q in R))
            for q, x in mv.items():
                V[q] = V.get(q, 0) + om * f * x
        return V, gain, left, tsum

    for l, (i, j) in enumerate(L):
        V, g, left, ts = cluster_field(("u", l), u[l], i, out, l, j, +1)
        res.append((("u", l), V, g, left, ts))
    for i in range(n):
        for a, adj, up, ua, ot in ((("s", i), inn, -1, s[i], d[i]), (("d", i), out, +1, d[i], s[i])):
            V, g, left, ts = cluster_field(a, ua, i, adj, None, None, up)
            if left > 1e-12:
                chi = np.clip(2 * ot / ua - 1, 0, 1)
                if chi > 0:
                    V[a] = V.get(a, 0) - left * chi * ua
                    o = ("d" if a[0] == "s" else "s", i)
                    V[o] = V.get(o, 0) - left * chi * ua
                g += left * chi
                if chi == 1:
                    left = 0.0
            res.append((a, V, g, left, ts))
    return res, room


def main():
    print("network nodes decades |  S  fields tied/paid  gain/needed  price  eigenvalue  sum t")
    for kind in ("chain", "tree", "mesh", "star"):
        for n in (4, 8, 16, 32):
            for dec in ((-12, -11), (-40, -6)):
                w = [0, 0, 0, np.inf, 0, 0, 0]
                for _ in range(NN):
                    n1, L, b, u, s, d = network(n, kind, dec)
                    deg = np.bincount(np.ravel(L)).max()
                    q = min(len(L), 3 * deg)
                    delta = 1 / (3 * q * b.max() / b.min())
                    C1, K = 16 * n / delta, (1 + 8 / delta) ** 2
                    res, room = fields(n1, L, b, u, s, d, C1, K)
                    keys = {k: c for c, k in enumerate(room)}
                    Z = np.zeros((len(res), len(keys)))
                    for c, (a, V, g, left, ts) in enumerate(res):
                        for k, v in V.items():
                            Z[c, keys[k]] = v / np.sqrt(room[a]) / np.sqrt(room[k])
                        w[1] += 1
                        if left > 1e-9:
                            w[2] += 1
                        elif V:
                            w[3] = min(w[3], g * max(ts, 1) * 4)
                        w[6] = max(w[6], ts)
                    w[4] = max(w[4], (Z ** 2).sum(1).max())
                    w[5] = max(w[5], np.linalg.norm(Z, 2) ** 2)
                    w[0] = n
                print(f"{kind:6s} {n:4d} {dec[0]:4d}..{dec[1]:3d} | {w[0]:3d} {w[1]:6d} {w[2]:6d}   {w[3]:8.2f} {w[4]:8.2f} {w[5]:8.2f} {w[6]:8.1f}", flush=True)



def strong_ends():
    """nodes 30 -> ... -> 1 -> 0 full; 31 -> 0 with room; 32, 33 -> 30 with room and b = beta; the field of s_0"""
    global MAXB
    print("strong lines, beta | gain/delta of s_0 with min b, with max b (needed 0.25)")
    for beta in (1, 4, 30, 100, 1000, 10000):
        out = []
        for MAXB in (False, True):
            L = [(k, k - 1) for k in range(1, 31)] + [(31, 0), (32, 30), (33, 30)]
            b = np.array([1.0] * 31 + [beta] * 2)
            delta = 1 / (9 * beta)
            C1, K = 16 * 31 / delta, (1 + 8 / delta) ** 2
            s0 = 1e-12
            sc = C1 * s0 / (b.max() if MAXB else b.min())
            u = np.concatenate([sc * (1 + 1e-6 * np.arange(1, 31)), [1.0, beta, beta]])
            s, d = np.ones(34), np.ones(34)
            s[0], s[1], d[30], s[32], s[33] = s0, 1e-16, 1e-16, 1e-16, 1e-16
            res, _ = fields(34, L, b, u, s, d, C1, K)
            out.append([g for a, V, g, left, ts in res if a == ("s", 0)][0] / delta)
        print(f"    {beta:6g} | {out[0]:8.2f} {out[1]:8.2f}")
    MAXB = False


main()
strong_ends()
