# Random pairs in time (the sampler's :slong): storage q releases D more at step t1 and D less at step t2, the node's
# units following at both steps by their own tilt. The stored energy at the instants t1+1 .. t2 (cyclic) changes by
# -D, so the energy box restricts D to [max e - Emax, min e] over those instants: hard bounds of the line, read from a
# segment tree with range add / range min / max in O(log T). The draw is the twin draw of a window of two steps.

"Segment tree over the instants: range add, range minimum and maximum. O(log T) each."
struct SegTree
    T::Int
    mn::Vector{Float64}
    mx::Vector{Float64}
    add::Vector{Float64}
end
SegTree(T::Int) = SegTree(T, zeros(4T), zeros(4T), zeros(4T))

function seg_build!(tr::SegTree, e, k=1, lo=1, hi=tr.T)
    @inbounds tr.add[k] = 0.0
    if lo == hi
        @inbounds tr.mn[k] = tr.mx[k] = e[lo]
        return tr
    end
    m = (lo + hi) >>> 1
    seg_build!(tr, e, 2k, lo, m)
    seg_build!(tr, e, 2k + 1, m + 1, hi)
    @inbounds tr.mn[k] = min(tr.mn[2k], tr.mn[2k+1])
    @inbounds tr.mx[k] = max(tr.mx[2k], tr.mx[2k+1])
    return tr
end

function seg_add!(tr::SegTree, a, b, v, k=1, lo=1, hi=tr.T)
    (b < lo || a > hi) && return
    @inbounds if a <= lo && hi <= b
        tr.mn[k] += v
        tr.mx[k] += v
        tr.add[k] += v
        return
    end
    m = (lo + hi) >>> 1
    seg_add!(tr, a, b, v, 2k, lo, m)
    seg_add!(tr, a, b, v, 2k + 1, m + 1, hi)
    @inbounds tr.mn[k] = min(tr.mn[2k], tr.mn[2k+1]) + tr.add[k]
    @inbounds tr.mx[k] = max(tr.mx[2k], tr.mx[2k+1]) + tr.add[k]
    return
end

function seg_minmax(tr::SegTree, a, b, k=1, lo=1, hi=tr.T)
    (b < lo || a > hi) && return (Inf, -Inf)
    @inbounds (a <= lo && hi <= b) && return (tr.mn[k], tr.mx[k])
    m = (lo + hi) >>> 1
    l1, h1 = seg_minmax(tr, a, b, 2k, lo, m)
    l2, h2 = seg_minmax(tr, a, b, 2k + 1, m + 1, hi)
    @inbounds d = tr.add[k]
    return (min(l1, l2) + d, max(h1, h2) + d)
end

"Minimum and maximum over the cyclic instants t1+1 .. t2 (t1 != t2)."
function cyc_minmax(tr::SegTree, t1, t2)
    T = tr.T
    if t2 > t1
        return seg_minmax(tr, t1 + 1, t2)
    else
        l1, h1 = seg_minmax(tr, t1 + 1, T)
        l2, h2 = seg_minmax(tr, 1, t2)
        return (min(l1, l2), max(h1, h2))
    end
end
function cyc_add!(tr::SegTree, t1, t2, v)
    if t2 > t1
        seg_add!(tr, t1 + 1, t2, v)
    else
        seg_add!(tr, t1 + 1, tr.T, v)
        seg_add!(tr, 1, t2, v)
    end
    return
end

"""
One random-pair move (release up by D at t1, down at t2). `tr` holds the current stored energy of unit q and is
updated, as are p and the followers; `st.e` is NOT updated (the sweep writes it once at its end).
"""
function move_rpairtime!(rng, ws::Workspace, tr::SegTree, s::System, st::State, q, t1, t2, β)
    ws.pos_step[1] = t1
    ws.pos_step[2] = t2
    g1, g2 = gather_twin!(ws, s, st, q, 2)
    (g1 != 0 && g2 != 0) || return 0.0
    lo, hi = twin_range(ws, g1, g2)
    mn, mx = cyc_minmax(tr, t1, t2)
    lo = max(lo, mx - s.Emax[q])
    hi = min(hi, mn)
    hi - lo > 1e-12 || return 0.0
    m = 1e-10 * (hi - lo)
    E, ok = slice_draw(rng, ws, E -> begin
                           J, c = eval_twin_parts(ws, g1, g2, 2, E)
                           J == -Inf ? -Inf : J - β * c
                       end, min(lo + m, 0.0), max(hi - m, 0.0))
    (ok && E != 0) || return 0.0
    eval_twin_parts(ws, g1, g2, 2, E)          # leave xn at the drawn E
    D = commit_pairsteps!(ws, st, q)
    cyc_add!(tr, t1, t2, -D)
    return D
end

"Write releases and followers of the two steps; returns D, the change of the release at t1."
function commit_pairsteps!(ws::Workspace, st::State, q)
    @inbounds for i in 1:2
        k = ws.pos_slot[i]
        st.p[q, ws.pos_step[i]] = ws.xn[k]
        g = ws.pos_group[i]
        for j in ws.g1[g]:ws.g2[g]
            st.x[ws.id[j], ws.pos_step[i]] = ws.xn[j]
        end
    end
    return ws.delta[1]
end

"""
`ndraw` random pairs per storage unit (ndraw = T: O(T log T) per sweep). dyadic: separation 2^k with k uniform on
0 .. floor(log2(T/2)); otherwise uniform. O(T) to build the tree and to write the energies back.
"""
function sweep_rtime!(rng, ws::Workspace, tr::SegTree, s::System, st::State, β; ndraw=s.T, dyadic=false)
    T = s.T
    kmax = floor(Int, log2(max(T ÷ 2, 1)))
    for q in 1:nstore(s)
        seg_build!(tr, view(st.e, q, :))
        for _ in 1:ndraw
            t1 = rand(rng, 1:T)
            sep = dyadic ? 1 << rand(rng, 0:kmax) : rand(rng, 1:T-1)
            t2 = mod1(t1 + sep, T)
            move_rpairtime!(rng, ws, tr, s, st, q, t1, t2, β)
        end
        for t in 1:T
            st.e[q, t] = seg_minmax(tr, t, t)[1]
        end
    end
    return
end

# ---- the sampler's follower rules on the same random pairs (controls, R3r) ----

"""
`ndraw` random pairs per store with a restricted follower:
* share = true: the sampler's :slong compensation: the node's generators (not shedding, dumping) at each of the two
  steps scale together (shares preserved), Jacobian ((P -+ D)/P)^(n-1); shed and dump stay. Without the sampler's
  residual branch at zero generation (D is restricted to keep P > 0).
* share = false: only the most expensive generator (gas) follows: cost-flat, a uniform draw on its room.
"""
function sweep_rfollow!(rng, ws::Workspace, tr::SegTree, s::System, st::State, β; share, ndraw=s.T)
    T = s.T
    for q in 1:nstore(s)
        us = s.node_units[s.snode[q]]
        gens = us[1:end-2]
        gas = gens[argmax(s.ucost[gens])]
        seg_build!(tr, view(st.e, q, :))
        for _ in 1:ndraw
            t1 = rand(rng, 1:T)
            t2 = mod1(t1 + rand(rng, 1:T-1), T)
            x, p = st.x, st.p
            lo = max(s.splo[q] - p[q, t1], p[q, t2] - s.sphi[q])
            hi = min(s.sphi[q] - p[q, t1], p[q, t2] - s.splo[q])
            mn, mx = cyc_minmax(tr, t1, t2)
            lo = max(lo, mx - s.Emax[q])
            hi = min(hi, mn)
            if !share
                lo = max(lo, x[gas, t1] - s.uhi[gas, t1], s.ulo[gas, t2] - x[gas, t2])
                hi = min(hi, x[gas, t1] - s.ulo[gas, t1], s.uhi[gas, t2] - x[gas, t2])
                hi - lo > 1e-12 || continue
                D = lo + (hi - lo) * rand(rng)
                x[gas, t1] -= D
                x[gas, t2] += D
            else
                P1 = P2 = C1 = C2 = 0.0
                n1 = n2 = 0
                r1 = r2 = Inf                      # largest factor allowed by the capacities
                for u in gens
                    a, b = x[u, t1], x[u, t2]
                    if a > 0
                        P1 += a; C1 += s.ucost[u] * a; n1 += 1; r1 = min(r1, s.uhi[u, t1] / a)
                    end
                    if b > 0
                        P2 += b; C2 += s.ucost[u] * b; n2 += 1; r2 = min(r2, s.uhi[u, t2] / b)
                    end
                end
                (P1 > 0 && P2 > 0) || continue
                lo = max(lo, P1 * (1 - r1), -P2 * (1 - 1e-12))
                hi = min(hi, P1 * (1 - 1e-12), P2 * (r2 - 1))
                lo, hi = min(lo, 0.0), max(hi, 0.0)
                hi - lo > 1e-9 || continue
                g = D -> (n1 - 1) * log1p(-D / P1) + (n2 - 1) * log1p(D / P2) - β * D * (C2 / P2 - C1 / P1)
                D, ok = slice_draw(rng, ws, g, lo, hi)
                (ok && D != 0) || continue
                for u in gens
                    x[u, t1] *= 1 - D / P1
                    x[u, t2] *= 1 + D / P2
                end
            end
            p[q, t1] += D
            p[q, t2] -= D
            cyc_add!(tr, t1, t2, -D)
        end
        for t in 1:T
            st.e[q, t] = seg_minmax(tr, t, t)[1]
        end
    end
    return
end
