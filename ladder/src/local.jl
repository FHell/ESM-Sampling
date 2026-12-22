# Local and control moves: pair (neighbour exchange of a conserved sum), rpair (random partners), level, addwin.

"x_a += D, x_b -= D at step t (same node): exact truncated-exponential draw."
function pair_units!(rng, s::System, st::State, a, b, t, β)
    x = st.x
    @inbounds begin
        lo = max(s.ulo[a, t] - x[a, t], x[b, t] - s.uhi[b, t])
        hi = min(s.uhi[a, t] - x[a, t], x[b, t] - s.ulo[b, t])
        hi > lo || return
        D = trunc_exp(rng, β * (s.ucost[a] - s.ucost[b]), lo, hi)
        x[a, t] += D
        x[b, t] -= D
    end
    return
end

"Exchange across line n at step t: unit a at its from-node up, unit b at its to-node down, flow up."
function pair_line!(rng, s::System, st::State, a, b, n, t, β)
    x = st.x
    @inbounds begin
        lo = max(s.ulo[a, t] - x[a, t], x[b, t] - s.uhi[b, t], -s.lcap[n] - st.f[n, t])
        hi = min(s.uhi[a, t] - x[a, t], x[b, t] - s.ulo[b, t], s.lcap[n] - st.f[n, t])
        hi > lo || return
        D = trunc_exp(rng, β * (s.ucost[a] - s.ucost[b]), lo, hi)
        x[a, t] += D
        x[b, t] -= D
        st.f[n, t] += D
    end
    return
end

"Storage q: release up at step t, down at t+1; unit g of the node follows."
function pair_store!(rng, s::System, st::State, q, g, t, β)
    t1 = mod1(t + 1, s.T)
    x, p, e = st.x, st.p, st.e
    @inbounds begin
        lo = max(s.splo[q] - p[q, t], p[q, t1] - s.sphi[q], x[g, t] - s.uhi[g, t], s.ulo[g, t1] - x[g, t1], e[q, t1] - s.Emax[q])
        hi = min(s.sphi[q] - p[q, t], p[q, t1] - s.splo[q], x[g, t] - s.ulo[g, t], s.uhi[g, t1] - x[g, t1], e[q, t1])
        hi > lo || return
        D = trunc_exp(rng, β * s.ucost[g] * (-1 + 1), lo, hi)     # the follower's cost cancels between the two steps
        p[q, t] += D
        p[q, t1] -= D
        x[g, t] -= D
        x[g, t1] += D
        e[q, t1] -= D
    end
    return
end

"Smoother sweep: O(TN) pair moves."
function sweep_pair!(rng, s::System, st::State, β)
    T = s.T
    for t in 1:T, n in 1:s.N
        us = s.node_units[n]
        m = length(us)
        if m >= 2
            o = rand(rng, 0:1)
            for i in (1+o):2:m                       # ring neighbours, both parities
                pair_units!(rng, s, st, us[i], us[mod1(i + 1, m)], t, β)
            end
            for i in (2-o):2:m
                pair_units!(rng, s, st, us[i], us[mod1(i + 1, m)], t, β)
            end
        end
    end
    nl = nlines(s)
    if nl > 0
        for t in 1:T
            o = rand(rng, 0:1)
            for par in 0:1, l in (1+xor(o, par)):2:nl
                pair_line!(rng, s, st, rand(rng, s.node_units[s.lfrom[l]]), rand(rng, s.node_units[s.lto[l]]), l, t, β)
            end
        end
    end
    for q in 1:nstore(s)
        us = s.node_units[s.snode[q]]
        o = rand(rng, 0:1)
        for par in 0:1, t in (1+xor(o, par)):2:T
            pair_store!(rng, s, st, q, rand(rng, us), t, β)
        end
    end
    return
end

"Random partners among the units of each node (control)."
function sweep_rpair!(rng, s::System, st::State, β)
    for t in 1:s.T, n in 1:s.N
        us = s.node_units[n]
        for _ in 1:length(us)
            a = rand(rng, us)
            b = rand(rng, us)
            a != b && pair_units!(rng, s, st, a, b, t, β)
        end
    end
    return
end

"Uniform shift of each storage's stored energy within its room."
function sweep_level!(rng, s::System, st::State)
    for q in 1:nstore(s)
        mn = Inf
        mx = -Inf
        @inbounds for t in 1:s.T
            v = st.e[q, t]
            mn = min(mn, v)
            mx = max(mx, v)
        end
        lo, hi = -mn, s.Emax[q] - mx
        hi > lo || continue
        c = lo + (hi - lo) * rand(rng)
        @inbounds for t in 1:s.T
            st.e[q, t] += c
        end
    end
    return
end

# ---- additive dyadic windows (E36), the control expected to fail ----

"Additive window over the units list `ord` (sorted by node) at step t: positions i1 up by E/m1 each, i2 down."
function addwin_units!(rng, s::System, st::State, ord, i1, i2, t, β)
    m1, m2 = length(i1), length(i2)
    (m1 > 0 && m2 > 0) || return
    lo, hi = -Inf, Inf
    k = 0.0
    for (half, m, sg) in ((i1, m1, 1.0), (i2, m2, -1.0))
        @inbounds for i in half
            u = ord[i]
            d = sg / m                                  # dx_u / dE
            x = st.x[u, t]
            a, b = (s.ulo[u, t] - x) / d, (s.uhi[u, t] - x) / d
            lo = max(lo, min(a, b))
            hi = min(hi, max(a, b))
            k += s.ucost[u] * d
        end
    end
    lines = nlines(s) > 0
    ids = view(ord, first(i1):last(i2))               # the two halves are contiguous
    coef = i -> i <= m1 ? 1 / m1 : -1 / m2
    if lines
        bnd = Ref((lo, hi))
        walk_flows(coef, s, ids, m1 + m2) do l, c
            if abs(c) > 1e-12
                a, b = (-s.lcap[l] - st.f[l, t]) / c, (s.lcap[l] - st.f[l, t]) / c
                bnd[] = (max(bnd[][1], min(a, b)), min(bnd[][2], max(a, b)))
            end
            true
        end
        lo, hi = bnd[]
    end
    (hi > lo && lo <= 0 <= hi) || return
    E = trunc_exp(rng, β * k, lo, hi)
    for (half, m, sg) in ((i1, m1, 1.0), (i2, m2, -1.0))
        @inbounds for i in half
            st.x[ord[i], t] += sg * E / m
        end
    end
    lines && walk_flows((l, c) -> (st.f[l, t] += E * c; true), coef, s, ids, m1 + m2)
    return
end

"Additive window on storage q over cyclic steps o+1 .. o+w; unit g follows."
function addwin_store!(rng, s::System, st::State, q, g, o, w, β)
    h = w ÷ 2
    T = s.T
    lo, hi = -Inf, Inf
    k = 0.0
    cum = 0.0                                     # d(sum of release up to here)/dE
    @inbounds for i in 1:w
        t = mod1(o + i, T)
        d = i <= h ? 1 / h : -1 / h
        for (v, l, u, dd) in ((st.p[q, t], s.splo[q], s.sphi[q], d), (st.x[g, t], s.ulo[g, t], s.uhi[g, t], -d))
            a, b = (l - v) / dd, (u - v) / dd
            lo = max(lo, min(a, b))
            hi = min(hi, max(a, b))
        end
        k -= s.ucost[g] * d
        cum += d
        if i < w
            t1 = mod1(o + i + 1, T)              # e at t1 changes by -cum*E
            lo = max(lo, (st.e[q, t1] - s.Emax[q]) / cum)
            hi = min(hi, st.e[q, t1] / cum)
        end
    end
    (hi > lo && lo <= 0 <= hi) || return
    E = trunc_exp(rng, β * k, lo, hi)
    cum = 0.0
    @inbounds for i in 1:w
        t = mod1(o + i, T)
        d = i <= h ? E / h : -E / h
        st.p[q, t] += d
        st.x[g, t] -= d
        cum += d
        i < w && (st.e[q, mod1(o + i + 1, T)] -= cum)
    end
    return
end
