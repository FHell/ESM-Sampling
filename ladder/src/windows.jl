# Flat tilt windows: unit windows at one step (R0, R1; scell on a chain, R4) and twin (storage in time, R2, R3).
# Each has prepare (gather slots), eval (E -> log density), commit; the move draws E by a slice.

# ---- scell / unit windows: units ord[i1] up by E, ord[i2] down by E, flows following on the chain ----

function prep_cell!(ws::Workspace, s::System, st::State, ord, i1, i2, t)
    reset!(ws)
    for half in (i1, i2)
        first = ws.n + 1
        @inbounds for i in half
            u = ord[i]
            add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
        end
        close_group!(ws, first)
    end
    return ws.ng == 2
end

"Range of E."
function cell_range(ws::Workspace)
    L1, U1 = group_box(ws, 1)
    L2, U2 = group_box(ws, 2)
    lo = max(L1 - ws.gS[1], ws.gS[2] - U2)
    hi = min(U1 - ws.gS[1], ws.gS[2] - L2)
    return lo, hi
end

"Line limits inside the window (slots are ordered by trunk position)."
function flows_ok(ws::Workspace, s::System, st::State, t)
    return walk_flows((l, d) -> @inbounds(abs(st.f[l, t] + d) <= s.lcap[l]), i -> @inbounds(ws.xn[i] - ws.x0[i]), s, ws.id, ws.n)
end

"Log density (Jacobian - beta cost) after the move by E; also the log-Jacobian in `eval_cell_logJ`."
function eval_cell_logJ(ws::Workspace, E)
    J1 = tilt!(ws, 1, E)
    J1 == -Inf && return -Inf
    J2 = tilt!(ws, 2, -E)
    return J1 + J2
end

function eval_cell(ws::Workspace, s::System, st::State, t, β, E)
    J = eval_cell_logJ(ws, E)
    J == -Inf && return -Inf
    nlines(s) > 0 && !flows_ok(ws, s, st, t) && return -Inf
    return J - β * (group_cost(ws, 1) + group_cost(ws, 2))
end

function commit_cell!(ws::Workspace, s::System, st::State, t)
    if nlines(s) > 0
        walk_flows((l, d) -> (@inbounds(st.f[l, t] += d); true), i -> @inbounds(ws.xn[i] - ws.x0[i]), s, ws.id, ws.n)
    end
    @inbounds for i in 1:ws.n
        st.x[ws.id[i], t] = ws.xn[i]
    end
    return
end

function move_cell!(rng, ws::Workspace, s::System, st::State, ord, i1, i2, t, β)
    (isempty(i1) || isempty(i2)) && return 0.0
    prep_cell!(ws, s, st, ord, i1, i2, t) || return 0.0
    lo, hi = cell_range(ws)
    hi - lo > 1e-12 || return 0.0
    m = 1e-10 * (hi - lo)
    E, ok = slice_draw(rng, ws, E -> eval_cell(ws, s, st, t, β, E), min(lo + m, 0.0), max(hi - m, 0.0))
    (ok && E != 0) || return 0.0
    commit_cell!(ws, s, st, t)
    return E
end

"""
Dyadic windows w = 2, 4, ..., over the positions 1:M with a random offset per level. Cyclic (no lines) or clipped
(chain). kind = :tilt or :add. Cost O(M log M).
"""
function sweep_cells!(rng, ws::Workspace, s::System, st::State, ord::Vector{Int}, cyc::Vector{Int}, t, β, kind::Symbol)
    M = length(ord)
    clipped = nlines(s) > 0
    w = 2
    while w <= M
        o = rand(rng, 0:w-1)
        h = w ÷ 2
        if clipped
            a = o - w
            while a < M
                i1 = max(a + 1, 1):min(a + h, M)
                i2 = max(a + h + 1, 1):min(a + w, M)
                if !isempty(i1) && !isempty(i2)
                    kind === :add ? addwin_units!(rng, s, st, ord, i1, i2, t, β) : move_cell!(rng, ws, s, st, ord, i1, i2, t, β)
                end
                a += w
            end
        else
            # cyc is ord repeated twice: a cyclic window is a plain range
            for a in 0:w:M-1
                i1 = (o+a+1):(o+a+h)
                i2 = (o+a+h+1):(o+a+w)
                kind === :add ? addwin_units!(rng, s, st, cyc, i1, i2, t, β) : move_cell!(rng, ws, s, st, cyc, i1, i2, t, β)
            end
        end
        w *= 2
    end
    return
end

# ---- twin: storage q, window of cyclic steps o+1..o+w, the node's units following by a nested tilt ----

"""
Gather: per window step one follower group (the node's active units) and the release slot, whose box is the power
box cut by what the followers can take: [n - sum h_F, n - sum l_F], n = p + sum_F x (constant along the move).
The release slots of each half form a group. Returns false if a half is frozen.
"""
function prep_twin!(ws::Workspace, s::System, st::State, q, o, w)
    T = s.T
    @inbounds for i in 1:w
        ws.pos_step[i] = mod1(o + i, T)
    end
    return gather_twin!(ws, s, st, q, w)
end

"The groups of the steps `ws.pos_step[1:w]` (first half up, second half down)."
function gather_twin!(ws::Workspace, s::System, st::State, q, w)
    reset!(ws)
    us = s.node_units[s.snode[q]]
    # followers first
    @inbounds for i in 1:w
        t = ws.pos_step[i]
        first = ws.n + 1
        for u in us
            add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
        end
        ws.pos_group[i] = close_group!(ws, first)
    end
    h = w ÷ 2
    ng1 = ws.ng
    halves = (0, 0)
    for half in 1:2
        first = ws.n + 1
        @inbounds for i in (half == 1 ? (1:h) : (h+1:w))
            t = ws.pos_step[i]
            g = ws.pos_group[i]
            ws.pos_slot[i] = 0
            g == 0 && continue
            L, U = group_box(ws, g)
            p = st.p[q, t]
            n = p + ws.gS[g]
            ws.pos_slot[i] = add_slot!(ws, p, max(s.splo[q], n - U), min(s.sphi[q], n - L), 0.0, q)
        end
        gg = close_group!(ws, first)
        halves = half == 1 ? (gg, 0) : (halves[1], gg)
    end
    return halves
end

function twin_range(ws::Workspace, g1, g2)
    L1, U1 = group_box(ws, g1)
    L2, U2 = group_box(ws, g2)
    return max(L1 - ws.gS[g1], ws.gS[g2] - U2), min(U1 - ws.gS[g1], ws.gS[g2] - L2)
end

"Apply E: release halves tilted by +-E, followers by -delta at every step. Returns (logJ, follower cost)."
function eval_twin_parts(ws::Workspace, g1, g2, w, E)
    J = tilt!(ws, g1, E)
    J == -Inf && return -Inf, 0.0
    J2 = tilt!(ws, g2, -E)
    J2 == -Inf && return -Inf, 0.0
    J += J2
    c = 0.0
    @inbounds for i in 1:w
        k = ws.pos_slot[i]
        d = k == 0 ? 0.0 : ws.xn[k] - ws.x0[k]
        ws.delta[i] = d
        g = ws.pos_group[i]
        g == 0 && continue
        JF = tilt!(ws, g, -d)
        JF == -Inf && return -Inf, 0.0
        J += JF
        c += group_cost(ws, g)
    end
    return J, c
end

function soc_ok(ws::Workspace, s::System, st::State, q, w)
    cum = 0.0
    @inbounds for i in 1:w-1
        cum += ws.delta[i]
        v = st.e[q, ws.pos_step[i+1]] - cum
        0 <= v <= s.Emax[q] || return false
    end
    return true
end

function eval_twin(ws::Workspace, s::System, st::State, q, w, g1, g2, β, E)
    J, c = eval_twin_parts(ws, g1, g2, w, E)
    J == -Inf && return -Inf
    soc_ok(ws, s, st, q, w) || return -Inf
    return J - β * c
end

function commit_twin!(ws::Workspace, s::System, st::State, q, w)
    cum = 0.0
    @inbounds for i in 1:w
        t = ws.pos_step[i]
        k = ws.pos_slot[i]
        k != 0 && (st.p[q, t] = ws.xn[k])
        g = ws.pos_group[i]
        if g != 0
            for j in ws.g1[g]:ws.g2[g]
                st.x[ws.id[j], t] = ws.xn[j]
            end
        end
        if i < w
            cum += ws.delta[i]
            st.e[q, ws.pos_step[i+1]] -= cum
        end
    end
    return
end

function move_twin!(rng, ws::Workspace, s::System, st::State, q, o, w, β)
    g1, g2 = prep_twin!(ws, s, st, q, o, w)
    (g1 != 0 && g2 != 0) || return 0.0
    lo, hi = twin_range(ws, g1, g2)
    hi - lo > 1e-12 || return 0.0
    m = 1e-10 * (hi - lo)
    E, ok = slice_draw(rng, ws, E -> eval_twin(ws, s, st, q, w, g1, g2, β, E), min(lo + m, 0.0), max(hi - m, 0.0))
    (ok && E != 0) || return 0.0
    commit_twin!(ws, s, st, q, w)
    return E
end

"Window lengths: 2, 4, ... below T, then T rounded down to even (T itself for a power of two)."
function twin_widths(T)
    ws = Int[]
    w = 2
    while w < T
        push!(ws, w)
        w *= 2
    end
    push!(ws, 2 * (T ÷ 2))
    return ws
end

"""
Dyadic windows in time, random cyclic offset per level. For T not a power of two the windows of one level cover the
cycle with an overlap (every move is exact on its own, the order is state independent).
"""
function sweep_twin!(rng, ws::Workspace, s::System, st::State, β, kind::Symbol)
    T = s.T
    for q in 1:nstore(s)
        for w in twin_widths(T)
            o = rand(rng, 0:T-1)
            for a in 0:w:T-1
                if kind === :add
                    addwin_store!(rng, s, st, q, rand(rng, gas_units(s, s.snode[q])), o + a, w, β)
                else
                    move_twin!(rng, ws, s, st, q, o + a, w, β)
                end
            end
        end
    end
    return
end

"The node's units without shedding and dumping (by convention the last two units of a storage node)."
gas_units(s::System, n) = @view s.node_units[n][1:max(1, length(s.node_units[n]) - 2)]
