# Nested scell on a chain, one step. Cell pair A = nodes a..m, B = nodes m+1..b (the flows entering a and leaving b are
# held). Each half is a path tree rooted at the A-B interface: at node i the tilt group is its units plus ONE slot, the
# export of the subtree behind it (A: f[i-1]; B: -f[i]).
#
# Derivation. Node balance gives (export of subtree at i) = sum(units_i) + child - d_i (child = export of the subtree
# one node further out). The export of a subtree crosses a single variable line, so its box
#     [-F, F]  intersect  (range of the group one level further out - d)
# is built bottom-up from constants of the move only (unit bounds, loads, line limits, the held outer flow): it does
# not depend on E. The move: the A-B flow is raised by E; at the root the group (units + child slot) is tilted to its
# total + E, which changes the child export by delta; the next group is tilted to its total + delta; and so on.
# Coordinates: the root group's participants (which include the child export, i.e. the child's total), then the child's
# participants at fixed total, and so on. The map is triangular in these coordinates, and the diagonal block of level k
# is the tilt of a group with shifted total at fixed shift, whose determinant in (all but one participant) equals the
# determinant of the full tilt, exp(J_k(delta_k) - J_k(0)) (in the coordinates (total, differences of z) the tilt only
# translates the total). Hence log|det| = sum over groups of J_k(delta_k) - J_k(0). Boxes constant and logit shifts
# composing, the moves form a one-parameter group, so drawing E with density pi * |det| is invariant.
#
# Frozen participants (on their box) keep their value; a frozen child export freezes the totals further out.
#
# Comb: trunk node j has a second child, its tooth, a leaf subtree behind its own line: one more slot (value = the
# tooth's export -f, box as above) whose units follow by their own tilt. Cells are trunk segments with their teeth.

mutable struct Tree
    nodeA::Vector{Int}    # nodes from the root outward
    nodeB::Vector{Int}
    grp::Vector{Int}      # per node: group index (0 = all frozen)
    child::Vector{Int}    # per node: slot of the child export (0 = frozen or none)
    tgrp::Vector{Int}     # per trunk node: group of its tooth's units (0 = none)
    tslot::Vector{Int}    # per trunk node: slot of the tooth export (0 = none or frozen)
    nA::Int
    nB::Int
end
Tree(N) = Tree(zeros(Int, N), zeros(Int, N), zeros(Int, N), zeros(Int, N), zeros(Int, N), zeros(Int, N), 0, 0)

"Build one side from the leaf (outer end) to the root. side=1: A (a..m), side=2: B (m+1..b)."
function prep_side!(ws::Workspace, tr::Tree, s::System, st::State, t, nodes, side)
    # export of the subtree rooted at node i toward the interface
    M = ntrunk(s)
    exp_of(i) = side == 1 ? (i < M ? st.f[i, t] : 0.0) : (i > 1 ? -st.f[i-1, t] : 0.0)
    line_of(i) = side == 1 ? i : i - 1          # the line carrying that export
    root_first = side == 1
    L = 0.0      # range of the child's export
    U = 0.0
    has_child = false
    prev = 0
    seq = root_first ? (first(nodes):last(nodes)) : (last(nodes):-1:first(nodes))   # leaf -> root
    for i in seq
        frozen = 0.0
        tr.tgrp[i] = 0
        tr.tslot[i] = 0
        tv = tl = tu = 0.0
        if s.teeth > 0
            node = s.teeth + i
            line = s.teeth - 1 + i
            tf = 0.0
            first_tooth = ws.n + 1
            for u in s.node_units[node]
                k = add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
                k == 0 && (tf += st.x[u, t])
            end
            g = close_group!(ws, first_tooth)
            tr.tgrp[i] = g
            tv = -st.f[line, t]
            if g != 0
                l, u = group_box(ws, g)
                F = s.lcap[line]
                tl = max(-F, l + tf - s.load[node, t])
                tu = min(F, u + tf - s.load[node, t])
            end
        end
        first_slot = ws.n + 1
        if s.teeth > 0
            k = tr.tgrp[i] == 0 ? 0 : add_slot!(ws, tv, tl, tu, 0.0, -(s.N + s.teeth + i))
            tr.tslot[i] = k
            k == 0 && (frozen += tv)
        end
        # child slot
        tr.child[i] = 0
        childnode = side == 1 ? i - 1 : i + 1
        if 1 <= childnode <= M
            v = exp_of(childnode)
            if has_child
                F = s.lcap[line_of(childnode)]
                k = add_slot!(ws, v, max(-F, L), min(F, U), 0.0, -childnode)
                tr.child[i] = k
                k == 0 && (frozen += v)
            else
                frozen += v                     # the held flow at the outer end
            end
        end
        for u in s.node_units[i]
            k = add_slot!(ws, st.x[u, t], s.ulo[u, t], s.uhi[u, t], s.ucost[u], u)
            k == 0 && (frozen += st.x[u, t])
        end
        g = close_group!(ws, first_slot)
        tr.grp[i] = g
        if g == 0
            L = U = frozen - s.load[i, t]
        else
            l, u = group_box(ws, g)
            L = l + frozen - s.load[i, t]
            U = u + frozen - s.load[i, t]
        end
        has_child = true
    end
    return
end

"Prepare the cell pair (a..m | m+1..b). Returns (lo, hi) of E."
function prep_nested!(ws::Workspace, tr::Tree, s::System, st::State, t, a, m, b)
    reset!(ws)
    tr.nA = 0
    for i in m:-1:a
        tr.nodeA[tr.nA+=1] = i
    end
    tr.nB = 0
    for i in m+1:b
        tr.nodeB[tr.nB+=1] = i
    end
    prep_side!(ws, tr, s, st, t, a:m, 1)
    prep_side!(ws, tr, s, st, t, m+1:b, 2)
    gA, gB = tr.grp[m], tr.grp[m+1]
    (gA != 0 && gB != 0) || return (0.0, 0.0)
    LA, UA = group_box(ws, gA)
    LB, UB = group_box(ws, gB)
    F, f = s.lcap[m], st.f[m, t]
    lo = max(LA - ws.gS[gA], ws.gS[gB] - UB, -F - f)
    hi = min(UA - ws.gS[gA], ws.gS[gB] - LB, F - f)
    return (lo, hi)
end

"Tilt down one side; returns (logJ, cost)."
function eval_side(ws::Workspace, tr::Tree, nodes, n, E)
    J = 0.0
    c = 0.0
    d = E
    @inbounds for k in 1:n
        i = nodes[k]
        g = tr.grp[i]
        if g == 0
            d == 0 || return -Inf, 0.0
            continue
        end
        Jg = tilt!(ws, g, d)
        Jg == -Inf && return -Inf, 0.0
        J += Jg
        c += group_cost(ws, g)               # child slots carry zero cost
        ts = tr.tslot[i]
        if ts != 0
            h = tr.tgrp[i]
            Jt = tilt!(ws, h, ws.xn[ts] - ws.x0[ts])
            Jt == -Inf && return -Inf, 0.0
            J += Jt
            c += group_cost(ws, h)
        end
        ch = tr.child[i]
        d = ch == 0 ? 0.0 : ws.xn[ch] - ws.x0[ch]
    end
    return J, c
end

function eval_nested_parts(ws::Workspace, tr::Tree, E)
    J1, c1 = eval_side(ws, tr, tr.nodeA, tr.nA, E)
    J1 == -Inf && return -Inf, 0.0
    J2, c2 = eval_side(ws, tr, tr.nodeB, tr.nB, -E)
    J2 == -Inf && return -Inf, 0.0
    return J1 + J2, c1 + c2
end

function commit_nested!(ws::Workspace, tr::Tree, s::System, st::State, t, m, E)
    st.f[m, t] += E
    for side in 1:2
        nodes, n = side == 1 ? (tr.nodeA, tr.nA) : (tr.nodeB, tr.nB)
        for k in 1:n
            i = nodes[k]
            g = tr.grp[i]
            g == 0 && continue
            if tr.tslot[i] != 0
                h = tr.tgrp[i]
                for j in ws.g1[h]:ws.g2[h]
                    st.x[ws.id[j], t] = ws.xn[j]
                end
            end
            for j in ws.g1[g]:ws.g2[g]
                id = ws.id[j]
                if id > 0
                    st.x[id, t] = ws.xn[j]
                elseif id < -s.N
                    st.f[-id-s.N-1, t] = -ws.xn[j]        # tooth line: id = -(N + teeth + i), line teeth - 1 + i
                else
                    c = -id
                    if side == 1
                        st.f[c, t] = ws.xn[j]
                    else
                        st.f[c-1, t] = -ws.xn[j]
                    end
                end
            end
        end
    end
    return
end

function move_nested!(rng, ws::Workspace, tr::Tree, s::System, st::State, t, a, m, b, β)
    lo, hi = prep_nested!(ws, tr, s, st, t, a, m, b)
    hi - lo > 1e-12 || return 0.0
    mg = 1e-10 * (hi - lo)
    f = E -> begin
        J, c = eval_nested_parts(ws, tr, E)
        J == -Inf ? -Inf : J - β * c
    end
    E, ok = slice_draw(rng, ws, f, min(lo + mg, 0.0), max(hi - mg, 0.0))
    (ok && E != 0) || return 0.0
    commit_nested!(ws, tr, s, st, t, m, E)
    return E
end

"Dyadic node cells with random (clipped) offsets. Cost O(units log N)."
function sweep_nested!(rng, ws::Workspace, tr::Tree, s::System, st::State, t, β)
    N = ntrunk(s)
    w = 2
    while w <= N
        o = rand(rng, 0:w-1)
        h = w ÷ 2
        a = o - w
        while a < N
            lo, m, hi = max(a + 1, 1), a + h, min(a + w, N)
            if lo <= m < hi
                move_nested!(rng, ws, tr, s, st, t, lo, m, hi, β)
            end
            a += w
        end
        w *= 2
    end
    return
end
