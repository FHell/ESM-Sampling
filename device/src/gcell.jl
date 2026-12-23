# Gas-only tilt exchanges between the two halves of a cell of nodes (`:gcell`), array form on host node arrays (C chains),
# the ground truth of a possible device version. Not scheduled in any driver. Models without line and link losses only.
# Check: device/scripts/gcell_check.jl; test: device/test/test_gcell.jl.
#
# Cells: a fixed binary tree over the nodes (`gas_tree`: greedy merges of neighbouring clusters, smallest first, inside the
# finest partition level of the model first (countries), then along lines, then along links, so cells are connected where
# the network allows). One draw: one internal cell with children A and B, one step τ. The gas units of A gain E MW in
# total and those of B lose E, each child by ONE common shift of the logits z = logit y of its utilizations (the tilt of
# ladder/src/tilt.jl). Only units strictly inside their box take part (0 < y < 1); a tilt keeps them inside, so the set of
# movable units is the same before and after the move and at every E. A child without a movable unit: no move.
#
# Flows follow the injection changes Δp by a fixed linear operator, so every nodal residual is unchanged:
#   global cells  per AC component the DC solve of the whole component (one node pinned); a component with a net injection
#                 sends it over one link towards the reference component (drawn per component, without looking at the
#                 state), as the templates of gpair.jl do.
#   local cells   (inside one component, depth ≥ d0) the solve on the domain D = cell + `halo` line hops with Δθ = 0
#                 outside D. The flow change that leaves D arrives at the ring nodes (outside D, one line from D); the gas
#                 unit of each ring node takes it (y + q/κ, a translation; beyond the box the node's residual takes what the
#                 clamped output does not — the soft walls of the linear moves; a node without a gas unit: the residual).
#
# Measure and invariance. In the coordinates (S_A = Σ_A κy, shape of A; S_B, shape of B; c = κ y_ring − q(x_cell); θ − Gp,
# u − Hp; rest) with x = κ y the state volume is Π (w_A,i / W_A) (w_B,i / W_B) dS d(shape) …, w_i = κ_i y_i (1 − y_i),
# W = Σ w_i: the draw moves (S_A, S_B) by (+E, −E) at fixed everything else. The followers' translation and the flows are
# a triangular shear in these coordinates (they are functions of x_cell only), Jacobian 1. So the density of E on the
# orbit is exp(J(E) − β F(E)) with J = Σ_{A,B} (Σ log w_i − log W) (its value at E = 0 subtracted), F the cost of the
# state at E: generator cost with the vintage split, node balances, line and link overloads. The orbit and the support
# (the open interval of E with both totals reachable) do not depend on the point of the orbit one starts from, and the
# cell, step and links are drawn without looking at the state, so a slice draw (shrinkage from the whole support, valid for
# any density on an interval) leaves exp(−β F) dx invariant. Fixed cell order within a sweep would do as well.
#
# Cost per draw: the tilt O(cell) per slice evaluation; the solve and the lines O(|D| + fill) for a local cell, O(component)
# for a global one. A sweep (every internal cell once per step): global cells are the d0 top levels and the cells across AC
# components (a bounded number for a given grid), O(T N log N); local cells Σ |D| = O(T N log N) on a balanced tree with a
# planar grid. With d0 = typemax every cell is global: O(T N²) (the quality test).

struct GDom
    nodes::Vector{Int}                  # free nodes, in the order of the factor's permutation
    L::ML.SparseMatrixCSC{Float64,Int}
    lines::Vector{Int}                  # lines with at least one end among the nodes
end

"Sparse factor of the line Laplacian restricted to `free` (every other node at Δθ = 0)."
function gdom(G::GridTemplates, free::Vector{Int}, N::Int)
    loc = zeros(Int, N)
    foreach(((j, n),) -> loc[n] = j, enumerate(free))
    I_, J_, V_ = Int[], Int[], Float64[]
    lines = Int[]
    for e in eachindex(G.lb)
        ia, ib, w = loc[G.bus0[e]], loc[G.bus1[e]], G.lb[e]
        (ia > 0 || ib > 0) || continue
        push!(lines, e)
        ia > 0 && (push!(I_, ia); push!(J_, ia); push!(V_, w))
        ib > 0 && (push!(I_, ib); push!(J_, ib); push!(V_, w))
        (ia > 0 && ib > 0) && (push!(I_, ia, ib); push!(J_, ib, ia); push!(V_, -w, -w))
    end
    isempty(free) && return GDom(Int[], ML.spzeros(0, 0), lines)
    F = cholesky(Symmetric(ML.sparse(I_, J_, V_, length(free), length(free))))
    return GDom(free[F.p], ML.sparse(F.L), lines)
end

struct GCell
    A::Vector{Int}; B::Vector{Int}      # nodes of the children
    depth::Int
    isglobal::Bool
    doms::Vector{GDom}
    comps::Vector{Int}                  # global: the components that may carry flow, farthest from the reference first
    ends::Vector{Int}                   # global: the nodes at the ends of the links those components may use
    ring::Vector{Int}                   # local: the follower nodes
    ringlines::Vector{Tuple{Int,Int}}   # local: (index into ring, line)
    nD::Int                             # free nodes of the solve
end

"One link out of a component towards the reference component."
struct LinkOpt
    k::Int; near::Int; far::Int; sgn::Float64; farcomp::Int
end

struct GasTree
    cells::Vector{GCell}
    comp::Vector{Int}
    opts::Vector{Vector{LinkOpt}}       # per component (empty: the reference component)
end

"""
The binary tree: merges (A, B) from the leaves up. `ea`: line ends, `ek`: link ends, `levels`: label vectors of the model's
nested partition (coarse → fine).
"""
function gas_merges(N, ea, ek, levels)
    rank(a, b) = count(l -> l[a] != l[b], levels)        # 0: same finest cell of the partition
    edges = [(0, a, b) for (a, b) in ea]
    append!(edges, [(1, a, b) for (a, b) in ek])
    root = collect(1:N)
    members = [[n] for n in 1:N]
    find(i) = (while root[i] != i; i = root[i]; end; i)
    merges = Tuple{Vector{Int},Vector{Int}}[]
    for _ in 1:N-1
        best = (typemax(Int), typemax(Int), typemax(Int), typemax(Int), 0, 0)
        for (kind, a, b) in edges
            i, j = find(a), find(b)
            i == j && continue
            r = kind == 1 ? 1000 : rank(a, b)
            s = length(members[i]) + length(members[j])
            key = (r, s, min(i, j), max(i, j), i, j)
            key < best && (best = key)
        end
        if best[5] == 0                                    # disconnected: the two smallest clusters
            rs = sort(unique(find.(1:N)); by=i -> (length(members[i]), i))
            best = (0, 0, 0, 0, rs[1], rs[2])
        end
        i, j = minmax(best[5], best[6])
        push!(merges, (members[i], members[j]))
        members[i] = vcat(members[i], members[j])
        root[j] = i
    end
    return merges
end

"A random tree: clusters joined along a uniformly drawn line between two of them while there is one, then along links."
function random_merges(rng, N, ea, ek)
    root = collect(1:N)
    members = [[n] for n in 1:N]
    find(i) = (while root[i] != i; i = root[i]; end; i)
    merges = Tuple{Vector{Int},Vector{Int}}[]
    for es in (ea, ek), (a, b) in Random.shuffle(rng, collect(es))
        i, j = find(a), find(b)
        i == j && continue
        push!(merges, (members[i], members[j]))
        members[i] = vcat(members[i], members[j])
        root[j] = i
    end
    length(merges) == N - 1 || error("gcell: the network is not connected")
    return merges
end

"""
The tree with the flow operator of every cell. d0: depth from which a cell inside one component is local; halo: the line
hops of a local cell's domain beyond the cell, a number or a function (neighbour lists, cell nodes) -> hops (`grown_halo`).
"""
function gas_tree(G::GridTemplates, sys, levels; d0::Int=typemax(Int), halo=1, merges=nothing)
    N = sys.N
    GS = ML.GridSolver(sys)
    comp = GS.comp
    nc = maximum(comp)
    ends = collect(zip(G.lbus0, G.lbus1))
    depthc = fill(-1, nc); depthc[comp[1]] = 0
    for d in 0:nc, (a, b) in ends, (x, y) in ((a, b), (b, a))
        depthc[comp[x]] == d && depthc[comp[y]] < 0 && (depthc[comp[y]] = d + 1)
    end
    all(>=(0), depthc) || error("gcell: a component without a path of links to the reference component")
    opts = [LinkOpt[] for _ in 1:nc]
    for (k, (a, b)) in enumerate(ends)
        G.cap[k] > 0 || continue
        for (near, far, sgn) in ((a, b, 1.0), (b, a, -1.0))
            c = comp[near]
            depthc[c] > 0 && depthc[comp[far]] == depthc[c] - 1 && push!(opts[c], LinkOpt(k, near, far, sgn, comp[far]))
        end
    end
    nbr = [Int[] for _ in 1:N]
    for (a, b) in zip(G.bus0, G.bus1)
        push!(nbr[a], b); push!(nbr[b], a)
    end
    compdom = [gdom(G, GS.nodes[c][2:end], N) for c in 1:nc]
    merges === nothing && (merges = gas_merges(N, collect(zip(G.bus0, G.bus1)), ends, levels))
    # depth of every merge from the root
    depth = zeros(Int, length(merges))
    d_of = Dict{Vector{Int},Int}()
    for i in length(merges):-1:1
        A, B = merges[i]
        d = get(d_of, sort(vcat(A, B)), 0)
        depth[i] = d
        d_of[sort(A)] = d + 1; d_of[sort(B)] = d + 1
    end
    cells = GCell[]
    for (i, (A, B)) in enumerate(merges)
        all_ = vcat(A, B)
        cs = unique(comp[all_])
        isglobal = length(cs) > 1 || depth[i] < d0
        D = Set(all_)
        if !isglobal
            front = collect(all_)
            for _ in 1:(halo isa Integer ? halo : halo(nbr, all_))
                front = unique([m for n in front for m in nbr[n] if !(m in D)])
                union!(D, front)
            end
            length(D) == length(GS.nodes[cs[1]]) && (isglobal = true)      # no ring left: the component's solve
        end
        if isglobal
            inv = Set(cs)
            todo = collect(cs)
            while !isempty(todo)
                c = pop!(todo)
                for o in opts[c]
                    o.farcomp in inv || (push!(inv, o.farcomp); push!(todo, o.farcomp))
                end
            end
            comps = sort(collect(inv); by=c -> (-depthc[c], c))
            doms = [compdom[c] for c in comps]
            lends = unique(Int[n for c in comps for o in opts[c] for n in (G.lbus0[o.k], G.lbus1[o.k])])
            push!(cells, GCell(A, B, depth[i], true, doms, comps, lends, Int[], Tuple{Int,Int}[], sum(length(d.nodes) for d in doms)))
        else
            free = sort(collect(D))
            dom = gdom(G, free, N)
            ring = Int[]; rl = Tuple{Int,Int}[]
            for e in dom.lines, (x, y) in ((G.bus0[e], G.bus1[e]), (G.bus1[e], G.bus0[e]))
                (x in D && !(y in D)) || continue
                j = findfirst(==(y), ring)
                j === nothing && (push!(ring, y); j = length(ring))
                push!(rl, (j, e))
            end
            push!(cells, GCell(A, B, depth[i], false, [dom], Int[], Int[], ring, rl, length(free)))
        end
    end
    return GasTree(cells, comp, opts)
end

"Half the cell's extent in line hops (the largest hop distance between two of its nodes), at least one."
function grown_halo(nbr, nodes)
    far = 0
    for a in nodes
        dist = Dict(a => 0); queue = [a]; left = Set(nodes); delete!(left, a)
        while !isempty(queue) && !isempty(left)
            x = popfirst!(queue)
            for y in nbr[x]
                haskey(dist, y) && continue
                dist[y] = dist[x] + 1; push!(queue, y)
                y in left && (delete!(left, y); far = max(far, dist[y]))
            end
        end
    end
    return max(1, cld(far, 2))
end

# ---------------------------------------------------------------------------
# the tilt (ladder/src/tilt.jl)
# ---------------------------------------------------------------------------

@inline function gsig(t)
    if t >= 0
        q = exp(-t); u = 1 / (1 + q); return u, q * u * u
    else
        q = exp(t); u = q / (1 + q); return u, u / (1 + q)
    end
end
@inline glogv(t) = -abs(t) - 2 * log1p(exp(-abs(t)))

function gJ(z, wd, r, a)
    s = 0.0; W = 0.0
    @inbounds for i in r
        t = z[i] + a
        s += glogv(t)
        W += wd[i] * gsig(t)[2]
    end
    return s - log(W)
end

"""
Raise the group r by E MW with one common logit shift: writes the outputs xn[r], returns the log-Jacobian J(E) − J(0)
(−Inf: not reachable, or an output rounds onto its bound). S0 = Σ x0, U = Σ wd, J0 = J at 0.
"""
function gtilt!(xn, z, wd, x0, r, S0, U, J0, E)
    if E == 0.0
        @inbounds for i in r
            xn[i] = x0[i]
        end
        return 0.0
    end
    target = S0 + E
    (target > 0 && target < U) || return -Inf
    if length(r) == 1
        i = first(r)
        xn[i] = target
        return (0 < target / wd[i] < 1) ? 0.0 : -Inf
    end
    lo, hi = -800.0, 800.0
    tol = 1e-13 * U
    W = 0.0
    @inbounds for i in r
        W += wd[i] * gsig(z[i])[2]
    end
    E > 0 ? (lo = 0.0) : (hi = 0.0)
    a = E / W
    (lo < a < hi) || (a = clamp(a, -30.0, 30.0))
    it = 0
    step = hi - lo
    while true                                  # Newton with bisection as the safeguard (rtsafe)
        s = 0.0; W = 0.0
        @inbounds for i in r
            u, v = gsig(z[i] + a)
            s += wd[i] * u
            W += wd[i] * v
        end
        it += 1
        d = s - target
        (abs(d) <= tol || it >= 200) && break
        d > 0 ? (hi = a) : (lo = a)
        an = a - d / W
        prev = step
        if lo < an < hi && 2abs(d) <= abs(prev * W)
            step = an - a; a = an
        else
            step = (hi - lo) / 2; a = lo + step
        end
        hi - lo <= 1e-15 * (1 + abs(a)) && break
    end
    big = first(r); wb = -1.0; s = 0.0; lv = 0.0; W = 0.0
    @inbounds for i in r
        t = z[i] + a
        u, v = gsig(t)
        xn[i] = wd[i] * u
        s += xn[i]
        lv += glogv(t)
        W += wd[i] * v
        wd[i] * v > wb && (wb = wd[i] * v; big = i)
    end
    abs(target - s) <= 1e-8 * U || return -Inf
    @inbounds xn[big] += target - s             # the total to round-off
    @inbounds for i in r
        0 < xn[i] < wd[i] || return -Inf
    end
    return lv - log(W) - J0
end

# ---------------------------------------------------------------------------
# one draw
# ---------------------------------------------------------------------------

"Work arrays of one thread."
mutable struct GcellWork
    node::Vector{Int}; z::Vector{Float64}; wd::Vector{Float64}; x0::Vector{Float64}; xn::Vector{Float64}
    mA::Int; m::Int
    SA::Float64; SB::Float64; UA::Float64; UB::Float64; JA::Float64; JB::Float64
    inj::Vector{Float64}; dth::Vector{Float64}; du::Vector{Float64}; dr::Vector{Float64}; q::Vector{Float64}
    y::Vector{Float64}; compq::Vector{Float64}; sel::Vector{Int}
    cell::Int; c::Int; τ::Int
end
function GcellWork(G::GridTemplates, tr::GasTree)
    N, Ul, nc = size(G.Dθ, 1), length(G.cap), length(tr.opts)
    f(n) = zeros(n)
    return GcellWork(zeros(Int, N), f(N), f(N), f(N), f(N), 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     f(N), f(N), f(Ul), f(N), f(N), f(N), f(nc), zeros(Int, nc), 0, 0, 0)
end

"Collect the movable units of cell `ic` at (c, τ) and draw the links; false when a child has none."
function gcell_prepare!(W::GcellWork, rng, tr::GasTree, N::GasNodes, ω, ic, c, τ)
    cell = tr.cells[ic]
    W.cell = ic; W.c = c; W.τ = τ
    m = 0
    for (half, nodes) in enumerate((cell.A, cell.B))
        S = 0.0; U = 0.0; m0 = m
        @inbounds for n in nodes
            g = N.g[n]
            g > 0 || continue
            y = ω[c, τ, g]
            0.0 < y < 1.0 || continue
            κ = N.p[c, n].κ
            m += 1
            W.node[m] = n; W.wd[m] = κ; W.x0[m] = κ * y; W.z[m] = log(y) - log1p(-y)
            S += κ * y; U += κ
        end
        m == m0 && return false
        J = m - m0 == 1 ? 0.0 : gJ(W.z, W.wd, m0+1:m, 0.0)
        if half == 1
            W.mA = m; W.SA = S; W.UA = U; W.JA = J
        else
            W.SB = S; W.UB = U; W.JB = J
        end
    end
    W.m = m
    for cp in cell.comps
        no = length(tr.opts[cp])
        W.sel[cp] = no == 0 ? 0 : no == 1 ? 1 : rand(rng, 1:no)
    end
    return true
end

"The support of E: both totals strictly reachable."
gcell_support(W::GcellWork) = (max(-W.SA, W.SB - W.UB), min(W.UA - W.SA, W.SB))

"""
Outputs, angle and link changes at E (into W.xn, W.dth, W.du, W.q, W.dr); returns the log-Jacobian (−Inf: no state).
Call `gcell_clear!` afterwards.
"""
function gcell_state!(W::GcellWork, G::GridTemplates, tr::GasTree, u, E)
    cell = tr.cells[W.cell]
    mA, m = W.mA, W.m
    JA = gtilt!(W.xn, W.z, W.wd, W.x0, 1:mA, W.SA, W.UA, W.JA, E)
    JA == -Inf && return -Inf
    JB = gtilt!(W.xn, W.z, W.wd, W.x0, mA+1:m, W.SB, W.UB, W.JB, -E)
    JB == -Inf && return -Inf
    inj = W.inj
    @inbounds for i in 1:m
        inj[W.node[i]] += W.xn[i] - W.x0[i]
    end
    if cell.isglobal && !isempty(cell.comps)
        @inbounds for cp in cell.comps
            W.compq[cp] = 0.0
        end
        @inbounds for i in 1:m
            W.compq[tr.comp[W.node[i]]] += W.xn[i] - W.x0[i]
        end
        for cp in cell.comps                            # farthest first: passes its net injection one link on
            s = W.sel[cp]
            s == 0 && continue
            o = tr.opts[cp][s]
            q = W.compq[cp]
            inj[o.near] -= q; inj[o.far] += q
            W.du[o.k] += o.sgn * q / G.cap[o.k]
            W.compq[o.farcomp] += q
        end
    end
    for d in cell.doms
        n = length(d.nodes)
        n == 0 && continue
        y = view(W.y, 1:n)
        @inbounds for j in 1:n
            y[j] = inj[d.nodes[j]]
        end
        ldiv!(LowerTriangular(d.L), y)
        ldiv!(UpperTriangular(transpose(d.L)), y)
        @inbounds for j in 1:n
            W.dth[d.nodes[j]] = y[j]
        end
    end
    if !cell.isglobal
        @inbounds for j in eachindex(cell.ring)
            W.q[j] = 0.0
        end
        @inbounds for (j, e) in cell.ringlines
            other = G.bus0[e] == cell.ring[j] ? G.bus1[e] : G.bus0[e]
            W.q[j] -= G.lb[e] * W.dth[other]
        end
    end
    if cell.isglobal
        for n in cell.ends                              # what a saturating link does not deliver to its ends
            W.dr[n] = 0.0
        end
        for cp in cell.comps
            s = W.sel[cp]
            s == 0 && continue
            k = tr.opts[cp][s].k
            u0 = u[W.c, W.τ, k]; u1 = u0 + W.du[k]
            sh = G.cap[k] * ((u1 - clamp(u1, -1.0, 1.0)) - (u0 - clamp(u0, -1.0, 1.0)))
            W.dr[G.lbus0[k]] -= sh; W.dr[G.lbus1[k]] += sh
        end
    end
    return JA + JB
end

"Zero the injection, angle and link changes."
function gcell_clear!(W::GcellWork, tr::GasTree)
    cell = tr.cells[W.cell]
    @inbounds for i in 1:W.m
        W.inj[W.node[i]] = 0.0
    end
    for cp in cell.comps
        s = W.sel[cp]
        s == 0 && continue
        o = tr.opts[cp][s]
        W.inj[o.near] = 0.0; W.inj[o.far] = 0.0; W.du[o.k] = 0.0
    end
    for d in cell.doms, n in d.nodes
        W.dth[n] = 0.0
    end
    return nothing
end

"""
(F, lines): the cost at the state prepared by `gcell_state!` of every term the move touches, and its line and link part.
"""
function gcell_F(W::GcellWork, G::GridTemplates, tr::GasTree, N::GasNodes, M, θ, u, ω, r)
    cell = tr.cells[W.cell]
    c, τ = W.c, W.τ
    Δt, cv = M.Δt, M.c_viol
    F = 0.0
    @inbounds for i in 1:W.m
        p = N.p[c, W.node[i]]
        F += gen_c(Δt, cv, W.xn[i] / p.κ, p.κ, p.w, p.mc, p.clo, p.chi, p.plo, p.hv)
    end
    lines = 0.0
    for d in cell.doms
        @inbounds for e in d.lines
            a, b = G.bus0[e], G.bus1[e]
            lines += line_over(G, e, G.lb[e] * ((θ[c, τ, a] + W.dth[a]) - (θ[c, τ, b] + W.dth[b])))
        end
    end
    lines *= cv * Δt
    if cell.isglobal
        @inbounds for cp in cell.comps
            s = W.sel[cp]
            s == 0 && continue
            k = tr.opts[cp][s].k
            lines += cv * Δt * G.cap[k] * max(abs(u[c, τ, k] + W.du[k]) - 1.0, 0.0)
        end
        @inbounds for n in cell.ends                    # balances of every link end that may change
            F += bal_val(Δt, M.c_shed, M.c_dump, r[c, τ, n] + W.dr[n])
        end
    else
        @inbounds for (j, n) in enumerate(cell.ring)
            q = W.q[j]
            g = N.g[n]
            F += g > 0 ? gas_bal(M, N.p[c, n], ω[c, τ, g], r[c, τ, n], q, q) : bal_val(Δt, M.c_shed, M.c_dump, r[c, τ, n] + q)
        end
    end
    return F + lines, lines
end

"(log density up to a constant, J, F, lines) of E; (−Inf, …) when E is no state."
function gcell_eval!(W::GcellWork, G, tr, N, M, θ, u, ω, r, β, E)
    J = gcell_state!(W, G, tr, u, E)
    J == -Inf && return (-Inf, -Inf, Inf, 0.0)
    F, lines = gcell_F(W, G, tr, N, M, θ, u, ω, r)
    gcell_clear!(W, tr)
    return (J - β * F, J, F, lines)
end

"Write the state at E."
function gcell_commit!(W::GcellWork, G::GridTemplates, tr::GasTree, N::GasNodes, θ, u, ω, r, E)
    cell = tr.cells[W.cell]
    c, τ = W.c, W.τ
    gcell_state!(W, G, tr, u, E) == -Inf && error("gcell: commit of an impossible E")
    @inbounds for i in 1:W.m
        n = W.node[i]
        ω[c, τ, N.g[n]] = W.xn[i] / N.p[c, n].κ
    end
    for d in cell.doms, n in d.nodes
        θ[c, τ, n] += W.dth[n]
    end
    if cell.isglobal
        for n in cell.ends
            r[c, τ, n] += W.dr[n]
        end
        for cp in cell.comps
            s = W.sel[cp]
            s == 0 && continue
            k = tr.opts[cp][s].k
            u[c, τ, k] += W.du[k]
        end
    else
        @inbounds for (j, n) in enumerate(cell.ring)
            q = W.q[j]
            g = N.g[n]
            if g > 0
                p = N.p[c, n]
                y = ω[c, τ, g]
                r[c, τ, n] += q - gas_dp(p, y, q)
                ω[c, τ, g] = y + q / p.κ
            else
                r[c, τ, n] += q
            end
        end
    end
    gcell_clear!(W, tr)
    return nothing
end

"Counts per depth of the tree."
mutable struct GcellStats
    draws::Vector{Int}; blocked::Vector{Int}; moved::Vector{Float64}; accepted::Vector{Int}
    evals::Vector{Int}; rej_lines::Vector{Int}; rej_cost::Vector{Int}; rej_jac::Vector{Int}; rej_range::Vector{Int}
    lines_bound::Vector{Int}            # draws with at least one proposal stopped by the lines
    dcost::Vector{Float64}              # per chain, in units of op
end
GcellStats(nd, C) = GcellStats(zeros(Int, nd), zeros(Int, nd), zeros(nd), zeros(Int, nd), zeros(Int, nd), zeros(Int, nd),
                               zeros(Int, nd), zeros(Int, nd), zeros(Int, nd), zeros(Int, nd), zeros(C))
function gadd!(a::GcellStats, b::GcellStats)
    for f in fieldnames(GcellStats)
        getfield(a, f) .+= getfield(b, f)
    end
    return a
end

"""
One draw on a prepared cell: slice sampling with shrinkage from the whole support. A rejected proposal is put down to the
largest of the three drops of the log density (lines, other costs, Jacobian). Returns E (0: none).
"""
function gcell_draw!(W::GcellWork, rng, G, tr, N, M, θ, u, ω, r, β, st::GcellStats, lv::Int)
    lo, hi = gcell_support(W)
    m = 1e-10 * (hi - lo)
    lo = min(lo + m, 0.0); hi = max(hi - m, 0.0)
    hi - lo > 1e-9 || (st.blocked[lv] += 1; return 0.0)
    f0, J0, F0, l0 = gcell_eval!(W, G, tr, N, M, θ, u, ω, r, β, 0.0)
    y = f0 - randexp(rng)
    bound = false
    for _ in 1:200
        E = lo + (hi - lo) * rand(rng)
        f, J, F, l = gcell_eval!(W, G, tr, N, M, θ, u, ω, r, β, E)
        st.evals[lv] += 1
        if f >= y
            gcell_commit!(W, G, tr, N, θ, u, ω, r, E)
            st.accepted[lv] += 1
            st.moved[lv] += abs(E) * M.Δt
            st.dcost[W.c] += F - F0
            bound && (st.lines_bound[lv] += 1)
            return E
        end
        if J == -Inf
            st.rej_range[lv] += 1
        else
            dl = β * (l - l0); dc = β * ((F - l) - (F0 - l0)); dj = -J
            if dl >= dc && dl >= dj
                st.rej_lines[lv] += 1; bound = true
            elseif dc >= dj
                st.rej_cost[lv] += 1
            else
                st.rej_jac[lv] += 1
            end
        end
        E < 0 ? (lo = E) : (hi = E)
    end
    bound && (st.lines_bound[lv] += 1)
    return 0.0
end

"""
    gcell_sweep!(θ, u, ω, r, M, G, N, tr, β, rngs; steps, cells) -> GcellStats

Every internal cell once per step τ and chain, in an order drawn per step. Chains in parallel.
"""
function gcell_sweep!(θ, u, ω, r, M, G::GridTemplates, N::GasNodes, tr::GasTree, β, rngs; cells=eachindex(tr.cells))
    C, T = size(θ, 1), size(θ, 2)
    nd = maximum(c.depth for c in tr.cells) + 1
    sts = [GcellStats(nd, C) for _ in 1:C]
    Threads.@threads for c in 1:C
        rng = rngs[c]; st = sts[c]; W = GcellWork(G, tr)
        order = collect(cells)
        for τ in 1:T
            Random.shuffle!(rng, order)
            for ic in order
                lv = tr.cells[ic].depth + 1
                st.draws[lv] += 1
                gcell_prepare!(W, rng, tr, N, ω, ic, c, τ) || (st.blocked[lv] += 1; continue)
                gcell_draw!(W, rng, G, tr, N, M, θ, u, ω, r, β, st, lv)
            end
        end
    end
    return foldl(gadd!, sts)
end
