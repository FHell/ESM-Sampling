# Space-time transport hierarchy (docs/st_hierarchy.md): one kernel for moves whose support is a cell of
# the partition tree × a window of the year's dyadic bisection, at every pair of levels.
#
# A site moves two potentials along fixed profiles over its support and closes the balance of every
# (node, step) of the support locally:
#   * the state of charge e of the storage units of the site (transport in time): a tent over the
#     window (0 at both ends, 1 at the middle instant), so the storage power changes by a constant
#     throughout each half of the window (+ in the first, − in the second): the Haar function of the
#     power, whose energy grows with the window;
#   * the voltage angle θ of the nodes of the site (transport in space): a profile ψ that solves the
#     grounded Laplacian of the parent cell for a zero-sum injection pattern φ spread over its two
#     children, times a time profile over the window, so the flows carry the injection change
#     throughout the cell, not only across its cut;
#   * every (node, step) of the support is a balance slot whose dispatchable units follow pro rata
#     (share-preserving, one kink per slot, the Jacobian step, `prorata4` with the nominal storage
#     requirement `soc_qadj4`): the closure; beyond the kink the residual (shed, dump) takes the rest.
# The kinds are data, not code: :S (a storage class in a cell, a tent over a window, the cell's own
# followers), :F (flows between the children of a cell over a window, the followers of both),
# :SF (a storage class in one child, the flows carrying its change to the followers of the other).
#
# The profiles depend on the network, the partition, the storage data and (the weights of φ, ψ of
# :F/:SF) the capacities at plan time, never on the state: a site is a fixed direction of the node
# arrays, and the pro-rata closure makes its curve a coordinate line with the usual Jacobian
# (docs/system/sampler.md §5.1, constructions 1 and 2). Stale weights after a capacity change keep the
# move exact (the followers absorb any mismatch), they only cost efficiency.
#
# A site is a bag of K slots (node, step), each with at most one storage unit (its SoC term with the
# two instants of the step, slopes ae, ae1 of host data), the G dispatchable units of its node, and
# (layout F) up to D moving lines listed with the slot as their near end (each line at both its ends,
# half its overload cost at each, as `sparse.jl`). The table holds the slot's columns and the per-site
# Float slopes; the slot map is static (slot j: SoC column j, generator columns (j−1)G+1 … jG, line
# columns (j−1)D+1 … jD), so one builder serves every level, kind and size: families differ only in
# the padded slot count K (size buckets) and the layout (`:stxs{K}` without lines, `:stxf{K}` with).
# Conflict-free rounds: two sites of a round share no (node, step) slot (a site reads and writes only
# the slots of its support: their residual, dispatch, angle, and the SoC instants of its storage units
# inside its window; the window's end instants are read only), packed first-fit once at plan time.
# No commitment and no requirement tracking (models with committable units or line losses are refused).

"Padded slot counts of the size buckets of the `:stx` families (padding below 4×)."
const STX_BUCKETS = Tuple(2 * 4^j for j in 0:12)
"The default space-time sites of a plan made without `sources` (`stx_sites`; a plan holds its own, `tp.ctx.stx`)."
const STX_SOURCE = Ref{Any}(nothing)

"""
One site of the space-time hierarchy (host data): kind (:S, :F, :SF), storage class `cls` (0 for :F),
time depth `ta` of the window (0: the year), space level `sb` of the cell (`tree_cells` level: 1 the
network, 2 between countries, 3 a country, 4 inside a country, 5 a single node), and per slot its node,
step, storage unit (0: none), the SoC slopes of the unit's instants τ and τ+1 per unit t, the angle slope
of the node at τ, and the moving lines listed at the slot (index, flow slope near → far per unit t).
`escale`: MWh moved per unit t (:S, :SF: from the first half of the window to the second by the
storage; :F: across the cut over the window), `nodes`, `win`: the cell's nodes and the window's steps
(diagnostics); `chart` the followers' chart (`stx_follow`): 0 scales their outputs, 1 their headroom.
"""
struct StxSite
    kind::Symbol
    cls::Int
    ta::Int
    sb::Int
    node::Vector{Int}
    step::Vector{Int}
    unit::Vector{Int}
    ae::Vector{Float64}
    ae1::Vector{Float64}
    dθ::Vector{Float64}
    lines::Vector{Vector{Int}}
    ldf::Vector{Vector{Float64}}
    escale::Float64
    nodes::Vector{Int}
    win::Vector{Int}
    chart::Int
end
nslots(s::StxSite) = length(s.node)
haslines(s::StxSite) = s.kind in (:F, :SF)

"""
    time_blocks(T; offset=0) -> Vector{NamedTuple}

The blocks of the balanced bisection of the cyclic year of T steps (first half ⌊n/2⌋ steps, as the
observables' `PathHaar`), shifted by `offset` steps: per block its steps (cyclic), the half lengths n1,
n2 (n2 = 0 for a single step) and its depth (0: the year).
"""
function time_blocks(T::Int; offset::Int=0)
    out = NamedTuple{(:steps, :n1, :n2, :depth),Tuple{Vector{Int},Int,Int,Int}}[]
    function rec(s, n, d)
        steps = [mod1(s + j + offset, T) for j in 0:n-1]
        if n == 1
            push!(out, (steps=steps, n1=1, n2=0, depth=d))
            return
        end
        n1 = n ÷ 2
        push!(out, (steps=steps, n1=n1, n2=n - n1, depth=d))
        rec(s, n1, d + 1)
        rec(s + n1, n - n1, d + 1)
    end
    rec(1, T, 0)
    return out
end

"The SoC tent of a window of n1 + n2 steps at its instants 0 … n: 0 at both ends, 1 at instant n1."
tentv(i, n1, n2) = i <= n1 ? i / n1 : (n1 + n2 - i) / n2

"""
Angle profile ψ (N) of a zero-sum injection pattern φ (N, zero off the cell P): the principal submatrix of
the susceptance Laplacian on P (lines to the outside ground it, the outside angles stay) solved for φ on
P; a part of P without a line to the outside gets the pseudo-inverse (φ projected to zero sum on it).
The injection change is φ on P and the leak −Σ b ψ at the outside neighbours (zero in sum).
"""
function stx_psi(M::DeviceModel, P::Vector{Int}, φ::Vector{Float64})
    N = M.N
    inP = falses(N); inP[P] .= true
    Lb = M.Dl * Diagonal(M.lb) * M.Dl'
    LPP = Lb[P, P]
    ψ = zeros(N)
    # components of P in the line graph restricted to P; grounded if a line leaves P
    nl = size(M.Dl, 2)
    e0 = [findfirst(==(1.0), M.Dl[:, e]) for e in 1:nl]
    e1 = [findfirst(==(-1.0), M.Dl[:, e]) for e in 1:nl]
    parent = Dict(n => n for n in P)
    find(i) = (while parent[i] != i; i = parent[i]; end; i)
    for e in 1:nl
        (inP[e0[e]] && inP[e1[e]]) || continue
        a, b = find(e0[e]), find(e1[e])
        a != b && (parent[a] = b)
    end
    grounded = Dict{Int,Bool}()
    for e in 1:nl
        inP[e0[e]] != inP[e1[e]] || continue
        grounded[find(inP[e0[e]] ? e0[e] : e1[e])] = true
    end
    φP = φ[P]
    for r in unique(find.(P))
        get(grounded, r, false) && continue
        idx = findall(n -> find(n) == r, P)
        φP[idx] .-= sum(φP[idx]) / length(idx)                # an ungrounded part: zero sum
    end
    ψ[P] .= pinv(Matrix(LPP)) * φP
    return ψ
end

"""
Lines with a flow change under the angle profile ψ (zero outside the cell and its ring), and the ring:
the nodes outside P at the far end of a moving line. Returns (moving lines, their slopes b(ψ_a − ψ_b)
oriented bus0 → bus1, ring nodes).
"""
function stx_moving_lines(M::DeviceModel, tp::Topo, P::Vector{Int}, ψ::Vector{Float64})
    nl = size(M.Dl, 2)
    inP = falses(M.N); inP[P] .= true
    tol = 1e-12 * maximum(abs, ψ; init=0.0)
    ls, sl = Int[], Float64[]
    ring = Set{Int}()
    for e in 1:nl
        a, b = tp.ebus0[e], tp.ebus1[e]
        (inP[a] || inP[b]) || continue
        d = M.lb[e] * (ψ[a] - ψ[b])
        abs(d) > tol * M.lb[e] || continue
        push!(ls, e); push!(sl, d)
        inP[a] || push!(ring, a)
        inP[b] || push!(ring, b)
    end
    return ls, sl, sort(collect(ring))
end

"""
Slots of a site over the nodes `nodes` and the window `blk` (`time_blocks`): per (node, step), node-major.
`unitof[n]`: the storage unit of the slot's node (0: none), with the window's tent as SoC slopes;
`θof[n]`: the angle slope of node n per unit of the time profile `vt` (per step of the window); the
moving lines (`lines`, `slope`: flow slopes per unit of `vt`) listed at both their ends.
"""
function stx_slots(tp::Topo, nodes::Vector{Int}, blk, unitof::Dict{Int,Int}, θof::Dict{Int,Float64},
                   lines::Vector{Int}, slope::Vector{Float64}, vt::Vector{Float64})
    n = length(blk.steps)
    node, step, unit, ae, ae1, dθ = Int[], Int[], Int[], Float64[], Float64[], Float64[]
    lns, ldf = Vector{Int}[], Vector{Float64}[]
    at = Dict{Int,Vector{Tuple{Int,Float64}}}()                # node → (line, slope oriented out of the node)
    for (e, d) in zip(lines, slope)
        push!(get!(at, tp.ebus0[e], Tuple{Int,Float64}[]), (e, d))
        push!(get!(at, tp.ebus1[e], Tuple{Int,Float64}[]), (e, -d))
    end
    for m in nodes, j in 1:n
        push!(node, m); push!(step, blk.steps[j])
        u = get(unitof, m, 0)
        push!(unit, u)
        push!(ae, u == 0 ? 0.0 : tentv(j - 1, blk.n1, blk.n2))
        push!(ae1, u == 0 ? 0.0 : tentv(j, blk.n1, blk.n2))
        push!(dθ, get(θof, m, 0.0) * vt[j])
        L = get(at, m, Tuple{Int,Float64}[])
        push!(lns, [l for (l, _) in L]); push!(ldf, [d * vt[j] for (_, d) in L])
    end
    return (node=node, step=step, unit=unit, ae=ae, ae1=ae1, dθ=dθ, lines=lns, ldf=ldf)
end

StxSite(kind, cls, ta, sb, sl, escale, nodes, win, chart=0) =
    StxSite(kind, cls, ta, sb, sl.node, sl.step, sl.unit, sl.ae, sl.ae1, sl.dθ, sl.lines, sl.ldf, escale, nodes, win, chart)
"The same site with the follower chart `c` (0: outputs, 1: headroom)."
withchart(s::StxSite, c::Int) = StxSite(s.kind, s.cls, s.ta, s.sb, s.node, s.step, s.unit, s.ae, s.ae1, s.dθ, s.lines, s.ldf,
                                        s.escale, s.nodes, s.win, c)

"Level of a cell (`tree_cells`: 1 network … 4 inside a country), 5 for a single node."
stx_level(c) = length(c.nodes) == 1 ? 5 : c.level

"""
    stx_sites(P, M, ix, kg, ks; kinds=(:S, :F, :SF), hlong=24.0, offset=0, kmin=1.0) -> Vector{StxSite}

The complete static tiling of the space-time hierarchy for the device model M (capacities kg, ks of one
chain: the weights of φ and the storage injections of :SF; the classes and nodes with capacity):

* `:S`, per storage class: every cell of the class's tree (`tree_cells` of its nodes with an eligible
  unit, and every single node) × every block of the bisection with at least two steps; a unit is
  eligible in a window of n steps if its hours are at least min(nΔt/4, `hlong`) and κ_s ≥ `kmin`
  (shorter storage cannot carry energy across the window);
* `:F`: every contrast of the node tree (`haar_basis` of all nodes; children c1 +, c2 −) × every block
  (single steps included), φ the dispatchable capacity of the children's nodes, normalized to ±1 per
  child, the time profile 1 over the block: t is the MW moved from c2 to c1 per step;
* `:SF`, per storage class and contrast and both orientations: the class's eligible units in one child
  (the tent) and the flows carrying their injection to the other child's dispatchable nodes (φ the
  units' κ_s, minus their sum spread over the other child by dispatchable capacity), every block with at
  least two steps;
* every site once per follower chart of `charts` (`stx_follow`: 0 the outputs, 1 the headroom), so both
  directions of every line are free of the followers' walls.
"""
function stx_sites(P::ML.Problem, M::DeviceModel, ix::DeviceIndex, kg::AbstractVector, ks::AbstractVector;
                   kinds=(:S, :F, :SF), hlong::Real=24.0, offset::Int=0, kmin::Real=1.0, charts=(0, 1))
    E = P.E
    tp = topo(M)
    T, Δt, N = M.T, M.Δt, M.N
    edges = ML.transfer_edges(E.sys)
    blocks = time_blocks(T; offset=offset)
    κg = M.gav .* kg
    wdisp = [sum((κg[q] for q in tp.nodegens[n]); init=0.0) for n in 1:N]     # dispatchable capacity per node
    κs = ks .* M.sh ./ Δt
    sites = StxSite[]
    classes = sort(unique(first.(ix.sidx)))
    eligible(q, n) = M.sh[q] >= min(n * Δt / 4, hlong) && κs[q] >= kmin
    # the storage class trees (per eligibility threshold of the window length)
    cellcache = Dict{Vector{Int},Any}()
    function class_cells(si, n)
        us = [q for q in eachindex(ix.sidx) if ix.sidx[q][1] == si && eligible(q, n)]
        isempty(us) && return Any[], Dict{Int,Int}()
        haskey(cellcache, us) && return cellcache[us]
        uat = Dict(tp.snode[q] => q for q in us)
        sup = sort(collect(keys(uat)))
        cells = Any[c for c in tree_cells(E.parts, sup; edges=edges)]
        for m in sup
            push!(cells, (nodes=[m], q=length(E.parts), whole=true, level=5, depth=0))
        end
        return (cellcache[us] = (cells, uat))
    end
    if :S in kinds
        for si in classes
            for blk in blocks
                blk.n2 > 0 || continue
                n = length(blk.steps)
                cells, uat = class_cells(si, n)
                for c in cells
                    ua = Dict(m => uat[m] for m in c.nodes)
                    sl = stx_slots(tp, c.nodes, blk, ua, Dict{Int,Float64}(), Int[], Float64[], zeros(n))
                    push!(sites, StxSite(:S, si, blk.depth, stx_level(c), sl, sum(ks[q] * M.sh[q] for q in values(ua)),
                                         copy(c.nodes), copy(blk.steps)))
                end
            end
        end
    end
    if :X in kinds                                    # the slack exchange: as :S; ae holds the unit's weight (MWh per t)
        for si in classes
            for blk in blocks
                blk.n2 > 0 || continue
                n = length(blk.steps)
                cells, uat = class_cells(si, n)
                for c in cells
                    ua = Dict(m => uat[m] for m in c.nodes)
                    sl = stx_slots(tp, c.nodes, blk, ua, Dict{Int,Float64}(), Int[], Float64[], zeros(n))
                    w = [u == 0 ? 0.0 : ks[u] * M.sh[u] for u in sl.unit]
                    sl = merge(sl, (ae=w, ae1=zeros(length(w))))
                    push!(sites, StxSite(:X, si, blk.depth, stx_level(c), sl, sum(ks[q] * M.sh[q] for q in values(ua)),
                                         copy(c.nodes), copy(blk.steps)))
                end
            end
        end
    end
    if :F in kinds || :SF in kinds
        U, counts, _ = ML.haar_basis(E.parts, collect(1:N); edges=edges)
        tcells = tree_cells(E.parts, collect(1:N); edges=edges)
        lvl = Dict(sort(c.nodes) => c.level for c in tcells)
        for j in counts[1]+1:size(U, 2)
            c1, c2 = findall(>(0), U[:, j]), findall(<(0), U[:, j])
            Pc = sort(vcat(c1, c2))
            sb = get(lvl, Pc, 0)
            if :F in kinds
                w1, w2 = sum(wdisp[c1]), sum(wdisp[c2])
                if w1 > 0 && w2 > 0
                    φ = zeros(N)
                    φ[c1] .= wdisp[c1] ./ w1
                    φ[c2] .= .-wdisp[c2] ./ w2
                    ψ = stx_psi(M, Pc, φ)
                    ls, sl, ring = stx_moving_lines(M, tp, Pc, ψ)
                    θof = Dict(m => ψ[m] for m in Pc)
                    for blk in blocks
                        n = length(blk.steps)
                        s = stx_slots(tp, vcat(Pc, ring), blk, Dict{Int,Int}(), θof, ls, sl, ones(n))
                        push!(sites, StxSite(:F, 0, blk.depth, sb, s, n * Δt, Pc, copy(blk.steps)))
                    end
                end
            end
            if :SF in kinds
                for si in classes, (ca, cb) in ((c1, c2), (c2, c1))
                    wb = sum(wdisp[cb])
                    wb > 0 || continue
                    for blk in blocks
                        blk.n2 > 0 || continue
                        n = length(blk.steps)
                        us = [q for q in eachindex(ix.sidx) if ix.sidx[q][1] == si && tp.snode[q] in ca && eligible(q, n)]
                        isempty(us) && continue
                        ua = Dict(tp.snode[q] => q for q in us)
                        φ = zeros(N)
                        for q in us; φ[tp.snode[q]] = -κs[q]; end
                        tot = sum(κs[us])
                        φ[cb] .+= tot .* wdisp[cb] ./ wb
                        ψ = stx_psi(M, Pc, φ)
                        ls, sl, ring = stx_moving_lines(M, tp, Pc, ψ)
                        θof = Dict(m => ψ[m] for m in Pc)
                        vt = [jj <= blk.n1 ? 1.0 / blk.n1 : -1.0 / blk.n2 for jj in 1:n]
                        nodes = vcat(sort(collect(keys(ua))), [m for m in vcat(Pc, ring) if !haskey(ua, m)])
                        s = stx_slots(tp, nodes, blk, ua, θof, ls, sl, vt)
                        push!(sites, StxSite(:SF, si, blk.depth, sb, s, sum(ks[q] * M.sh[q] for q in us), Pc, copy(blk.steps)))
                    end
                end
            end
        end
    end
    return [withchart(x, c) for x in sites for c in charts]
end

"Padded slot count of a site of K slots (`STX_BUCKETS`)."
stx_bucket(K::Int) = size_bucket(K, STX_BUCKETS)
"Family of a site: `:stxs{K}` (layout without lines: :S) or `:stxf{K}` (with lines: :F, :SF)."
stxsym(K::Int, lines::Bool) = Symbol(lines ? :stxf : :stxs, K)
stxsym(s::StxSite) = s.kind === :X ? Symbol(:stxx, stx_bucket(nslots(s))) : stxsym(stx_bucket(nslots(s)), haslines(s))
"Layout (lines?) and padded slot count of an `:stx` family, or nothing."
function stxinfo(f::Symbol)
    m = match(r"^stx([sfx])(\d+)$", string(f))
    m === nothing && return nothing
    return (lines=m[1] == "f", K=parse(Int, m[2]), slack=m[1] == "x")
end
"The `:stx` families of a site list (sorted by layout and size)."
stx_families(sites) = Tuple(sort(unique(stxsym.(sites)); by=f -> (stxinfo(f).lines, stxinfo(f).slack, stxinfo(f).K)))

"""
First-fit packing of the sites `ids` into rounds without a shared (node, step) slot (in the given order).
The footprint of a site is its slots: it reads and writes the residual, dispatch and angle of its slots
and the SoC instants of its storage units inside its window; the end instants of its window are read
only, and a site writing one of them would have a slot at that step and node.
"""
function stx_pack(sites::Vector{StxSite}, ids::Vector{Int}, N::Int, T::Int)
    rounds = Vector{Vector{Tuple}}()
    occ = BitMatrix[]
    for i in ids
        s = sites[i]
        placed = false
        for (r, o) in enumerate(occ)
            any(o[s.node[j], s.step[j]] for j in 1:nslots(s)) && continue
            for j in 1:nslots(s); o[s.node[j], s.step[j]] = true; end
            push!(rounds[r], (i,))
            placed = true
            break
        end
        if !placed
            o = falses(N, T)
            for j in 1:nslots(s); o[s.node[j], s.step[j]] = true; end
            push!(occ, o); push!(rounds, Tuple[(i,)])
        end
    end
    return rounds
end

"The space-time sites of a plan (`tp.ctx.stx`)."
function stxsites(tp::Topo)
    s = tp.ctx.stx
    s === nothing && error("the :stx families need their sites: plan(…; sources=(stx=stx_sites(…),))")
    return s
end

"Rounds of an `:stx` family: every site of its layout and size bucket, packed once (a static tiling)."
function stx_rounds(f::Symbol, tp::Topo, M::DeviceModel)
    tracking(M) && error(":stx needs a model without line losses and lossy links")
    any(>(0.0), M.guc) && error(":stx does not support fleet unit commitment yet")
    sites = stxsites(tp)
    ids = [i for i in eachindex(sites) if stxsym(sites[i]) == f]
    return stx_pack(sites, ids, tp.N, tp.T)
end

"""
Columns of an `:stx` site padded to K slots and D lines per slot (layout F): per slot the balance column
`cr` (its node at its step), the storage unit `su` with the columns of its instants τ (`ce0`, split into
the written `cew` and the read-only `cer`) and τ+1 (`ce1`) and the slopes `ae`, `ae1`; the node's G
dispatchable units `gq` and their columns `gcol`; with lines: the angle column `cθ` with its slope `dθ`
(written `cθw` where the slope is nonzero, read `cθr` else), the listed lines `ln`, the far ends' angle
columns `cθf` and the flow slopes `df`. Padding: 0 (index 1 on the device, zero slopes).
"""
function stx_cols(tp::Topo, site, K::Int, lines::Bool)
    s = stxsites(tp)[site[1]]
    T = tp.T
    G = gmax(tp)
    n = nslots(s)
    n <= K || error("stx site of $n slots in a bucket of $K")
    D = maximum(length.(tp.nodelines); init=1)
    pk(v) = vcat(v, zeros(eltype(v), K - length(v)))
    cr = pk([colτ(T, s.step[j], s.node[j]) for j in 1:n])
    su = pk(s.unit)
    ce0 = pk([s.unit[j] == 0 ? 0 : colτ(T, s.step[j], s.unit[j]) for j in 1:n])
    ce1 = pk([s.unit[j] == 0 ? 0 : colτ(T, s.step[j] + 1, s.unit[j]) for j in 1:n])
    cew = pk([s.ae[j] != 0 ? ce0[j] : 0 for j in 1:n])
    cer = pk([s.ae[j] == 0 ? ce0[j] : 0 for j in 1:n])
    gq = reduce(vcat, [j <= n ? padv(tp.nodegens[s.node[j]], G) : zeros(Int, G) for j in 1:K])
    gcol = reduce(vcat, [j <= n ? padv([colτ(T, s.step[j], q) for q in tp.nodegens[s.node[j]]], G) : zeros(Int, G) for j in 1:K])
    base = (cr=cr, su=su, ce0=ce0, ce1=ce1, cew=cew, cer=cer, ae=pk(s.ae), ae1=pk(s.ae1), gq=gq, gcol=gcol, hd=Float64(s.chart))
    lines || return base
    cθ = pk([colτ(T, s.step[j], s.node[j]) for j in 1:n])
    cθw = pk([s.dθ[j] != 0 ? cθ[j] : 0 for j in 1:n])
    cθr = pk([s.dθ[j] == 0 ? cθ[j] : 0 for j in 1:n])
    ln, cθf, df = zeros(Int, K * D), zeros(Int, K * D), zeros(K * D)
    for j in 1:n
        length(s.lines[j]) <= D || error("stx slot with more than $D lines")
        for (i, e) in enumerate(s.lines[j])
            far = tp.ebus0[e] == s.node[j] ? tp.ebus1[e] : tp.ebus0[e]
            ln[(j-1)*D+i] = e
            cθf[(j-1)*D+i] = colτ(T, s.step[j], far)
            df[(j-1)*D+i] = s.ldf[j][i]
        end
    end
    return merge(base, (cθ=cθ, dθ=pk(s.dθ), cθw=cθw, cθr=cθr, ln=ln, cθf=cθf, df=df))
end

"""
    stx_follow(κ, ω, v, r, g, K, qadj, hd) -> (Q, P, e, nm, act, x)

The followers of the K balance slots of a round (G units per slot: capacities κ, utilizations ω, columns
with a unit v), for the requirement change g per unit t, in one of two charts per site (`hd`, (C, B, 1, 1)):

* outputs (`hd` false): the units with ω > 0 keep their shares of the output, P(t) = (Q + g t)₊ + e, as the
  share-preserving rule (`prorata4`), but units at or below 0 do not move (zero stays zero; a unit that
  the soft box lets sit slightly below 0 is not pushed further below); x = ω / P, Jacobian (P(t)/P)^(n−1);
* headroom (`hd` true): the units with ω < 1 keep their shares of the headroom H = Σ κ (1 − ω), so the
  headroom left is H(t) = H + Q₊ − (Q + g t)₊; units at or above their capacity do not move; x = (1 − ω)/H,
  Jacobian (H(t)/H)^(n−1), written as the kink data P = −H, e = −(H + Q₊) of the same formula.

Q = r + Σ κ clamp(ω) (+ qadj) over the moving units changes by exactly g t, the shares are coordinates of
the curve, and a unit's membership (ω > 0, or ω < 1) does not change along it while the chart lives (P(t)
> 0, or H(t) > 0: the hard bounds `stx_bounds`). Returns the kink data and the slopes x of the unit columns.
"""
function stx_follow(κ, ω, v, r, g, K::Int, qadj, hd)
    C, B = size(r, 1), size(r, 2)
    G = size(κ, 4) ÷ K
    vm = v .& ifelse.(hd, ω .< 1.0, ω .> 0.0)
    sum_slot(x) = rs(sum(rs(x .+ 0.0 .* κ, C, B, G, K); dims=3), C, B, 1, K)
    P = sum_slot(ifelse.(vm, κ .* ω, 0.0))
    H = sum_slot(ifelse.(vm, κ .* (1.0 .- ω), 0.0))
    Qs = sum_slot(ifelse.(vm, κ .* clamp01.(ω), 0.0))
    nu = sum_slot(ifelse.(vm, 1.0, 0.0))
    Q = (r .+ Qs) .+ qadj
    Qp = max.(Q, 0.0)
    D = ifelse.(hd, H, P)                                       # the chart's total (> 0 where it lives)
    act = (g .!= 0.0) .& (nu .> 0.0) .& (D .>= 1e-6)
    Pk = ifelse.(hd, .-H, P)
    ek = ifelse.(hd, .-(H .+ Qp), P .- Qp)
    sl = slotmap(G, K)
    Ds = ifelse.(act[:, :, :, sl], D[:, :, :, sl], 1.0)
    x = ifelse.(act[:, :, :, sl] .& vm, ifelse.(hd, (1.0 .- ω) ./ Ds, ω ./ Ds), 0.0)
    return (Q=Q, P=Pk, e=ek, nm=nu .- 1.0, act=act, x=x)
end

"""
Hard bounds of the line of every site (`linelim`): the interval of t on which the chart of every active
slot lives, P(t) = (Q + g t)₊ + e > 0 (outputs) or H(t) = H + Q₊ − (Q + g t)₊ > 0 (headroom), i.e. with the
kink data (P', e') of `stx_follow` the sign of (Q + g t)₊ + e' that of P'. Each is a half-line or the whole
line, so their intersection is an interval containing 0; it is the set of the line's points whose followers
are the same, so the restricted draw keeps the line target invariant. No site is held (`box` false).
"""
function stx_bounds(z, f, g)
    on = f.act
    gs = ifelse.(on, g, 1.0)
    tb = (.-f.e .- f.Q) ./ gs                                   # where Q + g t = −e'
    need = on .& ifelse.(f.P .> 0.0, f.e .< 0.0, true)          # outputs: bounded only if e' < 0; headroom: always
    up = ifelse.(f.P .> 0.0, g .< 0.0, g .> 0.0)                # the bound is an upper bound of t
    hi = minimum(ifelse.(need .& up, tb, Inf); dims=4)
    lo = maximum(ifelse.(need .& .!up, tb, -Inf); dims=4)
    sz = size(z)
    hi = rs(hi, sz...); lo = rs(lo, sz...)
    return (lo=min.(lo, 0.0), hi=max.(hi, 0.0), box=z .> 1.0)
end

"""
Term batch of a round of an `:stx` family (`lines`: layout F). Per slot j (K slots): the SoC term of its
storage unit (instants τ, τ+1 with slopes ae, ae1; a slot without storage has zero slopes and no
requirement correction), the G dispatchable columns of its node, kinked pro rata on the slot's
requirement change g_j = κ_s (ae1 − ae) + Σ (flow slopes of the lines listed at it), and (layout F) its
listed lines with f = b (θ_near − θ_far), slope df, half the overload cost. One kink per slot.
"""
function build_stx(st, cp, sp, tab, r, k, ::Val{lines}) where {lines}
    on = m3(tab.on[:, r])
    cr = tab.cr[:, :, r]
    K = size(cr, 2)
    z = 0.0 .* g3(st.r, cr[:, 1])
    z4 = c4(z)
    a4 = c4(ifelse.(on .> 0.0, 1.0, 0.0) .+ z)                # (C, B, 1, 1): 1 on real sites
    su = tab.su[:, :, r]
    ae, ae1 = M4(tab.ae[:, :, r]) .* a4, M4(tab.ae1[:, :, r]) .* a4
    sreal = (absd.(ae) .+ absd.(ae1)) .> 0.0                   # slots whose storage moves
    ks4, ws4 = G4(cp.ks, su), G4(cp.ws, su)
    h4, ηi4, ηo4, qt4, mc4 = S4(sp.sh, su), S4(sp.sηin, su), S4(sp.sηout, su), S4(sp.sqt, su), S4(sp.smc, su)
    soc = ssoc(z4, K; e0=G4(st.e, tab.ce0[:, :, r]), ae=ae, e10=G4(st.e, tab.ce1[:, :, r]), ae1=ae1,
               k=ks4, w=ws4, h=h4, ηin=ηi4, ηout=ηo4, qt=qt4, mc=mc4, slot=collect(1:K))
    r0 = G4(st.r, cr)                                          # (C, B, 1, K)
    κs = ks4 .* h4 ./ k.Δt
    g = ifelse.(sreal, κs .* (ae1 .- ae), 0.0)                 # nominal storage requirement change per unit t
    line, lmeta = nothing, nothing
    if lines
        D = size(tab.ln, 2) ÷ K
        ln = tab.ln[:, :, r]
        near = slotmap(D, K)
        bl = S4(sp.lb, ln)
        df = M4(tab.df[:, :, r]) .* a4
        θs = G4(st.θ, tab.cθ[:, :, r])
        line = sline(z4; f0=bl .* (θs[:, :, :, near] .- G4(st.θ, tab.cθf[:, :, r])), df=df, s=S4(sp.ls, ln), α=S4(sp.lα, ln),
                     near=near, far=zeros(Int, K * D), wc=fill(0.5, K * D))
        g = g .+ rs(sum(rs(df .+ 0.0 .* z4, size(z4, 1), size(df, 2), D, K); dims=3), size(z4, 1), size(df, 2), 1, K)
        lmeta = D
    end
    q = tab.gq[:, :, r]
    G = size(q, 2) ÷ K
    gs = tab.gcol[:, :, r]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    κ = G4(cp.κg, q)
    sl = slotmap(G, K)
    ω = G4(st.ω, gs)
    qadj = ifelse.(sreal, soc_qadj4(k.Δt, ks4, h4, ηi4, ηo4, qt4, soc.e0, soc.e10), 0.0)
    hd = c4(m3(tab.hd[:, r]) .+ z) .> 0.5                      # (C, B, 1, 1): the headroom chart
    f = stx_follow(κ, ω, gon .& (absd.(κ) .>= k.κmin), r0, g, K, qadj, hd)
    kk = skinks(z4; Q=f.Q, g=ifelse.(f.act, g, 0.0), P=f.P, e=f.e, nm=f.nm, on=ifelse.(f.act, 1.0, 0.0))
    x = f.x
    lim = stx_bounds(z, f, g)
    gen = gen4(st, cp, sp, z4, q, gs, sl; ak=x, kid=sl)
    tb = TermBatchS(z; gen=gen, soc=soc, line=line, kk=kk, r0=r0, lim=lim)
    return tb, (a4, ae, x, gs, G, K, lmeta)
end

function commit_stx(st, tab, r, t, dr, aux, tb, ::Val{lines}) where {lines}
    a4, ae, x, gs, G, K, D = aux
    t4 = c4(t)
    e = scadd4(st.e, tab.ce0[:, :, r], t4 .* ae)              # every changed instant once: the first instant of its slot
    Δ = unitΔ(x, tb, t, slotmap(G, K), true)
    ω = scadd4(st.ω, gs, Δ)
    rr = scadd4(st.r, tab.cr[:, :, r], msk(dr4(dr), a4 .+ 0.0 .* t4))
    θ = st.θ
    if lines
        θ = scadd4(st.θ, tab.cθ[:, :, r], t4 .* M4(tab.dθ[:, :, r]) .* a4)
    end
    return FlatState(θ, ω, st.uc, e, st.u, rr)
end

for K in STX_BUCKETS, lines in (false, true)
    f = stxsym(K, lines)
    @eval begin
        family_rounds(::Val{$(QuoteNode(f))}, tp::Topo, M::DeviceModel, cls, rng) = stx_rounds($(QuoteNode(f)), tp, M)
        site_cols(::Val{$(QuoteNode(f))}, tp::Topo, site, D::Int) = stx_cols(tp, site, $K, $lines)
        device_extra(::Val{$(QuoteNode(f))}, ht, tp) = (gon=Float64.(ht.gq .> 0),)
        build(::Val{$(QuoteNode(f))}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) =
            build_stx(st, cp, sp, tab, r, k, Val($lines))
        commit_tb(::Val{$(QuoteNode(f))}, st, tab, r, t, dr, aux, tb) = commit_stx(st, tab, r, t, dr, aux, tb, Val($lines))
    end
    # eight kept roots per secondary quantity: the balance residual of a slot bends at every clamp of its
    # pro-rata followers on both pieces of their kink and at the storage injection's kinks, and with
    # hundreds of slots per site one slot with five sign changes would hold the whole site (root guard)
    @eval nroots(::Val{$(QuoteNode(f))}) = Val(8)
    FOOT[f] = vcat([(:cr, :r, true), (:cew, :e, true), (:cer, :e, false), (:ce1, :e, false), (:gcol, :ω, true)],
                   lines ? [(:cθw, :θ, true), (:cθr, :θ, false), (:cθf, :θ, false)] : Tuple{Symbol,Symbol,Bool}[])
end

# ---------------------------------------------------------------------------------------------------
# :X, the slack exchange (docs/st_hierarchy.md §2.4): the storage of a class in a cell exchanges energy
# between the two halves of a window against the dispatch of the same nodes, every slot in proportion to
# its own slack, so that all walls are reached together (R4) instead of the nearest one.
# ---------------------------------------------------------------------------------------------------

"""
Host data of an `:X` site (layout of `:S`, `stx_cols`) per slot: the half's sign `hs` (+1: the storage's
output falls and the dispatch rises for t > 0; −1: the reverse; 0 padding), the unit's weight `wu` (MWh of
the exchange per unit t: the energy capacity at plan time, carried by the site's `ae`), and the prefix
indices + 1 of the unit's run (`irun`: the slot before its first; `iend`: its last), its half (`is0`,
`is1`: before the first and the last of the half) and `sfst` (1 at the first slot of a half: it carries
the half's share Jacobian); the window's first instant is read only (`cer`).
"""
function stxx_cols(tp::Topo, site, K::Int)
    s = stxsites(tp)[site[1]]
    base = stx_cols(tp, site, K, false)
    n = nslots(s)
    nw = length(s.win)
    n1 = nw ÷ 2
    hs, wu, irun, is0, is1, iend, sfst = zeros(K), zeros(K), zeros(Int, K), zeros(Int, K), zeros(Int, K), zeros(Int, K), zeros(K)
    cew, cer = copy(base.cew), copy(base.cer)
    for j in 1:n
        r0 = ((j - 1) ÷ nw) * nw + 1                       # first slot of the unit's run (node-major, window order)
        p = j - r0 + 1                                     # position in the window
        first = p <= n1
        sg = first ? 1.0 : -1.0
        hs[j] = s.chart == 0 ? sg : -sg
        wu[j] = s.ae[j]
        irun[j] = r0                                       # prefix indices + 1 (an index table's 0 is padding)
        is0[j] = first ? r0 : r0 + n1
        is1[j] = first ? r0 + n1 : r0 + nw
        iend[j] = r0 + nw
        sfst[j] = (p == 1 || p == n1 + 1) ? 1.0 : 0.0
        if p == 1 && base.ce0[j] > 0                      # the window's first instant is read only
            cew[j], cer[j] = 0, base.ce0[j]
        end
    end
    return merge(base, (cew=cew, cer=cer, hs=hs, wu=wu, irun=irun, is0=is0, is1=is1, iend=iend, sfst=sfst))
end

"Prefix sums of x (C, B, 1, K) along the slots with a leading zero, flattened (C, B (K+1)): column b + i B holds Σ_{j ≤ i} x[:, b, 1, j]."
function slot_prefix(x)
    C, B, _, K = size(x)
    xk = permutedims(rs(x, C, B, K), (3, 1, 2))           # (K, C, B)
    cs = cat(0.0 .* xk[1:1, :, :], cumsum1(xk); dims=1)   # (K + 1, C, B)
    return rs(permutedims(cs, (2, 3, 1)), C, B * (K + 1))
end
"Gather of a slot-prefix array at the prefix indices i (B, K) of every site: (C, B, 1, K)."
prefix_at(Xf, i) = G4(Xf, reshape(collect(1:size(i, 1)), :, 1) .+ i .* size(i, 1))

"""
Term batch of an `:X` round. Per slot j (storage unit u at node n, step τ, half sign h = hs): the storage
slack R (its output down to 0 for h = +1, up to its rating for h = −1, MW), the followers' slack F (their
headroom for h = +1, their output for h = −1, over the units that can move that way), m = max(min(R, F), 0).
For t > 0 the unit moves E = t w_u MWh: in every half its output changes by −h E m_j/(M Δt) at slot j
(M = Σ m over the half; Δt the step), the followers by the opposite (their headroom or output scaled per
slot), so every slot's residual stays and every slot's slack falls in proportion: m_j(t) = m_j (1 − E/(MΔt)).
The SoC follows (a prefix sum of the release changes over the unit's window; 0 at both ends). The curve is a
coordinate line of the chart (E, the shares m_j/M, the differences R − F, the followers' shares) with the
Jacobian Π_halves (1 − E/(MΔt))^(n−1) Π_slots (1 − ΔP_j/F_j)^(g_j−1) (kink data with Q = 1, e = 0), and the
line is restricted to E < M Δt in every half of every unit (hard bounds) where the chart lives.
"""
function build_stxx(st, cp, sp, tab, r, k)
    on = m3(tab.on[:, r])
    cr = tab.cr[:, :, r]
    K = size(cr, 2)
    z = 0.0 .* g3(st.r, cr[:, 1])
    z4 = c4(z)
    a4 = c4(ifelse.(on .> 0.0, 1.0, 0.0) .+ z)
    su = tab.su[:, :, r]
    hs = M4(tab.hs[:, :, r]) .* a4
    e0, e1 = G4(st.e, tab.ce0[:, :, r]), G4(st.e, tab.ce1[:, :, r])
    ks4, ws4 = G4(cp.ks, su), G4(cp.ws, su)
    h4, ηi4, ηo4, qt4, mc4 = S4(sp.sh, su), S4(sp.sηin, su), S4(sp.sηout, su), S4(sp.sqt, su), S4(sp.smc, su)
    Δt = k.Δt
    ρ = h4 .* (clamp01.(e0) .- clamp01.(e1)) ./ Δt .+ qt4                 # release (capacity units)
    out = ks4 .* ηo4 .* ρ                                                  # grid output (MW) in the discharge regime
    # a unit moves only if every instant of its window is inside its box (the release is then linear in t on
    # the line's region, which keeps them inside: hard bounds below); per slot also ρ > 0 and below the rating
    pre(i) = tab[i][:, :, r] .- 1
    outb = ifelse.((e0 .< 0.0) .| (e0 .> 1.0) .| (e1 .< 0.0) .| (e1 .> 1.0), 1.0, 0.0)
    ob = slot_prefix(outb)
    uok = (prefix_at(ob, pre(:iend)) .- prefix_at(ob, pre(:irun))) .== 0.0
    real = (hs .!= 0.0) .& uok .& (ρ .> 0.0) .& (ηo4 .* ρ .< 1.0) .& (ks4 .* h4 ./ Δt .>= k.κmin)
    Rs = ifelse.(hs .> 0.0, out, ks4 .* (1.0 .- ηo4 .* ρ))
    q = tab.gq[:, :, r]
    G = size(q, 2) ÷ K
    gs = tab.gcol[:, :, r]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    κ = G4(cp.κg, q)
    ω = G4(st.ω, gs)
    sl = slotmap(G, K)
    up = hs[:, :, :, sl] .> 0.0                                            # the followers rise for t > 0
    vf = gon .& (absd.(κ) .>= k.κmin) .& ifelse.(up, ω .< 1.0, ω .> 0.0)
    sum_slot(x) = rs(sum(rs(x .+ 0.0 .* κ, size(κ, 1), size(κ, 2), G, K); dims=3), size(κ, 1), size(κ, 2), 1, K)
    F = sum_slot(ifelse.(vf, ifelse.(up, κ .* (1.0 .- ω), κ .* ω), 0.0))
    nf = sum_slot(ifelse.(vf, 1.0, 0.0))
    m = ifelse.(real, max.(min.(Rs, F), 0.0), 0.0)
    act = m .> 1e-9 .* (1.0 .+ absd.(Rs) .+ absd.(F))
    # a unit moves only if both halves of its window have an active slot (its energy returns at the end)
    is0, is1, irun = pre(:is0), pre(:is1), pre(:irun)
    na = slot_prefix(ifelse.(act, 1.0, 0.0))
    nown = prefix_at(na, is1) .- prefix_at(na, is0)
    nrun = prefix_at(na, pre(:iend)) .- prefix_at(na, irun)
    act = act .& (nown .> 0.0) .& (nrun .- nown .> 0.0)
    m = ifelse.(act, m, 0.0)
    # half sums M and active counts, per slot (the half it belongs to)
    mf = slot_prefix(m)
    nfp = slot_prefix(ifelse.(act, 1.0, 0.0))
    Mh = prefix_at(mf, is1) .- prefix_at(mf, is0)
    nh = prefix_at(nfp, is1) .- prefix_at(nfp, is0)
    wu = M4(tab.wu[:, :, r]) .* a4
    Ms = ifelse.(Mh .> 0.0, Mh, 1.0)
    pw = ifelse.(act, wu .* m ./ (Ms .* Δt), 0.0)                          # |power change| per unit t at the slot (MW)
    dout = .-hs .* pw                                                      # storage output change per unit t
    # the SoC: release change dρ = dout/(ks ηout); e_{τ+1} − e_τ changes by −(Δt/h) dρ; prefix over the unit's run
    dρ = ifelse.(act, dout ./ ifelse.(act, ks4 .* ηo4, 1.0), 0.0)
    de = ifelse.(act, .-(Δt ./ h4) .* dρ, 0.0)
    df_ = slot_prefix(de)
    jj = 0 .* irun .+ rs(collect(0:K-1), 1, K)                            # the slot's own prefix index (j − 1)
    ae = (prefix_at(df_, jj) .- prefix_at(df_, irun))                      # Σ of de over the run's slots before j
    ae1 = ae .+ de
    hasu = hs .!= 0.0                                                      # the site's slots (padding: hs = 0)
    ae, ae1 = ifelse.(hasu, ae, 0.0), ifelse.(hasu, ae1, 0.0)
    soc = ssoc(z4, K; e0=e0, ae=ae, e10=e1, ae1=ae1, k=ks4, w=ws4, h=h4, ηin=ηi4, ηout=ηo4, qt=qt4, mc=mc4, slot=collect(1:K))
    r0 = G4(st.r, cr)
    # followers: the opposite of the storage output change, split by headroom (rising) or output (falling)
    dP = .-dout                                                            # MW per unit t at the slot
    Fs = ifelse.(F .> 0.0, F, 1.0)
    x = ifelse.(vf .& act[:, :, :, sl], dP[:, :, :, sl] .* ifelse.(up, 1.0 .- ω, ω) ./ Fs[:, :, :, sl], 0.0)
    gen = gen4(st, cp, sp, z4, q, gs, sl; a=x)
    # Jacobian: per slot (1 − |dP| t / F)^(nf − 1), per half at its first slot (1 − w t/(M Δt))^(n − 1)
    one4 = 0.0 .* r0 .+ 1.0
    cf = ifelse.(act, pw ./ Fs, 0.0)
    ch = ifelse.((M4(tab.sfst[:, :, r]) .> 0.0) .& (Mh .> 0.0), wu ./ (Ms .* Δt), 0.0)
    nmf = ifelse.(act, nf .- 1.0, 0.0)
    nmh = ifelse.(ch .> 0.0, nh .- 1.0, 0.0)
    cf = ifelse.(nmf .> 0.0, cf, 0.0)                                      # a factor of power 0 is no factor
    chj = ifelse.(nmh .> 0.0, ch, 0.0)
    kk = skinks(z4; Q=cat(one4, one4; dims=4), g=cat(.-cf, .-chj; dims=4), P=cat(one4, one4; dims=4), e=0.0 .* cat(one4, one4; dims=4),
                nm=cat(nmf, nmh; dims=4), on=cat(ifelse.(cf .> 0.0, 1.0, 0.0), ifelse.(chj .> 0.0, 1.0, 0.0); dims=4))
    # hard bounds (the region where the chart and every membership above live): t < M Δt / w for every half
    # (both halves' slacks fall for t > 0); for t < 0 the storage's slack in the other direction (its output
    # to 0 where it rises, to its rating where it falls); every instant of a moving unit inside [0, 1]
    red4(x, f) = rs(f(x; dims=4), size(z)...)
    tmax = red4(ifelse.(ch .> 0.0, 1.0 ./ ifelse.(ch .> 0.0, ch, 1.0), Inf), minimum)
    Sopp = ifelse.(hs .> 0.0, ks4 .* (1.0 .- ηo4 .* ρ), out)
    tneg = red4(ifelse.(act, .-Sopp ./ ifelse.(act, pw, 1.0), -Inf), maximum)
    bnd(v, a, lohi) = ifelse.(a .> 0.0, (lohi .- v) ./ ifelse.(a .> 0.0, a, 1.0), ifelse.(a .< 0.0, (lohi .- v) ./ ifelse.(a .< 0.0, a, -1.0), 0.0))
    blo = red4(ifelse.(ae .> 0.0, bnd(e0, ae, 0.0), ifelse.(ae .< 0.0, bnd(e0, ae, 1.0), -Inf)), maximum)
    bhi = red4(ifelse.(ae .> 0.0, bnd(e0, ae, 1.0), ifelse.(ae .< 0.0, bnd(e0, ae, 0.0), Inf)), minimum)
    lim = (lo=min.(max.(tneg, blo), 0.0), hi=max.(min.(tmax, bhi), 0.0), box=z .> 1.0)
    tb = TermBatchS(z; gen=gen, soc=soc, kk=kk, r0=r0, lim=lim)
    return tb, (a4, ae, x, gs, G, K)
end

function commit_stxx(st, tab, r, t, dr, aux, tb)
    a4, ae, x, gs, G, K = aux
    t4 = c4(t)
    e = scadd4(st.e, tab.ce0[:, :, r], t4 .* ae)
    ω = scadd4(st.ω, gs, x .* t4)
    rr = scadd4(st.r, tab.cr[:, :, r], msk(dr4(dr), a4 .+ 0.0 .* t4))
    return FlatState(st.θ, ω, st.uc, e, st.u, rr)
end

"Family of an `:X` site: `:stxx{K}` (the layout of `:S` with the slack exchange)."
stxxsym(K::Int) = Symbol(:stxx, K)
for K in STX_BUCKETS
    f = stxxsym(K)
    @eval begin
        family_rounds(::Val{$(QuoteNode(f))}, tp::Topo, M::DeviceModel, cls, rng) = stx_rounds($(QuoteNode(f)), tp, M)
        site_cols(::Val{$(QuoteNode(f))}, tp::Topo, site, D::Int) = stxx_cols(tp, site, $K)
        device_extra(::Val{$(QuoteNode(f))}, ht, tp) = (gon=Float64.(ht.gq .> 0),)
        build(::Val{$(QuoteNode(f))}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) = build_stxx(st, cp, sp, tab, r, k)
        commit_tb(::Val{$(QuoteNode(f))}, st, tab, r, t, dr, aux, tb) = commit_stxx(st, tab, r, t, dr, aux, tb)
        nroots(::Val{$(QuoteNode(f))}) = Val(8)
    end
    FOOT[f] = [(:cr, :r, true), (:cew, :e, true), (:cer, :e, false), (:ce1, :e, false), (:gcol, :ω, true)]
end
