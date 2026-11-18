# Phase 3, part 3: storage multiscale block moves (CPU `prep_storage_ms!`, `storage_ms_sweep!`:
# splateau and sshape, SoC form), one storage unit per site (`:sblk{L}`), or the units of one storage
# class in one cell of the partition tree (`:sblkg{L}u{U}`, below; docs/system/moves/storage.md).
#
# A site moves the state of charge of one unit at the instants b0+j, j = 0 … L, by w_j·t with a
# profile w (w_0 = 0): the plateau w = (0, 1, …, 1) moves energy from step b0 to step b0+L; a shape
# φ (length L+1, zero ends) moves it inside the block. The power at step b0+j changes by
# κ_s (w_{j+1} − w_j) (w_{L+1} = 0); every such step is compensated at the unit's node, pro rata
# with a kink and the Jacobian step (T2, models without requirement tracking) or with the learned
# coefficients (LINEAR). As on the CPU's block pool, the commitment of the compensating units
# follows at every step of the block.
#
# Terms of a site: L+1 SoC terms (steps b0 … b0+L), L+1 balance slots, (L+1)·G generator terms and
# (L+2)·G commitment terms (steps b0−1 … b0+L, each with the arguments of both of its steps).
# Rounds: blocks of one parity (start offset o, stride L, every other block) × one storage slot per
# node; families are bucketed by L (`:sblk2`, `:sblk4`, … and `:sblkL2`, … for LINEAR), each with
# its own profile table (plateau and shapes as rows).
#
# Aggregates: the groups are the cells of the class's tree (`block_groups`, hier.jl `tree_cells`) at
# every level, from pairs of nodes to the class's whole network; families per length and bucket width
# U (a power of two, `size_bucket`), each site padded to U units; per length the families together
# hold about `group_budget` × the one-unit family's unit-blocks per sweep (`group_sites`), drawn as
# (group, block) pairs on the host and packed into rounds of a fixed shape (`pack_thinned`).

const BLOCK_LENGTHS = (2, 4, 8, 16, 32)
"Module-level default profile tables, L → (L+1, P), column 1 the plateau (`set_profiles!`; a plan copies them, `sched_ctx`)."
const PROFILES = Dict{Int,Matrix{Float64}}()
"L → season class of every default profile column (0: any season; 1–4: DJF, MAM, JJA, SON of the block start)."
const PROFILE_SEASON = Dict{Int,Vector{Int}}()

"""
Profile table of length L, (W, seasons): the plateau, then the shape columns `shapes` ((L+1) × S,
zero ends), with the season class of each shape (`seasons`, 0: any). A site draws its profile among
the columns of its block's season and those of any season (`block_rounds`).
"""
profile_table(L::Int, shapes=zeros(L + 1, 0); seasons=zeros(Int, size(shapes, 2))) =
    (hcat(vcat(0.0, ones(L)), shapes), vcat(0, collect(Int, seasons)))

"The default profiles of length L (`profile_table`); a plan made afterwards copies them (`sched_ctx`)."
function set_profiles!(L::Int, shapes=zeros(L + 1, 0); seasons=zeros(Int, size(shapes, 2)))
    PROFILES[L], PROFILE_SEASON[L] = profile_table(L, shapes; seasons=seasons)
    return PROFILES[L]
end

"""
Learned storage shapes (CPU `AdaptiveModes.shapes[(:soc, L, season)]`, `adaptive_block_sweep!`) as
the profile table of block length L: per season class `nper` columns (the learned shapes, or the
plateau while none is learned), after the plateau and the fixed shapes `fixed`. The table keeps its
shape when the shapes are relearned, so the device tables rebuilt after relearning (`device_table`)
upload without recompilation. Returns (W, seasons).
"""
function learned_profile_table(L::Int, AM=nothing; fixed=zeros(L + 1, 0), nper::Int=2)
    cols, seas = Any[fixed], Int[zeros(Int, size(fixed, 2))...]
    plat = vcat(0.0, ones(L))
    for cl in 1:4
        Φ = AM === nothing ? nothing : get(AM.shapes, (:soc, L, cl), nothing)
        for j in 1:nper
            push!(cols, Φ !== nothing && j <= size(Φ, 2) ? Φ[:, j] : plat)
            push!(seas, cl)
        end
    end
    return profile_table(L, hcat(cols...); seasons=seas)
end
"`learned_profile_table` as the default profiles of length L (`set_profiles!`)."
function set_learned_profiles!(L::Int, AM=nothing; kw...)
    PROFILES[L], PROFILE_SEASON[L] = learned_profile_table(L, AM; kw...)
    return PROFILES[L]
end
"The default profile table of length L (the plateau if none is set)."
profiles(L) = get(PROFILES, L) do
    set_profiles!(L)
end
"The default profile entry (W, seasons) of length L, a copy (`sched_ctx`)."
profile_entry(L) = (copy(profiles(L)), copy(get(PROFILE_SEASON, L, zeros(Int, size(profiles(L), 2)))))
"The profile table W of length L of a plan (`tp.ctx.profiles`), or the default without a plan."
profiles(tp::Topo, L) = tp.ctx.profiles[L][1]
"The season classes of the profile columns of length L of a plan."
profile_seasons(tp::Topo, L) = tp.ctx.profiles[L][2]

blksym(L, lin) = Symbol(lin ? :sblkL : :sblk, L)

"Rounds of block length L: offset o, stride L, blocks of one parity × storage slot j; a profile per site."
function block_rounds(L::Int, tp::Topo, rng; offset=nothing, h=nothing)
    T = tp.T
    o = offset === nothing ? rand(rng, 0:L-1) : offset
    starts = collect(1+o:L:T-L-1)                            # steps b0 … b0+L and the commitment term at b0−1
    starts = filter(b -> b >= 2, starts)
    Sm = maximum(length.(tp.nodestor); init=0)
    np = size(profiles(tp, L), 2)
    seas = profile_seasons(tp, L)
    compat(b0) = h === nothing ? collect(1:np) : findall(s -> s == 0 || s == ML.season(b0, h), seas)
    rounds = Vector{Vector{Tuple}}()
    for j in 1:Sm, par in (1, 2)
        sites = Tuple[]
        for (bi, b0) in enumerate(starts)
            isodd(bi) == (par == 1) || continue
            for n in 1:tp.N
                length(tp.nodestor[n]) >= j || continue
                push!(sites, (tp.nodestor[n][j], b0, rand(rng, compat(b0))))
            end
        end
        push!(rounds, sites)
    end
    return rounds
end

"""
Columns of a block site of the units `s` (one unit, or a cell–class group of units at distinct nodes),
padded to U units: SoC instants, residual of every unit's node, generators per step (b0−1 … b0+L+1).
"""
function block_cols(tp::Topo, site, L::Int, U::Int=1)
    T = tp.T
    s, b0, p = site
    us = s isa Integer ? [s] : collect(s)
    G = gmax(tp)
    Z(n) = zeros(Int, n)
    ce, cr, gq, gcol, cew, cer, gw, grd = Int[], Int[], Int[], Int[], Int[], Int[], Int[], Int[]
    for u in 1:U
        if u > length(us)
            append!(ce, Z(L + 2)); append!(cr, Z(L + 1)); append!(gq, Z(G)); append!(gcol, Z((L + 3) * G))
            append!(cew, Z(L)); append!(cer, Z(2)); append!(gw, Z((L + 1) * G)); append!(grd, Z(2G))
            continue
        end
        su = us[u]
        n = tp.snode[su]
        c = [colτ(T, b0 + j, su) for j in 0:L+1]              # instants b0 … b0+L+1
        gc(j) = padv([colτ(T, b0 + j, q) for q in tp.nodegens[n]], G)
        append!(ce, c); append!(cr, [colτ(T, b0 + j, n) for j in 0:L]); append!(gq, padv(tp.nodegens[n], G))
        append!(gcol, reduce(vcat, [gc(j) for j in -1:L+1]))
        # footprint fields: written (instants b0+1 … b0+L, generator steps b0 … b0+L), read only (the rest)
        append!(cew, c[2:L+1]); append!(cer, [c[1], c[L+2]]); append!(gw, reduce(vcat, [gc(j) for j in 0:L]))
        append!(grd, vcat(gc(-1), gc(L + 1)))
    end
    return (s=padv(us, U), uon=Float64[u <= length(us) for u in 1:U], p=p, ce=ce, cr=cr, gq=gq, gcol=gcol, cc=cr,
            cew=cew, cer=cer, gw=gw, grd=grd)
end

"""
Cell–class groups of the storage units for the aggregate block moves (`:sblkg{L}u{U}`, `:sblkgL{L}u{U}`;
`block_groups`): the units of one storage class at the nodes of one cell of the partition tree, at
every level of the tree (move_scaling.md §2.2). Fields per group g: `units[g]` (device storage units,
ascending), `nodes[g]` (their nodes, one unit per node), `class[g]` (index into `E.stors`), `level[g]`
and `depth[g]` (`tree_cells`: 1 the top cell, 2 between countries, 3 a country, 4 inside a country),
`bucket[g]` (padded width, `size_bucket`); `buckets` the bucket widths present, `nunits` the device
storage units S (the reference of the budget).
"""
struct BlockGroups
    units::Vector{Vector{Int}}
    nodes::Vector{Vector{Int}}
    class::Vector{Int}
    level::Vector{Int}
    depth::Vector{Int}
    bucket::Vector{Int}
    buckets::Vector{Int}
    nunits::Int
end

"""
The default cell–class groups of a plan made without `sources` (`set_sources!`, or a test): a plan
holds its own (`tp.ctx.groups`, from `plan(…; sources)` or this default).
"""
const BLOCK_GROUPS = Ref{Any}(nothing)

"""
    block_groups(P, ix; bounds=GROUP_BUCKETS) -> BlockGroups

The groups of the aggregate blocks: for every storage class, the tree of its own utilization field's
Haar basis (the partition `E.parts` restricted to the class's nodes, children ordered along the
Fiedler order of the transfer graph, `tree_cells`), every cell with at least two units as one group
of the class's units in that cell. A single unit is the `:sblk` move. The groups of one level and
class partition the class's units of the cells of that level; groups of different levels nest. They
depend on the network, the partition and the storage classes only.
"""
function block_groups(P::ML.Problem, ix::DeviceIndex; bounds=GROUP_BUCKETS)
    E = P.E
    edges = ML.transfer_edges(E.sys)
    unitat = Dict{Tuple{Int,Int},Int}()                       # (class, node) → device unit
    for (q, (si, i)) in enumerate(ix.sidx)
        key = (si, E.stors[si].bus[i])
        haskey(unitat, key) && error("two units of storage class $si at node $(key[2]): the groups need one per node")
        unitat[key] = q
    end
    units, nodes, class, level, depth = Vector{Vector{Int}}(), Vector{Vector{Int}}(), Int[], Int[], Int[]
    for si in sort(unique(first.(ix.sidx)))
        sup = sort([n for ((s, n), _) in unitat if s == si])
        for c in tree_cells(E.parts, sup; edges=edges)
            us = sort([unitat[(si, n)] for n in c.nodes])
            push!(units, us); push!(nodes, sort(c.nodes)); push!(class, si); push!(level, c.level); push!(depth, c.depth)
        end
    end
    bk = [size_bucket(length(u), bounds) for u in units]
    return BlockGroups(units, nodes, class, level, depth, bk, sort(unique(bk)), length(ix.sidx))
end

"""
The default ratio of the aggregate blocks' budget (`plan(…; group_budget)`, the configuration's
`storage_group_budget`): per block length L the aggregate families together hold about this many
times the padded unit-blocks of the single-unit family `:sblk{L}` (S units × the blocks of L), split
equally among the buckets present.
"""
const GROUP_BUDGET = Ref(2.0)

"Blocks of length L of a T-step year at offset o: starts b0 with steps b0−1 … b0+L+1 inside the year."
block_starts(T::Int, L::Int, o::Int) = filter(b -> b >= 2, collect(1+o:L:T-L-1))
"The fewest blocks of length L over the offsets (the reference of the site counts: the same for every draw)."
min_blocks(T::Int, L::Int) = minimum(length(block_starts(T, L, o)) for o in 0:L-1)

"""
    group_sites(groups, U, nb, ρ) -> Int

Sites per sweep of the aggregate family of bucket width U with nb blocks: the budget ρ·S·nb padded
unit-blocks of the length split equally among the buckets present, ⌊ρ S nb / (n_buckets U)⌉, at
least one, at most every (group, block) pair of the bucket. Larger groups get proportionally fewer
sites; the families of one length together hold at most ρ S nb padded unit-blocks.
"""
function group_sites(gr::BlockGroups, U::Int, nb::Int, ρ::Real)
    ng = count(==(U), gr.bucket)
    (ng == 0 || nb <= 0) && return 0
    return clamp(round(Int, ρ * gr.nunits * nb / (length(gr.buckets) * U)), 1, ng * nb)
end

"""
Rounds of the aggregate family of length L and bucket width U: a random offset, `group_sites` of the
bucket's (group, block) pairs drawn uniformly and packed into the family's fixed round shape
(`thinned_shape`, cached in the plan's context: the same for the plan and every redraw), so that no
two sites of a round share a node in the same or adjacent blocks; a profile per site (its block's
season or any). Every choice is a host draw independent of the state.
"""
function block_group_rounds(L::Int, U::Int, tp::Topo, rng; h=nothing)
    gr = tp.ctx.groups
    gr === nothing && return Vector{Vector{Tuple}}()
    gs = findall(==(U), gr.bucket)
    T = tp.T
    nbmin = min_blocks(T, L)
    n = isempty(gs) ? 0 : group_sites(gr, U, nbmin, tp.ctx.group_budget)
    n == 0 && return Vector{Vector{Tuple}}()
    gnodes = gr.nodes[gs]
    R, B = get!(tp.ctx.gshape, (L, U)) do
        thinned_shape(gnodes, nbmin, n, tp.N; seed=1000 * L + U)
    end
    o = rand(rng, 0:L-1)
    starts = block_starts(T, L, o)
    np = size(profiles(tp, L), 2)
    seas = profile_seasons(tp, L)
    compat(b0) = h === nothing ? collect(1:np) : findall(s -> s == 0 || s == ML.season(b0, h), seas)
    packed = pack_thinned(rng, gnodes, length(starts), n, R, B, tp.N)
    return [Tuple[(gr.units[gs[g]], starts[i], rand(rng, compat(starts[i]))) for (g, i) in r] for r in packed]
end

"Family of the aggregate blocks of length L and bucket width U (`:sblkg{L}u{U}`, LINEAR `:sblkgL{L}u{U}`)."
blkgsym(L, U, lin) = Symbol(lin ? :sblkgL : :sblkg, L, :u, U)
"""
The aggregate families of the bucket widths `buckets` (every bound of `GROUP_BUCKETS` without a group
table; `groups.buckets` with one), share-preserving or LINEAR (`lin`), all block lengths.
"""
group_families(lin::Bool, groups=nothing; lengths=BLOCK_LENGTHS) =
    Tuple(blkgsym(L, U, lin) for L in lengths for U in (groups === nothing ? GROUP_BUCKETS : groups.buckets))
"""
    blkinfo(f) -> (L, U, lin) or nothing

Block length, bucket width (1 for the one-unit `:sblk{L}`) and the LINEAR flag of a block family.
"""
function blkinfo(f::Symbol)
    m = match(r"^sblk(g?)(L?)(\d+)(?:u(\d+))?$", string(f))
    m === nothing && return nothing
    (m[1] == "g") == (m[4] !== nothing) || return nothing
    return (parse(Int, m[3]), m[4] === nothing ? 1 : parse(Int, m[4]), m[2] == "L")
end

for L in BLOCK_LENGTHS, lin in (false, true), U in (1, GROUP_BUCKETS...)
    grp = U > 1
    nm = grp ? blkgsym(L, U, lin) : blksym(L, lin)
    rounds_ = grp ? :(block_group_rounds($L, $U, tp, rng; h=round(Int, M.Δt))) : :(block_rounds($L, tp, rng; h=round(Int, M.Δt)))
    @eval begin
        family_rounds(::Val{$(QuoteNode(nm))}, tp::Topo, M::DeviceModel, cls, rng) =
            ($lin || !tracking(M) || error("block T2 needs a model without requirement tracking (use :sblkL…)");
             $rounds_)
        site_cols(::Val{$(QuoteNode(nm))}, tp::Topo, site, D::Int) = block_cols(tp, site, $L, $U)
        device_extra(::Val{$(QuoteNode(nm))}, ht, tp) = (gon=Float64.(ht.gq .> 0), W=copy(tp === nothing ? profiles($L) : profiles(tp, $L)))
        build(::Val{$(QuoteNode(nm))}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) =
            build_block(st, cp, sp, tab, r, k, Val($L), Val($lin), $(QuoteNode(nm)))
        commit(::Val{$(QuoteNode(nm))}, st::FlatState, tab, r, t, dr, aux) = error("block commits use commit_tb")
        commit_tb(::Val{$(QuoteNode(nm))}, st, tab, r, t, dr, aux, tb) = commit_block(st, tab, r, t, dr, aux, tb)
    end
    FOOT[nm] = [(:cew, :e, true), (:cer, :e, false), (:cr, :r, true), (:gw, :ω, true), (:gw, :uc, true),
                (:grd, :ω, false), (:grd, :uc, false)]
    # LINEAR aggregates (models with line losses): six kept roots per secondary quantity. With four, the root
    # guard held 0.3–6 % of the sites at 40 nodes × 6 h, more the wider the group (a site is held when any
    # of its U(L+1) slots bends more often); with six none, at 1.29× the slope-jump entries
    (grp && lin) && @eval nroots(::Val{$(QuoteNode(nm))}) = Val(6)
end

"Profile weights w_1 … w_L of the sites' profile ids (1, B, 1, L) (w_0 = w_{L+1} = 0 are static)."
function block_weights4(tab, r, L)
    pid = tab.p[:, r]
    W = tab.W[2:L+1, :]                                       # (L, P) static table (a device array)
    return M4(permutedims(W[:, pid]))
end

"""
Term batch of a block site of U storage units (one unit, or the units of one storage class in one
cell, `:sblkg…`), each at its own node, all with the same profile (equal utilization change, as the
CPU's `prep_storage_ms!` for a cell–class group). Columns unit-major: per unit its L+1 SoC terms
(steps b0 … b0+L, balance slots (u, j)), per unit and step its node's G compensation columns.
"""
function build_block(st, cp, sp, tab, r, k, ::Val{L}, ::Val{lin}, fam::Symbol=blksym(L, lin)) where {L,lin}
    on = m3(tab.on[:, r])
    s = tab.s[:, :, r]                                        # (B, U)
    U = size(s, 2)
    uon = M4(tab.uon[:, :, r])                                # (1, B, 1, U): real units of the site
    κs = G4(cp.ks, s) .* S4(sp.sh, s) ./ k.Δt                 # (C, B, 1, U)
    z = 0.0 .* g3(cp.ks, s[:, 1])
    z4 = c4(z)
    w = block_weights4(tab, r, L) .* c4(ifelse.(on .> 0.0, 1.0, 0.0))     # (C|1, B, 1, L)
    zw = 0.0 .* w[:, :, :, 1:1]
    wa1 = cat(zw, w; dims=4)                                  # w_0 … w_L
    wb1 = cat(w, zw; dims=4)                                  # w_1 … w_{L+1}
    rep(x) = catn(fill(x, U), 4)                              # the profile for every unit
    perstep(x) = x[:, :, :, repeat(1:U; inner=L + 1)]         # a per-unit field at the U(L+1) SoC columns
    um = perstep(uon)
    wa, wb = rep(wa1) .* um, rep(wb1) .* um
    G = size(tab.gq, 2) ÷ U
    ce = tab.ce[:, :, r]                                      # (B, U(L+2)): instants b0 … b0+L+1 per unit
    i0 = [(u - 1) * (L + 2) + j for u in 1:U for j in 1:L+1]
    i1 = i0 .+ 1
    soc = ssoc(z4, U * (L + 1); e0=G4(st.e, ce[:, i0]), ae=wa, e10=G4(st.e, ce[:, i1]), ae1=wb,
               k=perstep(G4(cp.ks, s)), w=perstep(G4(cp.ws, s)), h=perstep(S4(sp.sh, s)), ηin=perstep(S4(sp.sηin, s)),
               ηout=perstep(S4(sp.sηout, s)), qt=perstep(S4(sp.sqt, s)), mc=perstep(S4(sp.smc, s)), slot=collect(1:U*(L+1)),
               mve=repeat(vcat(false, fill(true, L)), U), mve1=repeat(vcat(fill(true, L), false), U))
    r0 = G4(st.r, tab.cr[:, :, r])                            # (C, B, 1, U(L+1))
    dg = ifelse.(c4(on .+ z) .> 0.0, perstep(κs) .* (wb .- wa), 0.0)   # requirement change of every (unit, step) per unit t
    q = tab.gq[:, :, r]                                       # (B, U·G): the compensation units of every unit's node
    gcol = tab.gcol[:, :, r]                                  # (B, U(L+3)G): per unit, steps b0−1 … b0+L+1
    col(u, j, jj) = (u - 1) * (L + 3) * G + (j + 1) * G + jj   # unit u's node, step b0+j, unit jj
    cs = [col(u, j, jj) for u in 1:U for j in 0:L for jj in 1:G]
    gs = gcol[:, cs]
    qs = q[:, [(u - 1) * G + jj for u in 1:U for j in 0:L for jj in 1:G]]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    gons = gon[:, :, :, [(u - 1) * G + jj for u in 1:U for j in 0:L for jj in 1:G]]
    κ = G4(cp.κg, qs)
    nslot = U * (L + 1)
    sl = slotmap(G, nslot)
    if !lin
        ω = G4(st.ω, gs)
        v = gons .& (absd.(κ) .>= k.κmin)
        d = prorata4(κ, ω, v, r0, dg, nslot; qadj=soc_qadj4(k.Δt, soc.k, soc.h, soc.ηin, soc.ηout, soc.qt, soc.e0, soc.e10))
        kk = skinks(z4; Q=d.Q, g=ifelse.(d.act, dg, 0.0), P=d.P, e=d.e, nm=d.nm, on=ifelse.(d.act, 1.0, 0.0))
        x = ifelse.(d.act[:, :, :, sl] .& v, ω ./ ifelse.(d.act[:, :, :, sl], d.P[:, :, :, sl], 1.0), 0.0)
        gen = gen4(st, cp, sp, z4, qs, gs, sl; ak=x, kid=sl)
    else
        β = βof4(cp, sp, qs, G4(cp.cls, tab.cc[:, :, r])[:, :, :, sl])
        dgc = dg[:, :, :, sl]
        v = gons .& (absd.(κ) .>= k.κmin) .& (β .!= 0.0) .& (dgc .!= 0.0)
        x = ifelse.(v, β .* dgc ./ ifelse.(v, κ, 1.0), 0.0)
        kk = nothing
        gen = gen4(st, cp, sp, z4, qs, gs, sl; a=x)
    end
    uj = [c for c in 1:U*G if ucon(tab, c)]                   # committable compensation columns (unit node, unit slot)
    uc, ucq = nothing, nothing
    if !isempty(uj)
        ucq = ucflags(sp, q, uj, gon)
        nU = length(uj)
        # slopes of the committable columns at step b0+j: x at the column of (u, j, jj), c = (u−1)G + jj
        xi(j) = [((c - 1) ÷ G) * (L + 1) * G + j * G + (c - 1) % G + 1 for c in uj]
        xs(j) = x[:, :, :, xi(j)]
        ks(j) = [((c - 1) ÷ G) * (L + 1) + j + 1 for c in uj]
        gstep(j) = gcol[:, [col((c - 1) ÷ G + 1, j, (c - 1) % G + 1) for c in uj]]
        sets = [(cy=gstep(j), y=0 <= j ? xs(j) : nothing, ky=0 <= j ? ks(j) : nothing, cu=gstep(j),
                 u=0 <= j ? xs(j) .* ucq : nothing, ku=0 <= j ? ks(j) : nothing,
                 cu1=gstep(j + 1), u1=j + 1 <= L ? xs(j + 1) .* ucq : nothing, ku1=j + 1 <= L ? ks(j + 1) : nothing) for j in -1:L]
        uc = uc4s(st, cp, sp, z4, q[:, uj], ucq, sets, !lin)
    end
    tb = TermBatchS(z; gen=gen, uc=uc, soc=soc, kk=kk, r0=r0)
    return tb, (on, w, x, gs, ucq, uj, G, U, lin, um)
end

function commit_block(st, tab, r, t, dr, aux, tb)
    on, w, x, gs, ucq, uj, G, U, lin, um = aux
    L = size(w, 4)
    t4 = c4(t)
    iw = [(u - 1) * (L + 2) + j for u in 1:U for j in 2:L+1]   # instants b0+1 … b0+L of every unit (w_0 = 0)
    uw = um[:, :, :, [(u - 1) * (L + 1) + 1 for u in 1:U for _ in 1:L]]
    e = scadd4(st.e, tab.ce[:, iw, r], t4 .* catn(fill(w, U), 4) .* uw)
    nslot = U * (L + 1)
    Δ = unitΔ(x, tb, t, slotmap(G, nslot), !lin)
    ω = scadd4(st.ω, gs, Δ)
    uc = st.uc
    if ucq !== nothing
        cols = [((c - 1) ÷ G) * (L + 1) * G + j * G + (c - 1) % G + 1 for j in 0:L for c in uj]
        uc = scadd4(st.uc, gs[:, cols], Δ[:, :, :, cols] .* catn(fill(ucq, L + 1), 4))
    end
    rr = scadd4(st.r, tab.cr[:, :, r], msk(dr4(dr), c4(on .+ 0.0 .* t) .* um))
    return FlatState(st.θ, ω, uc, e, st.u, rr)
end
