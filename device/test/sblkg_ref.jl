# The cell–class aggregate blocks as they were before the partition tree (move_scaling.md §2.2): one
# group per storage class and country (the CPU's `storage_ms_sweep!` groups, single units included),
# every site padded to the largest group of the whole partition, rounds of the j-th group of every
# country × the two block parities, every block. Reference of the regression check of test_sblkg.jl
# (the country-level groups of the new families against these sites). Test-only code, included into
# ESMDevice by that test (`Base.include(D, …)`); not a production path. The kernel (`build_block`,
# `commit_block`) is the production one: only the groups, the padding and the rounds differ.

"Cell–class groups per country (the former `block_groups`): per cell the device units of each class, ascending."
function ref_country_groups(P::ML.Problem, ix::DeviceIndex)
    E = P.E
    cellof = E.flow === nothing ? E.parts[2] : E.flow.cell
    groups = Dict{Tuple{Int,Int},Vector{Int}}()
    for (q, (si, i)) in enumerate(ix.sidx)
        push!(get!(groups, (cellof[E.stors[si].bus[i]], si), Int[]), q)
    end
    cells = sort(unique(first.(keys(groups))))
    return [[groups[k] for k in sort([k for k in keys(groups) if k[1] == c])] for c in cells]
end
"Padded width of the former sites: the largest group of the partition (the former `block_umax`)."
ref_umax(groups) = maximum((length(g) for c in groups for g in c); init=1)

"The former groups of the reference families (set by the test)."
const REF_GROUPS = Ref{Any}(nothing)

"The former rounds: the j-th group of every country × the two parities of the blocks of one offset, every block."
function ref_group_rounds(L::Int, tp::Topo, rng; h=nothing)
    T = tp.T
    o = rand(rng, 0:L-1)
    starts = filter(b -> b >= 2, collect(1+o:L:T-L-1))
    np = size(profiles(tp, L), 2)
    seas = profile_seasons(tp, L)
    compat(b0) = h === nothing ? collect(1:np) : findall(s -> s == 0 || s == ML.season(b0, h), seas)
    gr = REF_GROUPS[]
    rounds = Vector{Vector{Tuple}}()
    for j in 1:maximum(length.(gr); init=0), par in (1, 2)
        sites = Tuple[]
        for (bi, b0) in enumerate(starts)
            isodd(bi) == (par == 1) || continue
            for c in gr
                length(c) >= j && push!(sites, (c[j], b0, rand(rng, compat(b0))))
            end
        end
        push!(rounds, sites)
    end
    return rounds
end

"The former family of length L (`:refsblkg{L}`, LINEAR `:refsblkgL{L}`)."
refsym(L, lin) = Symbol(lin ? :refsblkgL : :refsblkg, L)
for L in BLOCK_LENGTHS, lin in (false, true)
    nm = refsym(L, lin)
    @eval begin
        family_rounds(::Val{$(QuoteNode(nm))}, tp::Topo, M::DeviceModel, cls, rng) = ref_group_rounds($L, tp, rng; h=round(Int, M.Δt))
        site_cols(::Val{$(QuoteNode(nm))}, tp::Topo, site, D::Int) = block_cols(tp, site, $L, ref_umax(REF_GROUPS[]))
        device_extra(::Val{$(QuoteNode(nm))}, ht, tp) = (gon=Float64.(ht.gq .> 0), W=copy(tp === nothing ? profiles($L) : profiles(tp, $L)))
        build(::Val{$(QuoteNode(nm))}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) =
            build_block(st, cp, sp, tab, r, k, Val($L), Val($lin), $(QuoteNode(nm)))
        commit_tb(::Val{$(QuoteNode(nm))}, st, tab, r, t, dr, aux, tb) = commit_block(st, tab, r, t, dr, aux, tb)
    end
    FOOT[nm] = FOOT[blkgsym(L, 2, lin)]
end
