# Spatial hierarchy of the site choices (docs/move_scaling.md §2.2, §3.2): the sub-cells of the
# partition tree, size buckets, and the thinned packing of (group, time block) sites into rounds of a
# fixed shape. Host code only (plan and redraw time); the families that use it (`:sblkg{L}u{U}`,
# blocks.jl) keep their kernels.
#
# * `tree_cells`: the cells of the node tree of a nested partition restricted to a node support, read
#   from the model's own Haar basis (`ML.haar_basis(parts, support; edges)`, model.md §2.2): every
#   column of that basis lives on one cell of the tree (the top cell, the bisections of the countries
#   along the Fiedler order of their quotient graph, the countries, the bisections of a country's
#   nodes), so the column supports are exactly the tree's cells with at least two support nodes.
# * `size_bucket`: the padded width of a group (the smallest bucket bound at or above its size).
# * `pack_thinned`: draw n of the (group, block) pairs of one family uniformly at random (a host draw,
#   independent of the state) and pack them first-fit into R rounds of at most B sites, such that no
#   two sites of a round share a node in the same or in adjacent blocks; `thinned_shape` fixes (R, B)
#   once per family by a trial with a fixed seed, so that every redraw has the plan's table shape.

"""
    tree_cells(parts, support; edges=nothing, minsize=2) -> Vector{NamedTuple}

The cells of the node tree of the nested partition `parts` (label vectors over all nodes, coarse →
fine, as `E.parts`: network, countries, nodes) restricted to the nodes `support`, with at least
`minsize` support nodes: one entry per distinct support of a column of `ML.haar_basis(parts,
support; edges)`, in the basis order (coarse to fine). Each entry: `nodes` (sorted), `q` the finest
partition level whose one cell contains it, `whole` whether it is that cell's whole support (else a
bisection between children of that cell), `level` = 2q − whole (1 the top cell, 2 the bisections
between countries, 3 a country, 4 the bisections inside a country for the three-level partition)
and `depth` the number of cells of the same level that strictly contain it.
"""
function tree_cells(parts::Vector{<:AbstractVector}, support::Vector{Int}; edges=nothing, minsize::Int=2)
    sup = sort(unique(support))
    U, _, _ = ML.haar_basis(parts, sup; edges=edges)
    seen = Set{Vector{Int}}()
    cells = Vector{Vector{Int}}()
    for j in 1:size(U, 2)
        c = sup[findall(!iszero, U[:, j])]
        (length(c) >= minsize && !(c in seen)) || continue
        push!(seen, c); push!(cells, c)
    end
    insup(lab, v) = count(n -> parts[lab][n] == v, sup)              # support nodes of a cell of level lab
    out = NamedTuple{(:nodes, :q, :whole, :level, :depth),Tuple{Vector{Int},Int,Bool,Int,Int}}[]
    for c in cells
        q = findlast(lab -> all(==(lab[c[1]]), lab[c]), parts)       # finest level with one cell holding c
        whole = length(c) == insup(q, parts[q][c[1]])
        push!(out, (nodes=c, q=q, whole=whole, level=2q - Int(whole), depth=0))
    end
    for (i, a) in enumerate(out)
        d = count(b -> b.level == a.level && length(b.nodes) > length(a.nodes) && issubset(a.nodes, b.nodes), out)
        out[i] = merge(a, (depth=d,))
    end
    return out
end

"Name of a tree level (`tree_cells`) of the three-level partition: net (top), above (between countries), country, inside."
level_name(level::Int) = level == 1 ? "net" : level == 2 ? "above" : level == 3 ? "country" : level == 4 ? "inside" : "l$level"

"The default bucket bounds of the group sizes: every power of two (padding below 2×)."
const GROUP_BUCKETS = Tuple(2^j for j in 1:14)
"Padded width of a group of U members: the smallest bound of `bounds` at or above U."
function size_bucket(U::Int, bounds=GROUP_BUCKETS)
    i = findfirst(>=(U), bounds)
    i === nothing && error("group of $U members above the largest bucket $(last(bounds))")
    return bounds[i]
end

"""
Candidate stream of `pack_thinned`: the indices 1 … P in a random order (a random permutation when
P ≤ 4n, else uniform draws without repetition, at most min(P, 8n) of them).
"""
function candidate_order(rng, P::Int, n::Int)
    P <= 4n && return randperm(rng, P)
    seen = Set{Int}()
    out = Int[]
    while length(out) < min(P, 8n)
        k = rand(rng, 1:P)
        k in seen && continue
        push!(seen, k); push!(out, k)
    end
    return out
end

"""
    pack_thinned(rng, gnodes, nslot, n, R, B, N) -> Vector{Vector{Tuple{Int,Int}}}

Draw (group, slot) pairs, `gnodes[g]` the nodes of group g and slot 1 … `nslot` its time block, in a
uniformly random order (`candidate_order`), and place each in the first of the R rounds that holds
fewer than B sites and no site sharing one of its nodes at the same or an adjacent slot; a pair that
fits nowhere is passed over. Stops when n pairs are placed or the candidates are used up. Returns
the R rounds (vectors of (g, slot)). A host draw: the choice reads only the structure and the RNG.
"""
function pack_thinned(rng, gnodes::Vector{Vector{Int}}, nslot::Int, n::Int, R::Int, B::Int, N::Int)
    rounds = [Tuple{Int,Int}[] for _ in 1:R]
    (n <= 0 || nslot <= 0 || isempty(gnodes)) && return rounds
    occ = falses(N, nslot + 2, R)                     # node × slot (one padding slot at each end) × round
    placed = 0
    for k in candidate_order(rng, length(gnodes) * nslot, n)
        g, i = divrem(k - 1, nslot) .+ 1
        ns = gnodes[g]
        for r in 1:R
            length(rounds[r]) < B || continue
            any(m -> occ[m, i, r] | occ[m, i+1, r] | occ[m, i+2, r], ns) && continue
            for m in ns; occ[m, i+1, r] = true; end
            push!(rounds[r], (g, i))
            placed += 1
            break
        end
        placed == n && break
    end
    return rounds
end

"""
    thinned_shape(gnodes, nslot, n, N; seed, rmax=64, trials=4, headroom=1.1) -> (R, B)

The round shape of a thinned family: the smallest R (≤ `rmax`) for which `pack_thinned` places
⌈headroom · n⌉ sites in R rounds of ⌈headroom · n / R⌉ in each of `trials` trials with fixed seeds
(the headroom keeps the greedy packing of n sites from missing more than a rare site in other draws),
and B = ⌈1.02 n / R⌉ (a 2 % slack in the rounds' size). Deterministic, so the plan and its redraws
share it.
"""
function thinned_shape(gnodes::Vector{Vector{Int}}, nslot::Int, n::Int, N::Int; seed::Integer=1, rmax::Int=64, trials::Int=4,
                       headroom::Real=1.1)
    n <= 0 && return (0, 0)
    nt = min(ceil(Int, headroom * n), length(gnodes) * nslot)
    for R in 1:rmax
        all(j -> sum(length, pack_thinned(MersenneTwister(seed + j), gnodes, nslot, nt, R, cld(nt, R), N)) == nt, 1:trials) &&
            return (R, cld(ceil(Int, 1.02n), R))
    end
    return (rmax, cld(ceil(Int, 1.02n), rmax))
end
