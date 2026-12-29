# Blocks and labels of the preconditioner chosen anew at a chain's state (slow.jl, learn.jl): neither touches the law. Needs BG (src/BarrierGPU.jl).
include("pick.jl"); module Labels; end; pick!(Labels, joinpath(@__DIR__, "..", "..", "src", "cg.jl"), (:parts_by_hops, :split_labels))
"of a problem file: nodes, the lines and links between them, and per store its node and hours at full power"
grid_of(file) = (R = deserialize(file); (; R.N, ends=[zip(R.bus0, R.bus1)...; zip(R.lbus0, R.lbus1)...], node=R.snode, R.h))
"hops between nodes over lines and links"
function hops(N, ends)
    near = [Int[] for _ in 1:N]; for (a, b) in ends; push!(near[a], b); push!(near[b], a); end; H = fill(99.0, N, N)
    Threads.@threads for s in 1:N; H[s, s] = 0; list = [s]; for v in list, w in near[v]; w != s && H[w, s] == 99 && (H[w, s] = H[v, s] + 1; push!(list, w)); end; end; return H
end
"n -> per store its part of the grid of n parts, as barrier/src/cg.jl makes them. node: per store"
function parts_of(g, node)
    nodes = sort(unique(node)); H = hops(g.N, g.ends)[nodes, nodes]; weight = [count(==(v), node) for v in nodes]; at = [searchsortedfirst(nodes, v) for v in node]; return n -> Labels.parts_by_hops(H, weight, n)[at]
end
same_parts(a, b) = length(Set(zip(a, b))) == length(Set(a)) == length(Set(b))
"block of every store from the lists"
block_of(lists) = (b = zeros(Int, sum(length, lists)); for (i, l) in enumerate(lists); b[l] .= i; end; b)
"""
Blocks at the state of the chain C, from the variables of a round as they stand in C.w (`refresh!`, `shift!`, `auxiliaries!` before): `merge_blocks` of the couplings in the `spread_steps`; from_nodes: from the stores of a node together, those with a coupling above near. Positions of the stores in, positions out, ties decided as in the order of the problem (stores).
Returns the lists, per store its largest coupling and how many nodes have too many stores for one block.
"""
function blocks_at(C, most; least, node, stores, from_nodes, near=least)
    p = sortperm(stores); A = BG.coupling(C.S, C.w, BG.spread_steps(C.S.P.dims.T))[p, p]; l = BG.merge_blocks(A, most; least, near, nodes=from_nodes ? node[p] : nothing)
    return (; lists=[p[I] for I in l], strong=[maximum(@view A[:, i]) for i in invperm(p)], over=from_nodes ? BG.node_pieces(A, most, node[p]; least=near).over : 0)
end
"nodes with two or more stores in blocks of several; how many of them have these in different blocks (theory/scripts/check_cut_nodes.jl)"
function cut_nodes(block, node)
    n = zeros(Int, maximum(block)); for b in block; n[b] += 1; end; at = Dict{Int,Vector{Int}}(); for q in eachindex(block); n[block[q]] > 1 && push!(get!(() -> Int[], at, node[q]), block[q]); end; I = [b for b in values(at) if length(b) > 1]; return length(I), count(b -> length(unique(b)) > 1, I)
end
"share p of the stores that sits in swaps inside nodes between blocks (the same script)"
function inside(p, block, node); at = Dict{Int,Dict{Int,Float64}}(); for q in eachindex(p); g = get!(() -> Dict{Int,Float64}(), at, node[q]); g[block[q]] = get(g, block[q], 0.0) + p[q]; end; return sum(g -> (t = sum(values(g)); m = maximum(values(g)); 2min(m, t - m)), values(at)); end
"the memory of a chain back to the card, solver included"
free!(C) = (foreach(k -> (x = getfield(C, k); x isa BG.CuArray && BG.CUDA.unsafe_free!(x)), fieldnames(BG.Chain)); BG.release!(C.S); GC.gc(); BG.CUDA.reclaim(); nothing)
