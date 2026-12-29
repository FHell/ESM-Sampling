# Blocks of stores from their couplings, for the preconditioners of cg.jl and of barrier/gpu (one text for both).
"""
The stores of a node as one piece, for the start of `merge_blocks`: at every node (nodes: one number per store) those that have a coupling above `least` with any store at all. They see one price in every step, whatever the lines do, so a swap between them is as soft as it can be, and blocks that cut them apart do
not know it (theory/33 §33.21). A node with more than `most` of them stays in single stores. Returns the pieces of two or more stores, and how many nodes had too many.
"""
function node_pieces(A, most, nodes; least)
    n = size(A, 1); length(nodes) == n || error("nodes: one per store"); at = Dict{Int,Vector{Int}}(); for q in 1:n; any(i -> i != q && A[i, q] > least, 1:n) && push!(get!(() -> Int[], at, nodes[q]), q); end
    l = sort!([I for I in values(at) if length(I) > 1]; by=first); return (; pieces=filter(I -> length(I) <= most, l), over=count(I -> length(I) > most, l))
end
"""
Blocks of at most `most` stores from the couplings A (symmetric to the bit): again and again the two blocks with the largest sum of A between them / sqrt(size size) become one, down to `least`. Sorted lists. nodes: per store its node: the merging starts from `node_pieces`, made of the stores with a coupling above `near`; nothing: from single stores.
"""
function merge_blocks(A, most; least=0.02, nodes=nothing, near=least)
    n = size(A, 1); W = copy(A); lists = [[i] for i in 1:n]; best = zeros(Int, n); val = zeros(n); len = ones(Int, n); score(a, b) = @inbounds a == b || len[b] == 0 || len[a] + len[b] > most ? 0.0 : W[b, a] / sqrt(len[a] * len[b])
    join!(a, b) = (append!(lists[a], lists[b]); empty!(lists[b]); len[a] += len[b]; len[b] = 0; val[b] = 0.0; best[b] = 0; @views(W[:, a] .+= W[:, b]); @views(W[a, :] .= W[:, a]); nothing)
    nodes === nothing || for I in node_pieces(A, most, nodes; least=near).pieces, b in I[2:end]; join!(I[1], b); end
    look!(a) = (v = 0.0; k = 0; for b in 1:n; s = score(a, b); s > v && ((v, k) = (s, b)); end; val[a] = v; best[a] = k; nothing); Threads.@threads for a in 1:n; len[a] > 0 && look!(a); end      # every block's best partner is kept
    while true
        v, a = findmax(val); v > least || break; a, b = minmax(a, best[a]); join!(a, b)
        for c in 1:n; len[c] == 0 && continue; c == a || best[c] in (a, b) ? look!(c) : (s = score(c, a); s > val[c] && ((val[c], best[c]) = (s, a))); end
    end; return sort!(sort!.(filter(!isempty, lists)); by=first)
end
"the stores `large` as one block, the others as `merge_blocks` has them (large empty: all of them)"
function merge_blocks(A, most, large; least=0.02, nodes=nothing, near=least)
    isempty(large) && return merge_blocks(A, most; least, nodes, near); rest = setdiff(axes(A, 1), large); return sort!(push!([rest[l] for l in merge_blocks(A[rest, rest], most; least, near, nodes=nodes === nothing ? nothing : nodes[rest])], sort(large)); by=first)
end
