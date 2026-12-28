# The order of the work with the factor of a step, the same for all steps because the pattern is the same: tables made once on the CPU (runs without a GPU).
#
# Solves in few passes (theory/33_gpu.md §33.7 b, Lemma 116). The coordinates in layers by their height above the leaves of the elimination tree; the product of a layer's elimination steps is one sparse matrix P (columns: the layer), so L^-1 = P_s ... P_1 takes one product per layer, L^-T their transposes
# in the other order. The rows of a product lie side by side as slices of m lanes with rows of nearly equal length, a barrier after each pass (`sweep!`). The answer is the same bit by bit in every run (the test of the round needs that). The factor itself: `factor_table`.
const NL = 64
"lanes of a step in its solves: more than a small grid can fill cost time (H100, 128 and 256: 0.24 and 0.31 ms at 164 coordinates, 0.39 and 0.41 at 904, 9.1 and 7.9 at 5 548)"
lanes_of(nx) = nx < 2000 ? 128 : 256
"the ends of s layers of heights with the fewest numbers in their products; cost[a, b]: numbers of a layer of the heights a to b"
function layer_ends(cost, s)
    H = size(cost, 1); best = cost[1, :]; from = [zeros(Int, H)]; for _ in 2:s; new = copy(best); f = zeros(Int, H); for b in 2:H, a in 2:b; c = best[a-1] + cost[a, b]; c < new[b] && ((new[b], f[b]) = (c, a - 1)); end; push!(from, f); best = new; end
    ends = [H]; for q in s:-1:2; e = from[q][ends[1]]; e == 0 || pushfirst!(ends, e); end; return ends
end
"rows (out, [(number, place of the vector)]) as slices of m lanes, long rows in pieces (places after nx) that a second pass adds up. out: i: v_i += the sum; i > nx: v_i = it; -i: the sum goes to column i of the result"
function slices!(X, rows, m, nx)
    n = [length(r[2]) for r in rows]; cost(c) = (l = sort!([w for k in n for w in (k <= c ? [k] : [fill(c, fld(k, c)); k % c > 0 ? [k % c] : Int[]])]; rev=true); sum(q -> l[q] + 2, 1:m:length(l)) + 8maximum(k -> k <= c ? 0 : cld(k, c), n)); caps = unique(round.(Int, exp.(range(log(8), log(max(9, maximum(n))), 40)))); c = argmin(cost, caps)
    A = Tuple[]; B = Tuple[]; z = 0; for (o, e) in rows; length(e) <= c && (push!(A, (o, e)); continue); q = Tuple{Int,Int}[]; for f in Iterators.partition(e, c); z += 1; push!(A, (nx + z, collect(f))); push!(q, (0, nx + z)); end; push!(B, (o, q)); end; X.most[] = max(X.most[], z)
    for L in (A, B); isempty(L) && continue; sort!(L; by=r -> -length(r[2]), alg=MergeSort)
        for part in Iterators.partition(L, m); w = length(part[1][2]); k = length(part); push!(X.count, k); push!(X.width, w); push!(X.at, length(X.idx)); push!(X.num, L === A ? length(X.from) : -1); append!(X.out, first.(part)); append!(X.out, zeros(Int, m - k)); for q in 1:w, r in part; p, i = q <= length(r[2]) ? r[2][q] : (0, 1); push!(X.idx, i); L === A && push!(X.from, p); end; end; push!(X.pass, length(X.count) + 1); end
end
"""
The tables of the solves with m lanes: columns of the products (p, rows), the work that makes them (path of a column, places of the entries of L), forward F and backward B (per slice its lanes, width, places of its vector and of its numbers, results; pass: its slices, 0: a layer ends; from: which numbers of the products), coordinates by layer,
the last first (order, op). As many layers as cost least: numbers with those that fill up the slices, over the lanes, and 3 per pass, which orders the times measured at 164, 904 and 5 548 coordinates with 2 to 16 layers.
"""
function layered(s, nx, m; counts=2:12)
    col = diff(s.Lp); up = [col[j] > 1 ? Int(s.Li[s.Lp[j]+1]) : 0 for j in 1:nx]; high = ones(Int, nx); for j in 1:nx; up[j] == 0 || (high[up[j]] = max(high[up[j]], high[j] + 1)); end; H = maximum(high)
    cost = zeros(Int, H, H); for j in 1:nx; a = high[j]; k = j; far = 0; for b in a:H; while up[k] != 0 && high[up[k]] <= b; k = up[k]; far += 1; end; cost[a, b] += far + col[k]; end; end; for b in 1:H, a in b-1:-1:1; cost[a, b] += cost[a+1, b]; end
    best = nothing; for n in counts; n <= max(H, first(counts)) || break; X = layered(s, nx, m, up, high, layer_ends(cost, n)); (best === nothing || X.price < best.price) && (best = X); end; return best
end
function layered(s, nx, m, up, high, ends)
    layer = [searchsortedfirst(ends, h) for h in high]; place = zeros(Int, nx); table() = (; pass=[1], count=Int[], width=Int[], at=Int[], num=Int[], out=Int[], idx=Int[], from=Int[], most=Ref(0))
    p = [1]; rows = Int[]; path = Int[]; pp = [1]; map_ = Int[]; mp = Int[]; for j in 1:nx
        I = [j]; while up[I[end]] != 0 && layer[up[I[end]]] == layer[j]; push!(I, up[I[end]]); end; k = I[end]; r = [I; s.Li[s.Lp[k]+1:s.Lp[k+1]-1]]; place[r] .= eachindex(r); for q in I; push!(path, q); push!(mp, length(map_)); append!(map_, place[s.Li[s.Lp[q]+1:s.Lp[q+1]-1]]); end; append!(rows, r); push!(p, length(rows) + 1); push!(pp, length(path) + 1); end
    F, B = table(), table(); lists = [findall(==(l), layer) for l in eachindex(ends)]; for (l, I) in enumerate(lists)
        D = Dict{Int,Vector{Tuple{Int,Int}}}(); for j in I, z in p[j]:p[j+1]-1; push!(get!(() -> Tuple{Int,Int}[], D, rows[z]), (z, j)); end; slices!(F, [(layer[i] == l ? -i : i, D[i]) for i in sort!(collect(keys(D)))], m, nx); push!(F.pass, 0); end
    for I in reverse(lists); slices!(B, [(-j, [(z, rows[z]) for z in p[j]:p[j+1]-1]) for j in I], m, nx); push!(B.pass, 0); end; price = sum(X -> length(X.from) / m + 3count(>(0), X.pass), (F, B)); most = max(F.most[], B.most[]); plain(X) = Base.structdiff(X, (; most=0))
    return (; n=length(rows), p, path, pp, map=map_, mp, F=plain(F), B=plain(B), order=reduce(vcat, reverse(lists)), op=cumsum([1; length.(reverse(lists))]), nl=length(lists), most, nv=nx + most, price, sizes=length.(lists))
end

"""
The factorisation, depth after depth from the leaves: entry e = (i, j) of a column of this depth is  L[e] - sum_k L[i, k] L[j, k]  over the columns k below, then the diagonals, then the rest of the columns over them. Per depth the entries
(place in L), sorted so that the longest sums come first, and the pairs (place of (i, k), place of (j, k)) of every entry; diagonals: `cols`, off: entries that are not diagonals, oc: their columns.
"""
function factor_table(S)
    nx = length(S.depth); D = maximum(S.depth); at = [findall(==(d), S.depth) for d in 1:D]; pairs = [Tuple{Int,Int}[] for _ in S.Li]
    for k in 1:nx, q in S.Lp[k]+1:S.Lp[k+1]-1; j = S.Li[q]; e = S.Lp[j]; for p in q:S.Lp[k+1]-1; while S.Li[e] != S.Li[p]; e += 1; end; push!(pairs[e], (p, q)); end; end
    ents = Int[]; ep = [1]; cols = Int[]; cp = [1]; off = Int[]; oc = Int[]; op = [1]; pp = [1]; a = Int[]; b = Int[]
    for d in D:-1:1
        E = [p for j in at[d] for p in S.Lp[j]:S.Lp[j+1]-1]; sort!(E; by=e -> -length(pairs[e]), alg=MergeSort)
        for e in E; push!(ents, e); for (x, y) in pairs[e]; push!(a, x); push!(b, y); end; push!(pp, length(a) + 1); end; push!(ep, length(ents) + 1)
        append!(cols, at[d]); push!(cp, length(cols) + 1); for j in at[d], p in S.Lp[j]+1:S.Lp[j+1]-1; push!(off, p); push!(oc, j); end; push!(op, length(off) + 1)
    end
    return (; n=D, ep, ents, pp, a, b, cp, cols, op, off, oc)
end
