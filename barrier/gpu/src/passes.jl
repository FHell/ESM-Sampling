# The order of the work with the factor of a step, the same for all steps because the pattern is the same: tables made once on the CPU (runs without a GPU).
#
# Solves. A pass: up to NL lanes side by side, lane l does  v[out] = (v[src] - sum_s val[l, s] v[idx[l, s]]) scale[l];  a barrier after each. All reads are of numbers that earlier passes have finished and no two lanes write
# to the same place, so the answer is the same bit by bit in every run (the test of the round needs that).
#   level   coordinates of one depth of the elimination tree, independent of each other; every one collects from below (backward: from above). A long row is cut into pieces, whose sums the next pass adds up
#   block   the coordinates of several depths, at most NL: they collect from outside, then one pass multiplies with the inverse of their triangle of L, in place of one wait per depth. Near the root, where a depth has one or two
# `stages` chooses which depths form blocks, for the shortest sequence. The factor itself: `factor_table`.
const NL = 64
const ONE, MINUS, NIL = -1, -2, 0                          # in place of a position in L: 1, -1, 0 (padding)
const PLAIN, SUMS, DOWN, UP = 0, 1, 2, 3                   # kinds of a pass; DOWN, UP: v <- W v, the block's inverse triangle and its transpose
struct Pass; out::Vector{Int}; src::Vector{Int}; scale::Vector{Int}; val::Matrix{Int}; idx::Matrix{Int}; kind::Int; block::Int; end      # val, scale: positions in L (scale: of a diagonal, whose inverse is taken)
"lanes (out, src, scale, [(position, idx)...]) as passes of at most NL lanes; nil: a place that is always 0"
function lanes!(P, L, nil)
    sort!(L; by=l -> -length(l[4]), alg=MergeSort)
    for part in Iterators.partition(L, NL)
        w = maximum(l -> length(l[4]), part); val = fill(NIL, NL, w); idx = fill(nil, NL, w); out = zeros(Int, NL); src = fill(nil, NL); sc = fill(ONE, NL)
        for (l, (o, s, c, e)) in enumerate(part); out[l] = o; src[l] = s; sc[l] = c; for (k, (p, i)) in enumerate(e); val[l, k] = p; idx[l, k] = i; end; end; push!(P, Pass(out, src, sc, val, idx, any(==(MINUS), val) ? SUMS : PLAIN, 0))
    end
    return P
end
cost(P) = sum(p -> (p.kind >= DOWN ? length(p.out) : size(p.val, 2)) + 4, P; init=0)          # numbers one after the other; 4: what a pass costs beside them, a guess
"what the passes of `pull` cost for rows of these lengths, by the best cut; and the cut (0: no work)"
function cut(n)
    n = filter(>(0), n); isempty(n) && return 0, 0; best = (typemax(Int), 0); w(l) = (sort!(l; rev=true); sum(q -> l[q] + 4, 1:NL:length(l); init=0))
    for cap in unique(round.(Int, exp.(range(log(maximum(n)), log(max(1, minimum(n))), 48)))); long = filter(>(cap), n); cap < maximum(n) && sum(l -> cld(l, cap), long) > NL && continue
        best = min(best, (w([filter(<=(cap), n); [r for l in long for r in (fill(cap, fld(l, cap)); l % cap > 0 ? [l % cap] : Int[])]]) + w([cld(l, cap) for l in long]), cap)); end
    return best
end
"rows (coordinate, scale, entries), independent of each other, with the cut that makes the shortest sequence"
function pull(rows, nx, nil)
    rows = filter(r -> r[2] != ONE || !isempty(r[3]), rows); isempty(rows) && return Pass[]; cap = max(1, cut([length(r[3]) for r in rows])[2]); A = Tuple[]; B = Tuple[]; n = 0
    for (k, c, e) in rows
        if length(e) <= cap; push!(A, (k, k, c, e)); else
            q = Tuple{Int,Int}[]; for f in Iterators.partition(e, cap); n += 1; push!(A, (nx + n, nil, ONE, collect(f))); push!(q, (MINUS, nx + n)); end; push!(B, (k, k, c, q))      # a piece holds minus its sum
        end
    end
    Q = lanes!(Pass[], A, nil); return isempty(B) ? Q : lanes!(Q, B, nil)
end
"""
Passes of v <- L^-1 v and of v <- L^-T v, and the blocks (lists of coordinates). v has nx + NL + 1 places, the last always 0. Shortest sequence over all ways to cut the depths 1:D into levels and blocks; blocks = false: levels only.
"""
function passes(S; blocks=true)
    nx = length(S.depth); nil = nx + NL + 1; at = [findall(==(d), S.depth) for d in 1:maximum(S.depth)]; n = cumsum([0; length.(at)])
    row(k, keep) = [(S.Rpos[q], S.Rj[q]) for q in S.Rp[k]:S.Rp[k+1]-1 if keep(S.depth[S.Rj[q]])]; col(j, keep) = [(p, S.Li[p]) for p in S.Lp[j]+1:S.Lp[j+1]-1 if keep(S.depth[S.Li[p]])]
    level(d) = (pull([(k, S.Lp[k], row(k, >(0))) for k in at[d]], nx, nil), pull([(k, S.Lp[k], col(k, >(0))) for k in at[d]], nx, nil))
    function block(a, b, number)                           # depths a to b
        I = sort!(reduce(vcat, at[a:b])); own(kind) = Pass(I, Int[], Int[], zeros(Int, 0, length(I)), reshape(I, 1, :), kind, number)
        return [pull([(k, ONE, row(k, >(b))) for k in I], nx, nil); own(DOWN)], [pull([(k, ONE, col(k, <(a))) for k in I], nx, nil); own(UP)]
    end
    below(a, b) = [(count(q -> S.depth[S.Rj[q]] > b, S.Rp[k]:S.Rp[k+1]-1), count(p -> S.depth[S.Li[p]] < a, S.Lp[k]+1:S.Lp[k+1]-1)) for d in a:b for k in at[d]]      # numbers from outside the depths a:b, forward and backward
    price(a, b, own) = (q = below(a, b); cut(first.(q))[1] + cut(last.(q))[1] + 2own); best = [0; fill(typemax(Int), length(at))]; from = zeros(Int, length(at))      # best[d + 1]: depths 1:d
    for d in eachindex(at)
        best[d+1] = best[d] + price(d, d, 4); from[d] = d; blocks || continue
        for a in d-1:-1:1; n[d+1] - n[a] <= NL || break; c = best[a] + price(a, d, n[d+1] - n[a] + 4); c < best[d+1] && ((best[d+1], from[d]) = (c, a)); end
    end
    cuts = UnitRange{Int}[]; d = length(at); while d > 0; push!(cuts, from[d]:d); d = from[d] - 1; end      # from the leaves to the root
    F = Pass[]; B = Pass[]; lists = Vector{Int}[]
    for c in cuts; length(c) == 1 ? (X = level(c[1])) : (push!(lists, sort!(reduce(vcat, at[c]))); X = block(first(c), last(c), length(lists))); append!(F, X[1]); B = [X[2]; B]; end
    return F, B, lists
end
"""
The passes as tables. The lanes of a pass are sorted by length, so in every column the lanes 1:count work and the rest are idle: only the numbers that are needed are stored (`from`: their position in L, or ONE),
column after column, and neighbouring lanes read neighbouring numbers. Per pass: its first column (columns: scale, numbers...), its width, its kind. idx: out, src, idx... A block has its coordinates in the column of `out`, `start`: where its
matrix W begins in the numbers of all blocks (`block_starts`), and no numbers here.
"""
function tables(P, starts)
    w = [p.kind >= DOWN ? 0 : size(p.val, 2) for p in P]; at = cumsum([1; w .+ 1])[1:end-1]; from = Int[]; start = Int[]; count_ = Int[]; pad(v) = [v; fill(0, NL - length(v))]
    for p in P
        if p.kind >= DOWN; push!(start, starts[p.block]); push!(count_, length(p.out)); continue; end
        n = findlast(>(0), p.out); push!(start, length(from)); push!(count_, n); append!(from, p.scale[1:n])
        for k in axes(p.val, 2); c = something(findlast(!=(NIL), p.val[:, k]), 0); all(!=(NIL), p.val[1:c, k]) || error("lanes not sorted"); push!(start, length(from)); push!(count_, c); p.kind == SUMS || append!(from, p.val[1:c, k]); end
    end
    return (; n=length(P), w=Int32.(w), at=Int32.(at), kind=Int32.([p.kind for p in P]), start=Int32.(start), count=Int32.(count_), idx=Int32.(reduce(hcat, [p.kind >= DOWN ? hcat(pad(p.out), zeros(Int, NL)) : hcat(p.out, p.src, p.idx) for p in P]))), from
end
block_starts(lists) = cumsum([0; length.(lists) .^ 2])     # W: n x n, column after column; W[i, j] = W[j, i] = (L_BB^-1)[i, j] for i >= j, so that both directions read along the lanes
"where the entries of L_BB are in L: (block's list) -> n x n positions, 0: no entry"
function block_positions(S, I)
    P = zeros(Int, length(I), length(I)); for (j, c) in enumerate(I), p in S.Lp[c]:S.Lp[c+1]-1; i = searchsortedfirst(I, S.Li[p]); i <= length(I) && I[i] == S.Li[p] && (P[i, j] = p); end; return P
end
"the numbers of the tables for one step's factor"
gather(from, Lx, isdiag) = [f == ONE ? 1.0 : isdiag[f] ? 1 / Lx[f] : Lx[f] for f in from]
"the same solve on the CPU for one step, to check the tables"
function run_passes!(v, X, val, W)
    n = length(v); v = [v; zeros(NL + 1)]
    for q in 1:X.n
        c = X.at[q]; i = c + q - 1; m = X.count[c]; I = X.idx[1:m, i]
        if X.kind[q] >= DOWN; M = reshape(W[X.start[c]+1:X.start[c]+m^2], m, m); new = (X.kind[q] == DOWN ? LowerTriangular(M) : UpperTriangular(M)) * v[I]
        else; new = map(1:m) do l; s = 0.0; for k in 1:X.w[q]; l <= X.count[c+k] && (s += (X.kind[q] == SUMS ? -1.0 : val[X.start[c+k]+l]) * v[X.idx[l, i+1+k]]); end; (v[X.idx[l, i+1]] - s) * val[X.start[c]+l]; end; end
        v[I] .= new
    end
    return v[1:n]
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
