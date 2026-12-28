# The solve with the factor of a step as a list of passes, the same for all steps because the pattern is the same (runs without a GPU).
# A pass: up to NL lanes side by side, lane l does  v[out] = (v[src] - sum_s val[l, s] v[idx[l, s]]) scale[l];  a barrier after each pass. All reads are of numbers that earlier passes have finished, and no two
# lanes write to the same place, so no atomics are needed and the answer is the same bit by bit in every run (the test of the round needs that).
#   far from the root   level after level of the elimination tree, every coordinate collects ("pull"); a long row is cut into pieces, whose sums the next pass adds up
#   near the root       single columns one after the other, at most NL coordinates in all: a finished one is taken from all others at once ("push"), one number per lane
const NL = 64
const ONE, MINUS, NIL = -1, -2, 0                          # in place of a position in L: 1, -1, 0 (padding)
struct Pass; out::Vector{Int}; src::Vector{Int}; scale::Vector{Int}; val::Matrix{Int}; idx::Matrix{Int}; end      # val, scale: positions in L (scale: of a diagonal, whose inverse is taken)
"lanes (out, src, scale, [(position, idx)...]) as passes of at most NL lanes; nil: a place that is always 0"
function lanes!(P, L, nil)
    sort!(L; by=l -> -length(l[4]), alg=MergeSort)
    for part in Iterators.partition(L, NL)
        w = maximum(l -> length(l[4]), part); val = fill(NIL, NL, w); idx = fill(nil, NL, w); out = zeros(Int, NL); src = fill(nil, NL); sc = fill(ONE, NL)
        for (l, (o, s, c, e)) in enumerate(part); out[l] = o; src[l] = s; sc[l] = c; for (k, (p, i)) in enumerate(e); val[l, k] = p; idx[l, k] = i; end; end; push!(P, Pass(out, src, sc, val, idx))
    end
    return P
end
cost(P) = sum(p -> size(p.val, 2) + 3, P; init=0)          # numbers one after the other; 3: what a pass costs beside them, a guess
"rows (coordinate, scale, entries), independent of each other, with the cut that makes the shortest sequence"
function pull!(P, rows, nx, nil)
    best = Pass[]; low = typemax(Int)
    for cap in 1:max(1, maximum(r -> length(r[3]), rows; init=1))
        A = Tuple[]; B = Tuple[]; n = 0
        for (k, c, e) in rows
            if length(e) <= cap; push!(A, (k, k, c, e)); else
                q = Tuple{Int,Int}[]; for f in Iterators.partition(e, cap); n += 1; push!(A, (nx + n, nil, ONE, collect(f))); push!(q, (MINUS, nx + n)); end; push!(B, (k, k, c, q))      # a piece holds minus its sum
            end
        end
        n <= NL || continue; Q = lanes!(Pass[], A, nil); isempty(B) || lanes!(Q, B, nil); c = cost(Q); c < low && ((best, low) = (Q, c))
    end
    return append!(P, best)
end
"passes of v <- L^-1 v and of v <- L^-T v; v has nx + NL + 1 places, the last always 0"
function passes(S)
    nx = length(S.depth); nil = nx + NL + 1; D = S.depth; at = [findall(==(d), D) for d in 1:maximum(D)]; top = findlast(<=(NL), cumsum(length.(at))); diag_(k) = S.Lp[k]
    row(k) = [(S.Rpos[q], S.Rj[q]) for q in S.Rp[k]:S.Rp[k+1]-1]; col(j) = [(p, S.Li[p]) for p in S.Lp[j]+1:S.Lp[j+1]-1]; near = reduce(vcat, at[1:top]); F = Pass[]; B = Pass[]
    for d in length(at):-1:top+1; pull!(F, [(k, diag_(k), row(k)) for k in at[d]], nx, nil); end
    pull!(F, [(k, D[k] == top ? diag_(k) : ONE, filter(e -> D[e[2]] > top, row(k))) for k in near], nx, nil)
    for d in top:-1:2; lanes!(F, Tuple[(k, k, D[k] == d - 1 ? diag_(k) : ONE, e) for k in near if D[k] < d for e in (filter(e -> D[e[2]] == d, row(k)),) if D[k] == d - 1 || !isempty(e)], nil); end
    lanes!(B, Tuple[(k, k, diag_(k), Tuple{Int,Int}[]) for k in at[1]], nil)
    for d in 1:top-1; lanes!(B, Tuple[(k, k, D[k] == d + 1 ? diag_(k) : ONE, e) for k in near if D[k] > d for e in (filter(e -> D[e[2]] == d, col(k)),) if D[k] == d + 1 || !isempty(e)], nil); end
    for d in top+1:length(at); pull!(B, [(k, diag_(k), col(k)) for k in at[d]], nx, nil); end
    return F, B
end
"""
The passes as tables. The lanes of a pass are sorted by length, so in every column the lanes 1:count work and the rest are idle: only the numbers that are needed are stored (`from`: their position in L, or ONE),
column after column, and neighbouring lanes read neighbouring numbers. Per pass: its first column (columns: scale, numbers...), its width, whether it only adds up pieces (sum: no numbers). idx: out, src, idx...
"""
function tables(P)
    w = [size(p.val, 2) for p in P]; at = cumsum([1; w .+ 1])[1:end-1]; from = Int[]; start = Int[]; count_ = Int[]; sums = Bool[]
    for p in P
        n = findlast(>(0), p.out); push!(sums, any(==(MINUS), p.val)); push!(start, length(from)); push!(count_, n); append!(from, p.scale[1:n])
        for k in axes(p.val, 2); c = something(findlast(!=(NIL), p.val[:, k]), 0); all(!=(NIL), p.val[1:c, k]) || error("lanes not sorted"); push!(start, length(from)); push!(count_, c); sums[end] || append!(from, p.val[1:c, k]); end
    end
    return (; n=length(P), w=Int32.(w), at=Int32.(at), sums, start=Int32.(start), count=Int32.(count_), idx=Int16.(reduce(hcat, [hcat(p.out, p.src, p.idx) for p in P])), from)
end
"the numbers of the tables for the factors Lx (position, step)"
gather(from, Lx, isdiag) = [from[i] == ONE ? 1.0 : isdiag[from[i]] ? 1 / Lx[from[i], t] : Lx[from[i], t] for i in eachindex(from), t in axes(Lx, 2)]
"the same solve on the CPU for one step, to check the tables"
function run_passes!(v, X, val)
    n = length(v); v = [v; zeros(NL + 1)]
    for q in 1:X.n
        c = X.at[q]; i = c + q - 1; new = map(1:X.count[c]) do l; s = 0.0; for k in 1:X.w[q]; l <= X.count[c+k] && (s += (X.sums[q] ? -1.0 : val[X.start[c+k]+l]) * v[X.idx[l, i+1+k]]); end; (v[X.idx[l, i+1]] - s) * val[X.start[c]+l]; end
        for l in eachindex(new); v[X.idx[l, i]] = new[l]; end
    end
    return v[1:n]
end
