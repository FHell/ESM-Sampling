# 33 §33.7, Lemma 116: a step's solve with L in few passes. The tree of the elimination is cut into layers; in a layer the product of its elimination steps is stored as one sparse matrix (a partial inverse), so a layer is one product without waits.
# Column j of a layer whose uppermost node above j is k has dist(j, k) + |column k| - 1 numbers off the diagonal. Which cuts give the fewest numbers with s passes? By depth (from the root) or by height (from the leaves), by dynamic programming.
#   julia --project=. -t 4 theory/scripts/check_passes.jl PROBLEM.jls [passes=30]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier
module Card; include(joinpath(@__DIR__, "..", "..", "barrier", "gpu", "src", "passes.jl")); end      # the passes of the card's kernels today
"cost[a, b]: numbers of the layer of levels a..b (diagonal included), b the one nearest to the root; lev: level of a node, growing towards the root"
function layers(parent, col, lev)
    H = maximum(lev); cost = zeros(Int, H, H); n = length(parent)
    for j in 1:n
        a = lev[j]; k = j; dist = 0; for b in a:H      # the layer's upper end b; k: the uppermost node of j's path with level <= b
            while parent[k] != 0 && lev[parent[k]] <= b; k = parent[k]; dist += 1; end; cost[a, b] += dist + col[k]
        end
    end      # so far per level a; a layer sums over its levels
    for b in 1:H, a in b-1:-1:1; cost[a, b] += cost[a+1, b]; end; return cost
end
function cuts(cost, most)
    H = size(cost, 1); best = [cost[1, b] for b in 1:H]; from = [zeros(Int, H)]; out = [(best[H], [H])]
    for s in 2:most
        new = copy(best); f = zeros(Int, H); for b in s:H, a in s:b; c = best[a-1] + cost[a, b]; c < new[b] && (new[b] = c; f[b] = a - 1); end; push!(from, f); best = new; ends = [H]; q = s
        while q > 1; f_ = from[q][ends[1]]; f_ == 0 || pushfirst!(ends, f_); q -= 1; end; push!(out, (best[H], ends))
    end; return out
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); R = BR.real_system(d; burn=false); lp = BR.LocalPlan(R.sys, BR.weigh(R.sys, "zero")); S = lp.step.S; n = lp.nx; col = diff(S.Lp); high = zeros(Int, n)
    for j in 1:n; high[j] = max(high[j], 1); p = S.parent[j]; p == 0 || (high[p] = max(high[p], high[j] + 1)); end; most = parse(Int, get(o, "passes", "30")); @printf("%s: %d coordinates, L %d numbers, %d levels; largest column %d\n", basename(a[1]), n, S.Lp[end] - 1, maximum(high), maximum(col))
    @printf("operations per step: factor %.2g, entries of the inverse on the pattern of L (from the root down) about %.2g, half solves for %d stores at most %.2g, their full answers %.2g\n", sum(abs2, col), 2sum(abs2, col), length(R.sys.lines), 2.0 * length(R.sys.lines) * sum(col[j] for j in 1:n if high[j] > 1), 4.0 * length(R.sys.lines) * length(S.Li))
    F, B, _ = Card.passes(S); long(P) = sum(p -> p.kind >= Card.DOWN ? length(p.out) : size(p.val, 2), P); nums(P) = sum(p -> p.kind >= Card.DOWN ? length(p.out)^2 ÷ 2 : count(!=(Card.NIL), p.val), P)
    @printf("the card's kernels today, forward and backward: %d and %d passes (barriers), %d and %d numbers one after the other in a lane, %d and %d numbers in all\n", length(F), length(B), long(F), long(B), nums(F), nums(B)); flush(stdout)
    for (name, lev) in (("by depth", maximum(S.depth) + 1 .- S.depth), ("by height", high))
        c = cuts(layers(S.parent, col, lev), most); w = [count(==(l), lev) for l in 1:maximum(lev)]; println(name, ": passes, numbers over those of L, coordinates per layer from the leaves")
        for s in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30); s > min(most, length(c)) && break; e = c[s][2]; @printf("  %2d  %.2f  %s\n", s, c[s][1] / (S.Lp[end] - 1), join([sum(w[(i == 1 ? 1 : e[i-1] + 1):e[i]]) for i in eachindex(e)], " ")); end
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
