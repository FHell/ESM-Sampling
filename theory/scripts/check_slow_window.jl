# 36 par. 36.11: do the slow directions of the solver sit in one window of hours that its own energies show? Files of campaigns/H112/slow41.jl. julia --project=. -t 4 theory/scripts/check_slow_window.jl FILE...   (1 min, 8 GB)
using Serialization, Statistics, LinearAlgebra, Printf
for n in ARGS; q = deserialize(n); own = Float64.(q.own); ns, T = size(own); println("== $n")
    med = [median(@view own[i, :]) for i in 1:ns]; R = own ./ med
    crit = ("median over stores" => [median(@view R[:, t]) for t in 1:T], "log-mean" => [mean(log, @view R[:, t]) for t in 1:T], "share of stores > 10x" => [mean(>(10), @view R[:, t]) for t in 1:T])
    P = zeros(ns, T, 8); for v in 1:8; Y = Float64.(view(q.vectors, :, :, v)); d = Y .- Y[:, [2:T; 1]]; p = own .* d .^ 2; P[:, :, v] = p ./ sum(p); end
    H = dropdims(sum(P; dims=1); dims=1)
    for (l, c) in crit, W in (72, 168); cs = [0; cumsum(c)]; m = [cs[t+W] - cs[t] for t in 1:T-W+1]; b = argmax(m); used = copy(m); used[max(1, b-W):min(end, b+W)] .= -Inf; b2 = argmax(used)
        @printf("  %-22s window %3d h: best starts %d (mean %.3g), next %d (%.3g), year %.3g; shares of the 8 directions %s\n", l, W, b, m[b]/W, b2, m[b2]/W, mean(c), join([@sprintf("%.2f", sum(H[b:b+W-1, v])) for v in 1:8], " ")); end
    # stores: how much of the window energies of the eight lie in the stores of largest rise of own energy / smallest level
    b = argmax([sum(mean(log, @view R[:, u]) for u in t:t+71) for t in 1:T-71]); W = b:b+71; ps = vec(sum(P[:, W, :]; dims=(2, 3))); e = [mean(log, @view R[i, W]) for i in 1:ns]
    for (l, s) in (("largest rise in the window", -e), ("largest own energy in the window", [-mean(log, @view own[i, W]) for i in 1:ns]), ("smallest own energy, year", med)); o = sortperm(s); println("  stores by $l: share held by the first 100, 200, 400, 800, 1600: ", [round(sum(ps[o[1:k]]) / sum(ps); digits=2) for k in (100, 200, 400, 800, 1600)]); end
    println("  kinds: ", [(k, count(==(k), q.kind), round(sum(ps[q.kind .== k]) / sum(ps); digits=3)) for k in unique(q.kind)])
end
