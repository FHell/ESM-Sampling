# 31 §31.37, voltage law: a line's room towards its limit falls alone only if the angle of a whole cluster of nodes turns, closed under lines whose room outwards is below a share of their limit. How large are these clusters at saved states of the real runs?
#   julia --project=. -t 4 theory/scripts/check_line_clusters.jl PROBLEM.jls STATES.f32 [number of states]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, Printf; const BR = Barrier
function main(fp, fx, ns)
    d = deserialize(fp); R = BR.real_system(d; burn=false); n = BR.ncoord(R.sys.P); K = filesize(fx) ÷ 4n; N, T = d.N, d.T; ks = unique(round.(Int, range(ceil(Int, 0.3K), K, ns))); E = length(d.b); io = open(fx); v = Vector{Float32}(undef, n)
    size_ = Dict(s => Int[] for s in (0.5, 0.25, 0.1)); edge = Dict(s => Int[] for s in keys(size_)); tied = Dict(s => 0 for s in keys(size_)); nearl = 0; adj = [Tuple{Int,Int,Int}[] for _ in 1:N]; for e in 1:E; push!(adj[d.bus0[e]], (e, 1, d.bus1[e])); push!(adj[d.bus1[e]], (e, -1, d.bus0[e])); end
    for k in ks
        seek(io, 4n * (k - 1)); read!(io, v)
        for t in 1:T
            th(i) = R.idx.theta[i, t] == 0 ? 0.0 : Float64(v[R.idx.theta[i, t]]); f = [d.b[e] * (th(d.bus0[e]) - th(d.bus1[e])) / d.lim[e] for e in 1:E]
            for e in 1:E, s in (1, -1)
                1 - s * f[e] < 0.02 || continue; nearl += 1; p, q = s == 1 ? (d.bus0[e], d.bus1[e]) : (d.bus1[e], d.bus0[e])                      # flow p -> q near its limit
                for (sh, L) in size_
                    W = Set([p]); front = [p]; while !isempty(front); i = pop!(front); for (l, o, j) in adj[i]; l == e && continue; 1 - o * f[l] < sh && !(j in W) && (push!(W, j); push!(front, j)); end; end
                    q in W ? (tied[sh] += 1) : (push!(L, length(W)); push!(edge[sh], count(((l, o, j),) -> !(j in W), Iterators.flatten(adj[i] for i in W))))
                end
            end
        end
    end
    @printf("%d nodes, %d steps, %d lines with the voltage law, %d states: %.1f lines per step within 2 %% of a limit\n", N, T, E, length(ks), nearl / T / length(ks))
    for sh in (0.5, 0.25, 0.1); L = size_[sh]; isempty(L) && continue; @printf("  closed under lines with less than %3.0f %% room: nodes in the cluster mean %.2f, 99 %% %d, largest %d; lines at its edge, largest %d; %d of %d with a parallel path that is near its limit too\n", 100sh, mean(L), ceil(Int, quantile(L, 0.99)), maximum(L), maximum(edge[sh]), tied[sh], nearl); end
end
main(ARGS[1], ARGS[2], length(ARGS) > 2 ? parse(Int, ARGS[3]) : 5)
