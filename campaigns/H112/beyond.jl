# H112: what the watch of src/shares.jl will see, by hand: share of the capacities whose residuals of measurements A to B have a mean square above 1/4 (limit 1 %), and their root mean square one by one.   julia campaigns/H112/beyond.jl A B RECORD.jls …
using Serialization, Statistics, Printf
a, b = parse.(Int, ARGS[1:2]); for f in ARGS[3:end]
    q = deserialize(f); g = q.gpu.share; J = findall(g.ran); W = haskey(q.law, :wall) ? q.law.wall : q.law.w; e = q.widths[end][2] .* q.set.r .* -expm1.(-q.kap[:, J .+ q.gpu.first_ .+ 1] ./ W) .* g.res[:, J]; n = length(J); d = maximum(abs, e[:, max(1, n - 19):n] .- g.state.last[:, mod1.(max(1, n - 19):n, 20)]); d < 1e-6 || error("residuals not found again: $d"); m = min(b, n)
    println("$(q.start): step $(q.state.step), $n measurements, M $(g.state.every); root mean square ", join((@sprintf("%.3f", sqrt(mean(abs2, e[:, i]))) for i in 1:n), " ")); m >= a && @printf("  measurements %d to %d: %.2f %% of the capacities beyond 1/4\n", a, m, 100mean(vec(mean(abs2, e[:, a:m]; dims=2)) .> 0.25))
end
