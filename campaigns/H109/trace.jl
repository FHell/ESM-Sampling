# The rounds of steps with rounds, from trace= of capacity_chain.jl: shares of the shortened ones, and the price sums of every kind against the mean of the used rounds, as a force in units of the widths, mean over the capacities of a kind (labels of this report).   julia campaigns/H109/trace.jl TRACE.jls RECORD.jls
using Serialization, Printf, Statistics
Z, q = deserialize.(ARGS[1:2]); W = haskey(q.law, :wall) ? q.law.wall : q.law.w; car = [z.carrier for z in q.caps]; kinds = unique(car); calm = q.set.calm
for z in Z
    n = length(z.ok); u = q.widths[end][2] .* q.set.r .* -expm1.(-z.kap ./ W); m = vec(mean(z.s[:, calm+1:n]; dims=2)); y = u .* (z.s .- m)
    println("step $(z.step): refused ", findall(.!z.ok), "; shares of the shortened rounds ", join((@sprintf("%d: %.3f", i, z.part[i]) for i in 1:n if !isnan(z.part[i])), ", ")); println("   mean over the kind, in widths, less the mean of rounds $(calm+1) to $n (its error by these rounds in brackets); centre and rounds")
    e = [std(vec(mean(y[car.==k, calm+1:n]; dims=1))) / sqrt(n - calm) for k in kinds]; println("   round  ", join((@sprintf("%-18s", "$k ($(round(e[i]; sigdigits=2)))") for (i, k) in enumerate(kinds))))
    row(name, v) = println("   ", rpad(name, 7), join((@sprintf("%-18s", @sprintf("%+.4f", mean(v[car.==k]))) for k in kinds))); isempty(z.centre) || row("centre", u .* (z.centre .- m)); for i in [1:12; 14:2:min(n, 60)]; i <= n && row(string(i), y[:, i]); end
    for c in 3:3:calm; row("$(c+1)-$(c+8)", vec(mean(y[:, c+1:min(c + 8, n)]; dims=2))); end
end
