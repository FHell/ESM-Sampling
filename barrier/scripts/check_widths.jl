# A widths file (direction= of capacity_steps.jl) against the forces recorded by earlier runs at the same r and beta, before a campaign: the pull (force on z times the width, the stiff direction taken out) and its spread.
#   nice -n 19 julia --project=. barrier/scripts/check_widths.jl WIDTHS.jls [from=21] [eps=0.07] RECORD ...
# A step kicks by eps x pull: a unit that earns nothing has the pull -D/w everywhere, so with D/w = 65 it is thrown against the wall at zero (H85: squared velocity 20 to 40). No unit type named. Last line: the units with a mean or spread above 5.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, Printf, Statistics
function main(args)
    file, recs... = filter(z -> !occursin("=", z), args); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); from, eps = parse(Int, get(o, "from", "21")), parse(Float64, get(o, "eps", "0.07")); d = deserialize(file); Q = deserialize.(recs)
    id(c) = [(z.carrier, z.node) for z in c]; all(q -> id(q.caps) == id(d.caps) && q.law.w ≈ d.w, Q) || error("other capacities, r or beta"); F = d.D .* reduce(hcat, [q.force[:, from+1:end] for q in Q]); F .-= (1 - d.rho) .* d.q .* (d.q' * F); V = reduce(hcat, [q.vel[:, from+1:end] for q in Q]); K = reduce(hcat, [q.kap[:, from+1:end] for q in Q])
    s, m, v = vec(std(F; dims=2)), vec(mean(F; dims=2)), vec(mean(abs2, V; dims=2)); z = K .+ d.w .* log.(-expm1.(-K ./ d.w)); wide = d.D ./ vec(std(z; dims=2)); worst = max.(s, abs.(m))
    @printf("%d steps, %d capacities; D/w: median %.1f, largest %.1f; spread of the pull: median %.2f, 99 %% %.1f, largest %.1f; width / spread of z in the records: median %.2f, 1 %% and 99 %% %.2f %.2f\n", size(F, 2), length(s), median(d.D ./ d.w), maximum(d.D ./ d.w), median(s), quantile(s, 0.99), maximum(s), median(wide), quantile(wide, 0.01), quantile(wide, 0.99))
    println("  mean and spread of the pull, eps x largest |pull|, D/w, squared velocity in the records"); for i in partialsortperm(worst, 1:12; rev=true); @printf("  %-8s %-4s %7.1f %6.1f %6.1f %6.1f %6.1f\n", d.caps[i].carrier, d.caps[i].node, m[i], s[i], eps * maximum(abs, @view F[i, :]), d.D[i] / d.w[i], v[i]); end
    println("$(count(>(5), worst)) capacities above 5")
end
main(ARGS)
