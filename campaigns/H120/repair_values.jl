# The jobs 4229776 and 4229777 (code a7baa922) wrote `value` with the stores of the problem file's order taken from a list in the card's order: value[:, s] = cost[s] + (sum of store back[s]) in place of cost[s] + (sum of store s). This puts it right, exactly but for Float32, and checks every file by value[t-1] - value[t] = net[t].   repair_values.jl DIR FIXED_net2013.jls PROBLEM.jls [try]      try: only the check. A repaired file has the field `repaired`.
using Serialization, Statistics, Printf
function main(dir, fixed, problem, try_)
    D = deserialize(fixed); d = deserialize(problem); card = D.stores; back = invperm(card); ns = length(card); can(q) = d.etain[q] > 0; f(q) = 1 / d.etain[q]; g = d.etaout
    cost = [can(q) ? d.smc[q] * (f(q) - g[q]) / 2 - d.c_dump * (f(q) + g[q]) / 2 : -(d.smc[q] + d.c_dump) * g[q] for q in 1:ns]; off(v, net) = sqrt(mean(abs2, circshift(v, (1, 0)) .- v .- net) / mean(abs2, v)); worst = 0.0; n = 0
    for x in sort(filter(endswith(".jls"), readdir(dir; join=true)))
        y = deserialize(x); haskey(y, :repaired) && continue; y.stores == [(d.scar[q], d.snode[q]) for q in 1:ns] || error("$x: other stores"); old = Float64.(y.value); v = reduce(hcat, [old[:, back[s]] .- cost[back[s]] .+ cost[s] for s in 1:ns]); a, b = off(old, y.net), off(v, y.net); worst = max(worst, b); n += 1
        try_ && @printf("%s: off by %.2g before, %.2g after\n", basename(x), a, b); b < 0.05 || error("$x: still off by $b"); try_ || (serialize(x * ".tmp", merge(y, (; value=Float32.(v), repaired=true))); mv(x * ".tmp", x; force=true))
    end
    @printf("%d files, off by at most %.2g\n", n, worst)
end
main(ARGS[1], ARGS[2], ARGS[3], "try" in ARGS)
