# 27 §27.11: what a capacity earns at the centre of the form the chain uses (without burning), per capacity: net = beta (annual cost) - prices, in 1/MW, positive where it earns too little. From the last centre in a record of capacity_steps.jl.
#   julia --project=. -t 4 theory/scripts/check_centre_prices.jl DATA.jls FACTOR RECORD.jls OUT.f64       OUT: k columns of net, then the capacities (Float64)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics; const BR = Barrier
d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[2]) .* d.beta)); q = deserialize(ARGS[3]); c = q.state.kap; F = BR.free_dispatch(d, max.(c, 2e-3)); P = BR.weigh(F.R.sys, "zero"); pl = BR.LocalPlan(F.R.sys, P).pl
u = (P.A * (y = similar(q.state.x); y[pl.S.perm] .= q.state.x; y) .+ BR.constants!(copy(F.a00), F, c))[pl.lperm]; @printf("distances found again to %.1e, products %.3f to %.3f\n", maximum(abs, u ./ q.state.u .- 1), extrema(q.state.u .* q.state.p)...)
lam = zeros(length(q.state.p)); lam[pl.lperm] .= q.state.p; s = BR.price_sums(F, lam, c)[1]; net = P.beta .* F.K .- s; cost = P.beta .* [z.cost for z in q.caps]
for K in unique(z.carrier for z in q.caps); i = findall(z -> z.carrier == K, q.caps); r = net[i] ./ cost[i]; @printf("%-8s not earned at the centre, share of the annual cost: median %.3f, 5 %% to 95 %% %.3f to %.3f\n", K, median(r), quantile(r, 0.05), quantile(r, 0.95)); end
write(ARGS[4], net, c)
