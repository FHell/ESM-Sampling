# What a centre says about the capacities that it was made at (theory/33_gpu.md §33.15): the energy shed as a share of the load, and per free capacity its rent from the prices over its annual cost: median, 10 and 90 % per carrier, also weighted with the capacity (1: the capacity pays for itself at the margin).
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 8 barrier/gpu/scripts/rents.jl PROBLEM.jls SEARCH.jls FREE.jls STATE.jls [out=FILE]       SEARCH: of scripts/search.jl; FREE, STATE: the free problem and the state of near_optimal.jl whose capacities PROBLEM has (fix_capacities.jl, of=), or its near_<name>.jls. out: per unit (caps, c: MW, ratio: rent over annual cost, search) into FILE, the marks of correct.jl
# The prices belong to the search's centre, whose beta is a third of the problem's (`weigh`).
# Rent: `rents` of rent.jl.
include("cpu_side.jl"); include("rent.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[5:end]); all(==("out"), keys(o)) || error("options"); d = deserialize(a[1]); f = deserialize(a[3]); s = deserialize(a[4]); q = deserialize(a[2]); caps = BR.free_caps(d); old = BR.free_caps(f); c0 = s.x[end-length(old)+1:end]
    at = Dict(key(z) => i for (i, z) in enumerate(old)); c = [c0[at[key(z)]] for z in caps]; f = s = nothing; F = BR.free_dispatch(d, max.(c, 2e-3)); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero")      # with the third of beta that the search has. F: which limits a capacity moves, the same at any capacities where all are built
    length(F.R.sys.kind) == length(R.sys.kind) && F.R.sys.kind == R.sys.kind || error("other limits"); (all(j -> F.parts[j] isa Vector, eachindex(c))) || error("parts"); (; p, w) = q; u = BR.slacks(P, q.x)
    r = P.A' * p; g = P.beta .* P.c; @printf("%s: least distance %.3g; prices times distances off the weights by at most %.2g of max(w, 0.1), A'p = beta c to %.2g of beta |c| + |A|'p\n", a[2], minimum(u), maximum(abs.(p .* u .- w) ./ max.(w, 0.1)), maximum(abs.(r .- g) ./ (abs.(g) .+ abs.(P.A)' * p)))
    e = Dict(zip(BR.EXTRA, BR.extras(R, q.x))); load = sum(d.free.load) * d.dt / 1e6; @printf("load %.2f TWh, shed %.4g TWh: %.3g of the load; dump %.4g TWh; operation %.6g EUR/a\n", load, e["shed_TWh"], e["shed_TWh"] / load, e["dump_TWh"], e["op"])
    rent = rents(F, p, P.beta); haskey(o, "out") && serialize(o["out"], (; caps, c, ratio=rent, search=abspath(a[2])))
    println("carrier   units      GW | rent / annual cost: 10 %   median   90 % | weighted with the capacity: 10 %   median   90 %   mean")
    for k in unique(z.carrier for z in caps); I = findall(z -> z.carrier == k, caps); v, m = rent[I], c[I]; @printf("%-9s %5d %7.2f | %24.3f %8.3f %6.3f | %32.3f %8.3f %6.3f %6.3f\n", k, length(I), sum(m) / 1e3, quantile(v, (0.1, 0.5, 0.9))..., spread(v, m)...); end
end
main(ARGS)
