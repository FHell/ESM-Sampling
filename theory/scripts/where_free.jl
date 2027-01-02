# theory/43: for every place and kind, what a unit of capacity there misses of its yearly cost at the prices of a centre: below 0 it earns more than it costs (its ceiling holds it), near 0 it is built or might as well be, above 0 that share dearer than what is built elsewhere.
# First order only: the prices are those of this one system. Lines and storage units (several limits at once) are left out. Reads only.
#   julia theory/scripts/where_free.jl NETWORK.nc OUT.jls steps=1:2920 tied=TIES.txt [every=1] [out=30000] [table=PLACES.tsv]       OUT of sectors/scripts/centre.jl
using SparseArrays, LinearAlgebra, Printf, Serialization, Statistics
const S = joinpath(@__DIR__, "..", "..", "sectors", "src"); include(joinpath(S, "network.jl")); using .SectorNetwork; include(joinpath(S, "centre.jl")); using .Centres
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
steps = (r = parse.(Int, split(option("steps", "1:2920"), ":")); collect(r[1]:parse(Int, option("every", "1")):r[end])); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(option("tied", "/dev/null")), '\t')]
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), steps), parse(Float64, option("out", "30000"))); r = deserialize(ARGS[2]).centres[end]; K, lam, mu = r.K, r.lam, r.mu; size(r.v) == (length(n.unit), n.T) || error("another program")
T, nu = n.T, length(n.unit); w = collect(n.w); red = [n.mc[u, t] for u in 1:nu, t in 1:T] .* w' .- (n.B' * lam) .* w'; for (b, u, x) in n.varying; red[u, :] .-= x .* lam[b, :] .* w; end
ends = zeros(length(n.level)); miss = [c.cost for c in n.caps]
for l in n.limits; m = get(mu, l.name, 0.0); for (u, x) in l.unit; red[u, :] .-= m * x .* n.wg; end; for (s, x) in l.last; ends[s] -= m * x; end; for (k, x) in l.cap; miss[k] -= m * x; end; end; own = copy(miss)
apart = falses(length(n.caps)); users(s) = n.C[s, :].nzind
earn!(k, size, q, lo, hi) = k == 0 || (miss[k] += size * sum(q[t] > 0 ? (isfinite(lo[t]) ? q[t] * lo[t] : 0.0) : q[t] < 0 ? (isfinite(hi[t]) ? q[t] * hi[t] : 0.0) : 0.0 for t in 1:T))
for s in eachindex(n.level); us = users(s)
    if length(us) != 1 || n.unit[us[1]].part == :generator; n.levelcap[s] == 0 || (apart[n.levelcap[s]] = true); foreach(u -> n.cap[u] == 0 || (apart[n.cap[u]] = true), us); continue; end; u = us[1]
    th = red[u, :] ./ (n.C[s, u] .* n.wl); red[u, :] .= 0; q = [th[t] - (t < T ? n.keep[s, t+1] * th[t+1] : n.cyclic[s] ? n.keep[s, 1] * th[1] : 0.0) for t in 1:T]; q[T] += ends[s]; earn!(n.levelcap[s], n.levelsize[s], q, [n.levello[s, t] for t in 1:T], [n.levelhi[s, t] for t in 1:T]); end
for u in 1:nu; n.unit[u].part == :line && n.cap[u] != 0 && (apart[n.cap[u]] = true); n.unit[u].part in (:generator, :link) && earn!(n.cap[u], n.size[u], red[u, :], [n.lo[u, t] for t in 1:T], [n.hi[u, t] for t in 1:T]); end
region(s) = (m = match(r"^[A-Z]{2}\d* ?\d*", s); m === nothing ? "all" : strip(m.match)); edges = [-Inf, -0.25, -0.02, 0.02, 0.05, 0.10, 0.25, Inf]; names = ("earns > 25 %", "2-25 %", "within 2 %", "misses 2-5", "5-10", "10-25", "> 25 %")
groups = Dict{Tuple{String,String},Vector{Int}}(); for (k, c) in enumerate(n.caps); (apart[k] || c.cost <= 0 || c.lo >= c.hi) && continue; push!(get!(groups, (String(c.part), c.carrier), Int[]), k); end
# check: a capacity between its bounds misses nothing, up to what the temperature leaves: 1/beta over its size
within = [k for I in values(groups) for k in I if n.caps[k].lo + 1 < K[k] < n.caps[k].hi - 1]; loose_ = [miss[k] * (K[k] - n.caps[k].lo) for k in within]; @printf("%d capacities inside their bounds: what they miss times their size, EUR: middle %.2g, largest %.2g (one limit's share 1/beta = %.2g; at most one per limit and step)\n", length(within), median(abs.(loose_)), maximum(abs, loose_), 1 / r.beta)
@printf("\nplaces by what a unit there misses of its yearly cost (number; then GW, GWh or kt built)\n%-46s %6s %s\n", "", "places", join((lpad(x, 13) for x in names)))
for (k, I) in sort!(collect(groups); by=p -> -sum(n.caps[i].cost * K[i] for i in p[2])); sum(n.caps[i].cost * K[i] for i in I) < 1e-4 * sum(n.caps[i].cost * K[i] for i in eachindex(n.caps)) && continue; x = [miss[i] / n.caps[i].cost for i in I]; c = [searchsortedlast(edges, y) for y in x]
    @printf("%-46s %6d %s\n", "$(k[1]) $(k[2])", length(I), join((@sprintf("%4d %8.1f", count(==(j), c), sum(K[I[c.==j]]; init=0.0) / 1e3) for j in 1:7))); end
f = option("table", ""); f == "" || open(f, "w") do io; println(io, "name\tpart\tcarrier\tregion\tsize\tfloor\tceiling\tcost in the time of the cut\tmissing share of it"); for I in values(groups), k in I; c = n.caps[k]; println(io, join((c.name, c.part, c.carrier, region(c.name), @sprintf("%.6g", K[k]), c.lo, c.hi, c.cost, @sprintf("%.5f", miss[k] / c.cost)), '\t')); end; end
