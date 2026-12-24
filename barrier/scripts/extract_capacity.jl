# E68, step 0 (root environment): what a problem of extract_c.jl needs to have free capacities, as plain arrays, for barrier/scripts/near_optimal.jl.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/extract_capacity.jl CONFIG PROBLEM.jls OUT.jls [cache=DIR] [mirror=DIR]
# PROBLEM.jls: written by extract_c.jl from the same config (campaign H39: at the capacities of the reference LP). Everything is taken from where the reference LP (src/lp.jl
# `lp_build`) takes it: the capacity fields E.kspecs with their bounds (lower: existing capacity if `brownfield`, else 0; upper: potential), the yearly capital cost per MW, the weather
# after the data map. The solution of that LP is read from the cache (mirror), or solved if it is not there. Terms the polytope does not have are refused,
# but for one: the LP lets stores that cannot charge (hydro) take in and lose power up to their rating, so its objective is a lower bound for the polytope.
# OUT.jls: the problem's fields and `free` = (; gens: per unit with a free capacity (carrier, node, lo, hi, cost, avail over the steps, unit of the problem or 0: output = avail x capacity),
# stores, load (N, T): load minus what fixed renewables give, lp: objective, capital part, capacities).
include(joinpath(@__DIR__, "..", "..", "scripts", "mixing", "opmix_problem.jl"))
using Serialization
const ML = ESMSampling
function extract(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); cfgfile, prob, out = filter(z -> !occursin("=", z), args)
    cfg = ML.load_config(cfgfile); cfg.cache_dir = get(o, "cache", "/p/tmp/hellmann/esm/runs/E68/cache"); cfg.cache_mirror = get(o, "mirror", "/p/tmp/hellmann/esm/cache")
    pr = opmix_problem(cfg, "lp"); E = pr.P.E; R = pr.ref; W = R.Wd; d = deserialize(prob); T = R.lv.T; T == d.T || error("the reference LP has $T steps, the problem $(d.T)")
    all(E.link_eta .== 1) || error("lossy links"); any(g -> g.ucf > 0, E.gens) && error("unit commitment"); any(g -> any(i -> ML.hasvintage(g, i), eachindex(g.bus)), E.gens) && error("two vintages")
    lo(s) = E.brownfield ? copy(s.lo) : zeros(length(s.hi)); near(a, b) = isapprox(a, b; rtol=1e-9, atol=1e-9)
    load = copy(W[1]); gens, stores = NamedTuple[], NamedTuple[]; at = 0; caps = Dict{Int,Int}(); sunk = 0.0
    for g in E.gens, i in eachindex(g.bus)
        A = g.wf > 0 ? W[g.wf][i, :] : fill(g.avail[i], T); u = 0
        if g.vf > 0; at += 1; u = at; (d.unode[u], d.ucar[u]) == (g.bus[i], g.carrier) && near(d.mc[u], g.mc[i]) || error("unit $u"); end
        if g.kf > 0
            s = E.kspecs[g.kf]; push!(gens, (; carrier=g.carrier, node=g.bus[i], lo=lo(s)[i], hi=s.hi[i], cost=g.capex[i], mc=g.mc[i], avail=A, unit=u, k=R.lp.k[g.kf][i], used=R.kvals[g.kf][i])); E.brownfield && (sunk += g.capex[i] * s.lo[i])
        elseif u == 0; load[g.bus[i], :] .-= A .* g.kfix[i]; end
    end
    at = 0
    for s in E.stors, i in eachindex(s.bus)
        at += 1; (d.snode[at], d.scar[at]) == (s.bus[i], s.carrier) && near(d.h[at], s.hours[i]) || error("store $at")
        s.kf > 0 && (f = E.kspecs[s.kf]; push!(stores, (; carrier=s.carrier, node=s.bus[i], lo=lo(f)[i], hi=f.hi[i], cost=s.capex[i], store=at, k=R.lp.k[s.kf][i], used=R.kvals[s.kf][i])))
    end
    net = copy(load); for g in gens; g.unit == 0 && (net[g.node, :] .-= g.avail .* g.used); end      # the problem's net load must come out of the parts
    println("net load of the parts against the problem's: largest difference $(maximum(abs, net' .- d.dnet[1, :, :])) MW")
    for g in gens; g.unit > 0 && (near(d.kg[g.unit], g.used) || error("capacity of unit $(g.unit)")); end; for s in stores; near(d.ks[s.store], s.used) || error("capacity of store $(s.store)"); end
    lp = (; R.lp.objective, R.lp.capex, sunk); free = (; gens, stores, load, lp, E.brownfield, year=R.year, config=cfgfile)
    println("reference LP: $(lp.objective) EUR/a, capital $(lp.capex), existing capacity (sunk) $sunk; brownfield $(E.brownfield), CO2 price $(E.co2[]), renewables $(E.renewables); terms: shed $(E.c_shed), dump $(E.c_dump)")
    for (n, L) in (("gens", gens), ("stores", stores)), c in unique(g.carrier for g in L); q = [g for g in L if g.carrier == c]
        println("  $n $c: $(length(q)), lo sum $(sum(g.lo for g in q)), hi $(extrema(g.hi for g in q)) sum $(sum(g.hi for g in q)), LP sum $(sum(g.k for g in q)), cost $(extrema(g.cost for g in q)) EUR/MW/a; at lo $(count(g -> g.k <= g.lo + 1e-4g.hi, q)), at hi $(count(g -> g.k >= (1 - 1e-4) * g.hi, q))",
                n == "gens" ? ", mc $(extrema(g.mc for g in q)), mean avail $(sum(sum(g.avail) for g in q) / length(q) / T), dispatched $(count(g -> g.unit > 0, q))" : ""); end
    println("fixed: units ", [(c, count(i -> d.ucar[i] == c && !any(g -> g.unit == i, gens), eachindex(d.ucar))) for c in unique(d.ucar)], ", stores ", [(c, count(i -> d.scar[i] == c && !any(g -> g.store == i, stores), eachindex(d.scar))) for c in unique(d.scar)], "; lines $(length(d.b)), links $(length(d.kcap)) all fixed")
    mkpath(dirname(out)); serialize(out, merge(d, (; free)))
end
extract(ARGS)
