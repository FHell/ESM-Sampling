# E68 (X19 of theory/NEXT_EXPERIMENTS.md, theory/28): near-optimal capacities and their dispatch, the minimum of beta cost - sum log u over both (src/capacity.jl), against the reference LP.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/near_optimal.jl data=FILE [factor=1] [region=4] [separate=on|off] [tol=0.1] [rel=0.1] [stop=0.1] [start=0.5] [count=on|off]
#                                                                      [lp=on|off] [ref=EUR] [most=200] [tiny=on|off] [dir=DIR] [tag=]
# data: written by extract_capacity.jl. factor: on beta. tol: accuracy of a solve inside the steps, relative to its solution (rel: the same option); stop: the products distance x price are
# within this share of 1 at every limit. count=on: in every step one more solve, whose iterations to a relative error of 0.1 and 1e-4 (norm of the matrix) are printed; not used, not in the seconds.
# The objective of the reference LP in the data is a lower bound only: that LP also lets hydro stores, which cannot charge, take in and lose power up to their rating instead of paying for the
# dump (0.23 % at 40 nodes). lp=on: the optimum of this very polytope by HiGHS too (10 minutes at 40 nodes); ref: that number, if it is known, as the reference of the table.
# Data of extract_series.jl has no reference LP (NaN): then the columns above the reference are the cost less the lower bound from the prices, and variables / beta is given as a share of the cost (X28: 1.5 %).
# tiny=on: in steps that lost digits the few limits that act as equations are capped in the factor and come back as an exact small correction, in place of dense answers of coordinates x stores and capacity columns
# (`Tiny` in src/cg.jl). The name then ends in _tiny, and the column of the steps factored again has the number of capped limits behind a slash.
# from=near_<name>.jls: goes on from the state and the prices of a run of the same problem and beta that ended at `most` steps (arrived or not); steps and seconds then count from there.
# Written: DIR/near_<name>.jls (capacities, dispatch, prices, steps), DIR/capacities_<name>.csv.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); num(k, v) = parse(Float64, opt(k, v)); d = deserialize(o["data"]); dir = opt("dir", "/p/tmp/hellmann/esm/runs/E68"); mkpath(dir)
    bad = setdiff(keys(o), ["data", "factor", "region", "separate", "tol", "rel", "stop", "start", "count", "lp", "ref", "most", "dir", "tag", "from", "tiny"]); isempty(bad) || error("options $bad"); sep = opt("separate", "off") == "on"; tiny = opt("tiny", "off") == "on"; factor = num("factor", "1")
    name = "n$(d.N)_T$(d.T)_b$(isinteger(factor) ? Int(factor) : factor)$(sep ? "_separate" : "")$(tiny ? "_tiny" : "")$(opt("tag", ""))"; t0 = time(); F = BR.free_system(d; start=num("start", "0.5"), factor); P = F.P; n, m, b = BR.ncoord(P), BR.nlimit(P), P.beta
    V = BR.Joint(F; region=parse(Int, opt("region", "4")), separate=sep, tiny, rel=parse(Float64, opt("tol", opt("rel", "0.1"))), tol=0.0); perm, lperm = V.pl.S.perm, V.pl.lperm; ref = num("ref", string(d.free.lp.objective)); back(v, p) = (z = similar(v); z[p] .= v; z)
    @printf("%s: %d variables (%d capacities), %d limits, beta %.3g, variables / beta %.4g EUR, threads %d; %d blocks, stores per block %s, capacities %s; levels and capacities %s, capped limits %s; set up in %.1f s\n", name, n, length(F.caps), m, b, n / b, Threads.nthreads(),
            length(V.blocks), extrema(length(B.g) - length(B.who) for B in V.blocks), extrema(length(B.caps) for B in V.blocks), sep ? "separate" : "together", tiny ? "on" : "off", time() - t0)
    none = isnan(ref); none && println("no reference LP in the data: NaN below")
    @printf("reference %.8g EUR/a (capital of the reference LP %.6g); start: cost %.6g, smallest distance %.3g MW\nstep: iterations of its two solves | to 0.1, to 1e-4 | way x, prices | cost, above the reference / (variables / beta), sum of the products / beta / (the same) | A'p = c | weights | steps factored again, blocks from full answers, pivots lost | s\n",
            ref, d.free.lp.capex, BR.total_cost(F, F.x0), minimum(P.A * F.x0 .+ P.a0))
    x = F.x0[perm]; u = (P.A*F.x0.+P.a0)[lperm]; p = 1 ./ u
    if haskey(o, "from"); q = deserialize(o["from"]); length(q.x) == n && length(q.p) == m || error("from: another problem"); x, p = q.x[perm], q.p[lperm]; u = (P.A*q.x.+P.a0)[lperm]; minimum(u) > 0 || error("from: not inside"); println("goes on from $(o["from"]) after its $(q.steps) steps, cost $(BR.total_cost(F, q.x))"); end
    log_ = NamedTuple[]; extra = Ref(0.0); t1 = time(); counting = opt("count", "on") == "on"
    function show_(step, q)
        te = time(); (c, ok) = counting ? BR.iterations_to(V, q.b) : ([0, 0], true); cost = BR.total_cost(F, back(q.x, perm)); gap = dot(q.s, q.p) / b; extra[] += time() - te
        push!(log_, (; step, its=V.its[end-1:end], c01=c[1], c4=c[2], ok, q.ap, q.ad, cost, gap, q.dual, V.range, again=(V.K.again[1], V.again), capped=BR.capped(V.K), dense=V.K.again[3], V.lost, seconds=time() - t1 - extra[]))
        @printf("%3d: %3d %3d | %3d %4d%s | %.2f %.2f | %.7g %8.4f %8.4f | %.0e | %.0e %.0e | %d%s %d %d | %.1f\n", step, V.its[end-1:end]..., c..., ok ? " " : "?", q.ap, q.ad, cost, (none ? gap : cost - ref) / (n / b), gap / (n / b), q.dual, V.range..., V.K.again[1], tiny ? "/$(BR.capped(V.K))" : "", V.again, V.lost, log_[end].seconds); flush(stdout)
    end
    r = BR.weighted_centre(V, ones(m), x, u, p; tol=num("stop", "0.1"), most=parse(Int, opt("most", "200")), show=show_); sec = time() - t1 - extra[]; y = back(r.x, perm); cost = BR.total_cost(F, y); c = BR.capacities(F, y); late = log_[max(1, end - length(log_) ÷ 3 + 1):end]; med(f, L) = median(f.(L))
    @printf("%s after %d steps, %d solves, %d iterations; %.1f s (matrices %.1f, of these borders %.1f; solves %.1f), without the extra solves (%.1f s) and the set-up; process %.2f GB\n", r.ok ? "arrived" : "NOT ARRIVED", r.steps, length(V.its), sum(V.its), sec, V.time[1], V.time[3], V.time[2], extra[], Sys.maxrss() / 2^30)
    @printf("solves given up %d, pivots lost %d; steps with dense answers at most %d%s\n", V.gave, V.lost, maximum(q -> q.dense, log_), tiny ? "; capped limits at most $(maximum(q -> q.capped, log_)), in $(count(q -> q.capped > 0, log_)) steps of the solver" : "")
    counting && @printf("iterations to 0.1: median %.0f, last third %.0f, largest %d; to 1e-4: median %.0f, last third %.0f, largest %d\n", med(q -> q.c01, log_), med(q -> q.c01, late), maximum(q -> q.c01, log_), med(q -> q.c4, log_), med(q -> q.c4, late), maximum(q -> q.c4, log_))
    @printf("variables / beta: %.3f %% of the cost\n", 100n / b / cost); none && (ref = cost - dot(r.u, r.p) / b; println("reference from here on: the lower bound from the prices"))
    @printf("cost %.8g EUR/a: %.4g above the reference (%.3f %%), %.3f times variables / beta (%.4g); lower bound from the prices %.8g; smallest distance %.3g MW\n", cost, cost - ref, 100 * (cost / ref - 1), (cost - ref) / (n / b), n / b, cost - dot(r.u, r.p) / b, minimum(r.u))
    best = cbest = nothing
    if opt("lp", "off") == "on"
        tl = @elapsed (z, _) = BR.solve_lp(P, P.c; scale=F.scale, rows=F.width, crossover=false); best = BR.total_cost(F, z); cbest = BR.capacities(F, z); @printf("HiGHS on this polytope: %.8g EUR/a in %.0f s, reference LP %+.3g; violated by at most %.2g MW; cost of the centre above it %.3f times variables / beta\n", best, tl, ref - best, -minimum(P.A * z .+ P.a0), (cost - best) / (n / b))
    end
    println("capacities, GW: centre | reference LP"); for q in unique(z.carrier for z in F.caps); i = findall(z -> z.carrier == q, F.caps); @printf("  %-8s %9.2f | %9.2f\n", q, sum(c[i]) / 1e3, sum(F.caps[j].k for j in i) / 1e3); end
    serialize(joinpath(dir, "near_$name.jls"), (; caps=F.caps, c, x=y, u=back(r.u, lperm), p=back(r.p, lperm), cost, ref, best, cbest, r.steps, r.ok, log=log_, seconds=sec, args))
    open(joinpath(dir, "capacities_$name.csv"), "w") do io; println(io, "carrier,node,lo,hi,centre_MW,reference_MW"); for (q, z) in zip(F.caps, c); println(io, join((q.carrier, q.node, q.lo, q.hi, z, q.k), ",")); end; end
end
main(ARGS)
