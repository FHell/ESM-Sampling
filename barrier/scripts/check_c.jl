# Stage C, step 2: checks of the polytope form before any sampling.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/check_c.jl [DATA.jls] [local] [net] [lp]
# (1) the device's states evaluated by both codes: observables, cost parts, balances, voltage law; (2) which device terms the polytope makes
# hard, and their size in those states; (3) sizes, operation counts; (4) pairs and shifts against the polytope; (5) with "lp": the LP optimum.
# local: the plan of the local directions (src/local.jl) instead of the full tree, which does not fit into memory beyond 40 nodes x 24 h.
# net: the form in which stores cannot charge and release at once (implies local; the LP optimum, a kinked cost, is left out).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
let d = deserialize(isempty(ARGS) || !endswith(ARGS[1], ".jls") ? "results/barrier/n40_t24.jls" : ARGS[1])
    t = @elapsed net = "net" in ARGS; R = BR.real_system(d; burn=!net); sys = R.sys; n = BR.ncoord(sys.P); loc = net || "local" in ARGS; tp = @elapsed dirs_ = loc ? BR.LocalPlan(sys, BR.weigh(sys, "zero")) : BR.Plan(BR.weigh(sys, "zero"); order=sys.order); pl = loc ? dirs_.pl : dirs_; o = loc ? nothing : BR.op_counts(pl.S)
    touched = loc ? 0.0 : sum(float(pl.lb[j] - pl.la[j] + 1) for j in 1:n); dirs = loc ? 0.0 : sum(float(pl.S.depth[i]) for i in pl.S.Li)
    loc ? @printf("%s: n %d (%.1f per step), m %d, beta %.3g; built in %.0f + %.0f s\n", sys.name, n, n / d.T, BR.nlimit(sys.P), pl.P.beta, t, tp) : @printf("%s: n %d (%.1f per step), m %d, beta %.3g; tree height %d; factor %.3g, solves %.3g mult-adds, limits touched %.3g; L %.2f GB; built in %.0f + %.0f s\n",
            sys.name, n, n / d.T, BR.nlimit(sys.P), pl.P.beta, BR.height(pl.S), o.factor, dirs, touched, 16e-9 * o.nnzL, t, tp)
    kinds = unique(sys.kind); col(s, nm) = s.history[:, findfirst(==(nm), d.hcols)]
    for s in d.states
        println("== ", s.label)
        for c in 1:d.C
            c in (1, 3) || continue
            x = BR.from_device(R, s, c); ex = Dict(zip(BR.EXTRA, BR.extras(R, x))); worst = 0.0; which = ""
            for (nm, a) in sys.obs; nm in d.hcols || continue; e = abs(BR.value(a, x) - col(s, nm)[c]); e > worst && ((worst, which) = (e, nm)); end
            @printf("chain %d: linear observables, largest difference %.2e (%s); gas %+.2e, dump %+.2e, shed %+.2e TWh; storage cost %+.2e, op + penalty %+.3e EUR (penalty %.4g); burnt %.1e\n", c, worst, which,
                    BR.value(sys.obs[findfirst(q -> q.first == "gas_TWh", sys.obs)].second, x) - col(s, "gas_TWh")[c], ex["dump_TWh"] - col(s, "dump_TWh")[c], ex["shed_TWh"] - col(s, "shed_TWh")[c],
                    ex["c_storage"] - s.storage[c], ex["op"] + s.penalty[c] - s.op[c], s.penalty[c], ex["burnt_TWh"])
            y = BR.physical(R, x); r = y[R.block[:shed]] .- y[R.block[:dump]]; rd = vec(permutedims(s.r[c, :, :]))
            @printf("   residual of node and step: largest difference %.2e MW\n", maximum(abs, r .- rd))
            u = BR.slacks(sys.P, x)                       # limits the device state exceeds: priced there, hard here
            for k in kinds; i = findall(==(k), sys.kind); v = -min.(u[i], 0.0); maximum(v) > 1e-6 && @printf("   beyond %-20s %6d of %6d, sum %.4g, largest %.3g MW\n", k, count(>(1e-6), v), length(i), sum(v), maximum(v)); end
            # atoms at the walls of the units: outputs clamped to the box
            w = [(s.omega[c, t, g] < 0, s.omega[c, t, g] > 1) for g in R.units, t in 1:d.T]
            for car in unique(d.ucar[R.units]); i = findall(g -> d.ucar[g] == car, R.units); @printf("   %-8s beyond its box: below %d, above %d of %d\n", car, count(first, w[i, :]), count(last, w[i, :]), length(i) * d.T); end
        end
    end
    for c in (1, 3)
        x = BR.from_device(R, d.states[1], c; inner=0.02); u = BR.slacks(sys.P, x); v, i = findmin(u ./ sys.width); println("start $c, 2 % inside: smallest distance over width $v ($(sys.kind[i])); observables ", [k => round(BR.value(a, x); digits=3) for (k, a) in sys.obs[1:6]])
        v > 0 || continue
        C = BR.Chain(dirs_, x; k=2, seed=1, shifts=BR.level_shifts(sys)); PM = BR.PairMoves(pl, sys.lines); C.round = 1
        BR.pairs!(C, PM); t = minimum(@elapsed(BR.pairs!(C, PM)) for _ in 1:3); ts = @elapsed foreach(i -> BR.shift!(C, i), eachindex(C.shifts))
        w = BR.slack!(similar(C.u), pl, C.x); @printf("   after 4 rounds of pairs and one of shifts: distances kept to %.2e MW, smallest %.2e; %.1f ms per round of pairs, %.1f ms shifts\n", maximum(abs, w .- C.u), minimum(w), 1e3t, 1e3ts)
        ex = BR.extras(R, BR.coordinates(C)); println("   ", collect(zip(BR.EXTRA, round.(ex; sigdigits=6))))
    end
    if "lp" in ARGS && !net
        t = @elapsed (xs, _) = BR.solve_lp(sys.P, sys.P.c; scale=sys.scale, rows=sys.width, crossover=false, threads=4)
        v = dot(sys.P.c, xs) + BR.poly_const(R); low = minimum(BR.slacks(sys.P, xs) ./ sys.width); ex = Dict(zip(BR.EXTRA, BR.extras(R, xs)))
        @printf("LP optimum %.3f MEUR (without cren), smallest distance over width %.1e, %.0f s; burnt %.2f TWh, dump %.2f, gas %.3f, shed %.5f\n", v / 1e6, low, t, ex["burnt_TWh"], ex["dump_TWh"],
                BR.value(sys.obs[findfirst(q -> q.first == "gas_TWh", sys.obs)].second, xs), ex["shed_TWh"])
        serialize("results/barrier/c_lp.jls", xs)
    end
end
