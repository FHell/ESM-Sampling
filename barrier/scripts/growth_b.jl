# tau (passes) against size, one table per system and arm, and R = tau at the largest over tau at the smallest size (docs/barrier_test.md §4).
#   julia --project=. barrier/scripts/growth_b.jl BURN FILE...    files of one system and arm in the order of the sizes
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
let burn = parse(Int, ARGS[1]), runs = [deserialize(f) for f in ARGS[2:end]]
    js = [BR.judge(r.names, [Float64.(x) for x in r.X]; burn) for r in runs]
    top(J, sel) = (v = [j for j in J if sel(j.name)]; isempty(v) ? nothing : v[argmax([j.τ for j in v])])
    israndom(n) = startswith(n, "random"); islog(n) = startswith(n, "log "); r1 = runs[1]
    println("== $(r1.system) ... $(runs[end].system)  weights $(r1.weights), $(startswith(r1.weights, "zero") ? "k" : "kappa") $(r1.kappa), passes per start $(join((size(r.X[1], 2) for r in runs), "/")), burn-in $burn")
    function line(lbl, cells; ratio=true)
        s = join((c === nothing ? lpad("-", 14) : lpad(@sprintf("%.1f±%.1f%s", c.τ, c.se, c.flag), 14) for c in cells))
        a, b = cells[1], cells[end]
        ratio && a !== nothing && b !== nothing && (R = b.τ / a.τ; s *= @sprintf("   R %.2f±%.2f", R, R * sqrt((a.se / a.τ)^2 + (b.se / b.τ)^2)))
        println(rpad(lbl, 30), s)
    end
    println(rpad("size", 30), join((lpad(split(r.system, "_"; limit=2)[2], 14) for r in runs)))
    line("slowest of all", [top(J, _ -> true) for J in js]); println(rpad("   which", 30), join((lpad(top(J, _ -> true).name, 14) for J in js), " "))
    line("slowest named", [top(J, n -> !israndom(n) && !islog(n)) for J in js]); line("slowest of 50 random", [top(J, israndom) for J in js]); line("slowest log u", [top(J, islog) for J in js])
    println(rpad("median random / log u", 30), join((lpad(@sprintf("%.1f / %.1f", median(j.τ for j in J if israndom(j.name)), median([j.τ for j in J if islog(j.name)])), 14) for J in js)))
    for nm in r1.names[1:r1.nobs]
        all(nm in r.names for r in runs) && line("  " * nm, [J[findfirst(==(nm), r.names)] for (J, r) in zip(js, runs)])
    end
    f(g) = join((lpad(g(J, r), 14) for (J, r) in zip(js, runs)))
    println(rpad("arrival, named, A/B", 30), f((J, r) -> @sprintf("%d/%d", maximum(j.arrive[1] for j in J[1:r.nobs]), maximum(j.arrive[2] for j in J[1:r.nobs]))))
    println(rpad("arrival, all, A/B", 30), f((J, r) -> @sprintf("%d/%d", maximum(j.arrive[1] for j in J), maximum(j.arrive[2] for j in J))))
    println(rpad("|gap| or |fifth| > 3, of", 30), f((J, r) -> @sprintf("%d, %d of %d", count(abs(j.gap) > 3 for j in J), count(abs(j.fifth) > 3 for j in J), length(J))))
    startswith(r1.weights, "zero") || println(rpad("identity z, A/B", 30), f((J, r) -> (I = BR.identity([Float64.(x) for x in r.X]; burn); @sprintf("%+.1f/%+.1f", I[1].z, I[2].z))))
    println(rpad("cost: mean ± se, MEUR", 30), f((J, r) -> @sprintf("%.4g±%.1g", J[1].mean, J[1].sd * sqrt(J[1].τ / sum(size(x, 2) - burn for x in r.X)))))
    any(startswith("mean level"), r1.names) && println(rpad("sd of the mean level(s)", 30), f((J, r) -> (s = [j.sd for j in J if startswith(j.name, "mean level")]; length(s) == 1 ? @sprintf("%.4f", s[1]) : @sprintf("%.3f-%.3f", extrema(s)...))))
    println(rpad("pivots lost; u kept", 30), f((J, r) -> hasproperty(r, :lost) ? "$(r.lost);$(r.kept)" : "not counted"))
    println(rpad("n; m", 30), f((J, r) -> "$(r.cost.n);$(r.cost.m)")); println(rpad("tree height", 30), f((J, r) -> string(r.cost.height)))
    println(rpad("mult-adds: factor", 30), f((J, r) -> @sprintf("%.2g", r.cost.factor))); println(rpad("  directions", 30), f((J, r) -> @sprintf("%.2g", r.cost.directions)))
    println(rpad("  limits touched x evals", 30), f((J, r) -> @sprintf("%.2g", r.cost.terms))); println(rpad("ms per pass (4 threads)", 30), f((J, r) -> @sprintf("%.3g", 1e3 * mean(r.pass_s))))
end
