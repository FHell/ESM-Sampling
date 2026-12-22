# Scaling and cooling tables from results/ladder/*.toml:  julia --project=. ladder/scripts/summary.jl [DIR]
import TOML
using Printf

num(x) = x isa AbstractString ? parse(Float64, x) : Float64(x)
dir = isempty(ARGS) ? "results/ladder" : ARGS[1]
res = [TOML.parsefile(joinpath(dir, f)) for f in readdir(dir) if endswith(f, ".toml")]

"Least-squares slope of log y against log x."
function slope(x, y)
    length(x) < 2 && return NaN
    a = log.(x); b = log.(y)
    ma = sum(a) / length(a); mb = sum(b) / length(b)
    sum((a .- ma) .* (b .- mb)) / sum(abs2, a .- ma)
end

mix = filter(r -> r["mode"] == "mix", res)
groups = sort(unique([(r["rung"], r["variant"]) for r in mix]))
for (rung, var) in groups
    g = filter(r -> r["rung"] == rung && r["variant"] == var, mix)
    sizes = sort(unique([r["size"] for r in g]))
    arms = sort(unique([r["arm"] for r in g]))
    names = [o["name"] for o in g[1]["obs"]]
    for (k, name) in enumerate(names)
        println("\n## $rung $var: tau of $name, sweeps ('>' or '*' = window not closed / chain < 50 tau; R = split R-hat if > 1.1)")
        @printf("%-14s", "arm"); foreach(n -> @printf("%18d", n), sizes); println("   fail-rule ratios")
        for a in arms
            @printf("%-14s", a)
            τs = Float64[]; ok = Bool[]
            for n in sizes
                i = findfirst(r -> r["arm"] == a && r["size"] == n, g)
                if i === nothing
                    @printf("%18s", "-"); push!(τs, NaN); push!(ok, false); continue
                end
                o = g[i]["obs"][k]
                τ = num(o["tau"]); R = num(o["rhat"]); c = o["closed"]
                push!(τs, τ); push!(ok, c)
                str = isnan(τ) ? "nan" : (c ? @sprintf("%.1f", τ) : @sprintf(">%.0f*", τ))
                R > 1.1 && (str *= @sprintf(" R%.2f", R))
                @printf("%18s", str)
            end
            L = length(sizes)
            println("   ", join([isfinite(τs[i] / τs[i-1]) ? @sprintf("%.1f%s", τs[i] / τs[i-1], ok[i] && ok[i-1] ? "" : "?") : "-" for i in max(2, L - 1):L], " "))
        end
    end
    println("\n## $rung $var: start gap e-fold / meeting sweep, observable 1 (- = not reached or starts not apart); run length")
    for a in arms
        @printf("%-14s", a)
        for n in sizes
            i = findfirst(r -> r["arm"] == a && r["size"] == n, g)
            i === nothing && (@printf("%18s", "-"); continue)
            o = g[i]["obs"][1]
            f(x) = x < 0 ? "-" : string(x)
            @printf("%18s", "$(f(o["efold"]))/$(f(o["meet"])) n=$(g[i]["sweeps"])")
        end
        println()
    end
    println("\n## $rung $var: ms per sweep and chain | slot evaluations per sweep / size; exponents fitted over sizes >= 64")
    for a in arms
        @printf("%-14s", a)
        xs = Int[]; ts = Float64[]; es = Float64[]
        for n in sizes
            i = findfirst(r -> r["arm"] == a && r["size"] == n, g)
            i === nothing && (@printf("%18s", "-"); continue)
            t = 1e3 * num(g[i]["seconds_per_sweep"]); e = num(g[i]["slot_evals_per_sweep"]) / n
            @printf("%18s", @sprintf("%.3g|%.3g", t, e))
            n >= 64 && (push!(xs, n); push!(ts, t); push!(es, e))
        end
        @printf("   time^%.2f", slope(xs, ts))
        all(>(0), es) && @printf("  evals^%.2f", slope(xs, es .* xs))
        println()
    end
end

cool = filter(r -> r["mode"] == "cool", res)
for (rung, var, b1) in sort(unique([(r["rung"], r["variant"], num(r["beta1"])) for r in cool]))
    g = filter(r -> r["rung"] == rung && r["variant"] == var && num(r["beta1"]) == b1, cool)
    sizes = sort(unique([r["size"] for r in g]))
    println("\n## cooling $rung $var to beta1=$b1: smallest s (sweeps per doubling) within 1.5x equilibrium excess; (>s = none up to s) [final excess/eq at last s]")
    @printf("%-14s", "arm"); foreach(n -> @printf("%18d", n), sizes); println()
    for a in sort(unique([r["arm"] for r in g]))
        @printf("%-14s", a)
        for n in sizes
            i = findfirst(r -> r["arm"] == a && r["size"] == n, g)
            i === nothing && (@printf("%18s", "-"); continue)
            r = g[i]
            s = r["smin"] > 0 ? string(r["smin"]) : ">$(r["s"][end])"
            @printf("%18s", @sprintf("%s [%.2f]", s, num(r["excess"][end]) / num(r["eq_excess"])))
        end
        println()
    end
    println("equilibrium excess per size (first quarter / last quarter of the kept half):")
    @printf("%-14s", "eq")
    for n in sizes
        r = g[findfirst(r -> r["size"] == n, g)]
        @printf("%18s", @sprintf("%.3g (%.3g/%.3g)", num(r["eq_excess"]), num(r["eq_early"]), num(r["eq_late"])))
    end
    println()
end
