# Campaign H11, stage 2 (docs/campaigns.md H11; docs/system/validation.md §2.7): the sampler at fixed
# weather against the optimum and the MGA envelopes on the same network and weather.
#
#   julia --project=. -t <n> scripts/h11_compare.jl <sampler config.toml> mode=eval  runs=<glob> [part=i/n] [thin=k]
#   julia --project=. -t <n> scripts/h11_compare.jl <sampler config.toml> mode=report samples=<glob> lp=<glob> pypsa=<glob>
#
# mode=eval: for the production records of the sampler runs (`runs`: a glob of run directories, each
# with out.h5; records after the warmup, every `thin`-th; this task's share `part`), the exact cost of
# the sampled capacities: our LP at fixed k (`solve_lp(...; kfixed)`, the nodal capacities
# `replicas/<c>/knodes` clamped to their box as in the sampler's energy model) on the
# configuration's weather year, the operation optimised. Writes
# samples_<i>.csv next to cfg.out: run, chain, record, step, objective, capex, opex, the carrier totals.
#
# mode=report: the samples (`samples`: a glob of samples_*.csv) against our LP optimum on the same file
# (`lp`: a glob of run directories with summary_lp.toml; its objective C*) and PyPSA's (`pypsa`: a glob
# of run directories with summary_pypsa.toml and, for MGA lines, mga_pypsa.csv). The excess of a sample
# is δ = C(k)/C* − 1. PyPSA's slack ε is relative to its total cost T (capex + opex incl. the existing
# fleet); the same absolute slack is ε·T/C* of ours. Per MGA line (co2 mode, ε) and carrier: PyPSA's
# minimum and maximum, the samples within the budget (count, min, max, quantiles), how many lie outside
# PyPSA's envelope, and the share of the envelope's width they span; per sampler variant (the run
# name without its job suffix) and its chains' means. Writes report_h11.toml and report_h11.txt next
# to cfg.out.
using ESMSampling, HDF5, Printf, TOML, Statistics, Dates
const ML = ESMSampling

cfg = ML.load_config(ARGS[1])
opts = Dict{String,String}()
for a in ARGS[2:end]
    occursin('=', a) || error("argument $a: expected key=value")
    k, v = split(a, '='; limit=2)
    k in ("mode", "runs", "part", "thin", "samples", "lp", "pypsa") || error("unknown argument $k")
    opts[k] = v
end
mode = get(opts, "mode", "eval")
out = dirname(cfg.out)
mkpath(out)

"Expand `\${VAR}` from the environment."
expandenv(s::AbstractString) = replace(s, r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}" => m -> get(ENV, m[3:end-1], ""))
"Paths matching a glob (`*` within path components, any number of them; `\${VAR}` expanded)."
function globpaths(g::AbstractString)
    g = expandenv(g)
    parts = split(g, '/'; keepempty=true)
    cur = [startswith(g, "/") ? "/" : "."]
    for (i, p) in enumerate(parts)
        (isempty(p) && i == 1) && continue
        isempty(p) && continue
        nxt = String[]
        for d in cur
            if occursin('*', p)
                isdir(d) || continue
                rx = Regex("^" * join(map(x -> replace(x, r"([.+?^$()\[\]{}|\\])" => s"\\\1"), split(p, '*')), ".*") * "\$")
                append!(nxt, [joinpath(d, f) for f in readdir(d) if occursin(rx, f)])
            else
                q = joinpath(d, p)
                ispath(q) && push!(nxt, q)
            end
        end
        cur = nxt
    end
    return sort(cur)
end
"The model keys a run must share with this configuration (the fixed-k LP is built from this one)."
const MODEL_KEYS = (:data, :levels, :brownfield, :co2_price, :weather_year, :losses, :thermal, :link_losses, :uc, :storage, :renewables)
function check_model(rc, cfg, r)
    for k in MODEL_KEYS
        a, b = getfield(rc, k), getfield(cfg, k)
        (a == b || (a isa Float64 && b isa Float64 && isnan(a) && isnan(b))) ||
            error("run $r: $k = $a, the comparison configuration has $b")
    end
end

sys = ML.load_system(cfg.data)
E = ML.energy_model(cfg, sys)
ref = ML.check_levels(cfg.levels, sys.N)
lv = ML.Layout(E.vspecs, cfg.levels[ref+1]...)
year = cfg.weather_year > 0 ? cfg.weather_year : 2013
carriers = [startswith(String(s.name), "k_") ? String(s.name)[3:end] : String(s.name) for s in E.kspecs]

if mode == "eval"
    runs = [r for r in globpaths(opts["runs"]) if isfile(joinpath(r, "out.h5")) &&
            h5open(f -> haskey(f, "replicas/1/knodes"), joinpath(r, "out.h5"))]         # sampler runs (not the eval runs)
    isempty(runs) && error("no sampler runs (out.h5 with replicas/1/knodes) match $(opts["runs"])")
    ip, pn = parse.(Int, split(get(opts, "part", "1/1"), '/'))
    thin = parse(Int, get(opts, "thin", "3"))
    W = ML.datamapped(E, ML.historical_weather(E, lv, year))
    lens = [ML.nsupport(s.B) for s in E.kspecs]
    lk = ML.Layout(E.kspecs, cfg.levels[ref+1]...)
    jobs = Tuple{String,Int,Int,Int,Vector{Float64}}[]          # (run, chain, record, step, knodes)
    for r in runs
        h5open(joinpath(r, "out.h5"), "r") do f
            every = haskey(f, "replicas/record_every") ? Int(read(f["replicas/record_every"])) : 1
            rc = ML.load_config(joinpath(r, "config.toml"))
            check_model(rc, cfg, r)
            nw = rc.mlda_warmup
            for c in 1:Int(rc.nchains)
                K = read(f["replicas/$c/knodes"])
                size(K, 1) == sum(lens) || error("$r chain $c: knodes has $(size(K, 1)) rows, the k fields $(sum(lens)) nodes")
                for j in axes(K, 2)
                    step = j * every
                    (step > nw && mod(j, thin) == 0) || continue
                    push!(jobs, (basename(r), c, j, step, K[:, j]))
                end
            end
        end
    end
    mine = [jobs[i] for i in eachindex(jobs) if mod(i - 1, pn) == ip - 1]
    println("h11_compare eval: $(length(runs)) runs, $(length(jobs)) samples (thin $thin), part $ip/$pn: $(length(mine)); ",
            "year $year, level $(cfg.levels[ref+1]), HiGHS threads $(get(ENV, "ESM_LP_THREADS", "default"))")
    flush(stdout)
    path = joinpath(out, "samples_$ip.csv")
    done = Set{Tuple{String,Int,Int}}()
    if isfile(path)                                             # resumable: finished rows are kept
        for l in readlines(path)[2:end]
            c = split(l, ',')
            length(c) == 7 + length(carriers) && push!(done, (String(c[1]), parse(Int, c[2]), parse(Int, c[3])))
        end
    else
        open(io -> println(io, join(vcat(["run", "chain", "record", "step", "objective_eur", "capex_eur", "opex_eur"],
                                         ["k_" * c * "_MW" for c in carriers]), ",")), path, "w")
    end
    for (r, c, j, step, kn) in mine
        (r, c, j) in done && continue
        off = cumsum(vcat(0, lens))
        # the physical capacities of the sample: clamped to the box, as in the sampler's energy model
        # (`energy_cost`: kc = clamp(k, lo, hi), the excess only penalised); below a brownfield floor
        # the LP's new vintage would be negative (infeasible)
        kf = [clamp.(kn[off[f]+1:off[f+1]], E.kspecs[f].lo, E.kspecs[f].hi) for f in eachindex(lens)]
        t = @elapsed sol = ML.solve_lp(E, lk, lv, W; kfixed=kf)
        open(io -> println(io, join(vcat([r, string(c), string(j), string(step), string(sol.objective), string(sol.capex),
                                          string(sol.objective - sol.capex)], [string(sum(x)) for x in kf]), ",")), path, "a")
        @printf("  %s chain %d record %d (step %d): C(k) %.6e €/a  [%.0f s]\n", r, c, j, step, sol.objective, t)
        flush(stdout)
        isfile(cfg.stop_file) && (println("stop file: exit 75"); exit(75))
    end
    println("wrote $path")
    exit(0)
end

mode == "report" || error("mode=$mode: eval or report")
# ---- samples (grouped by the sampler run's variant: its run name without the job suffix)
"The rows of the samples_*.csv files matching `g`, as columns by header name."
function read_samples(g)
    rows = Dict{String,Vector{Any}}()
    hdr = SubString{String}[]
    for p in globpaths(g)
        ls = readlines(p)
        isempty(hdr) && (hdr = split(ls[1], ','))
        for l in ls[2:end]
            c = split(l, ',')
            length(c) == length(hdr) || continue
            for (h, x) in zip(hdr, c)
                push!(get!(rows, String(h), Any[]), h == "run" ? String(x) : parse(Float64, x))
            end
        end
    end
    return rows
end
rows = read_samples(opts["samples"])
isempty(rows) && error("no samples in $(opts["samples"])")
variant(r) = replace(r, r"-[0-9]+(_[0-9]+)?$" => "")
vars = variant.(rows["run"])
Ck = Float64.(rows["objective_eur"])
chain = Int.(rows["chain"])
ktot = Dict(c => Float64.(rows["k_$(c)_MW"]) for c in carriers)
# ---- our optimum
lps = [p for p in globpaths(opts["lp"]) if isfile(joinpath(p, "summary_lp.toml"))]
isempty(lps) && error("no summary_lp.toml in $(opts["lp"])")
lp = TOML.parsefile(joinpath(lps[1], "summary_lp.toml"))
Cs = Float64(lp["objective_eur_per_a"])
δ = Ck ./ Cs .- 1
ourk = Dict(c => Float64(lp["capacity"]["k_"*c]["total_MW"]) for c in carriers if haskey(lp["capacity"], "k_" * c))
# ---- PyPSA: optima and MGA lines
lines = []
for p in globpaths(opts["pypsa"])
    isfile(joinpath(p, "summary_pypsa.toml")) || continue
    sp = TOML.parsefile(joinpath(p, "summary_pypsa.toml"))
    mp = joinpath(p, "mga_pypsa.csv")
    env = Dict{Tuple{Float64,String},Dict{String,Float64}}()
    if isfile(mp)
        for l in readlines(mp)[2:end]
            c = split(l, ',')
            length(c) == 8 || continue
            startswith(c[4], "ok") || continue
            get!(env, (parse(Float64, c[1]), String(c[2])), Dict{String,Float64}())[String(c[3])] = parse(Float64, c[7])
        end
    end
    push!(lines, (; dir=basename(p), co2=sp["co2"], total=Float64(sp["total_cost_eur_per_a"]), co2p=get(sp, "co2_price_eur_per_t", NaN),
                  cap=Dict(g => Float64(v["total_MW"]) for (g, v) in sp["capacity"]), env))
end
q(x, p) = isempty(x) ? NaN : quantile(x, p)
mn(x) = isempty(x) ? NaN : minimum(x)
mx(x) = isempty(x) ? NaN : maximum(x)
io = IOBuffer()
rep = Dict{String,Any}("created" => string(now()), "config" => ARGS[1], "year" => year, "our_optimum_eur_per_a" => Cs,
                       "our_optimum_capacity_MW" => ourk, "variants" => Dict{String,Any}(),
                       "pypsa" => [Dict("dir" => L.dir, "co2" => L.co2, "co2_price" => L.co2p, "total_eur_per_a" => L.total,
                                        "optimum_MW" => L.cap) for L in lines])
@printf(io, "H11: fixed weather %d; our LP optimum C* = %.6e €/a\n", year, Cs)
@printf(io, "%-10s %12s", "carrier", "our LP")
for L in lines; @printf(io, " %14s", first(L.dir, 14)); end
println(io)
for c in carriers
    @printf(io, "%-10s %12.0f", c, get(ourk, c, NaN))
    for L in lines; @printf(io, " %14.0f", get(L.cap, c, NaN)); end
    println(io)
end
for L in lines
    @printf(io, "PyPSA %s: co2 %s, price %.3f €/t, total T = %.6e €/a\n", L.dir, L.co2, L.co2p, L.total)
end
for v in sort(unique(vars))
    iv = findall(==(v), vars)
    d = δ[iv]
    ent = Dict{String,Any}("samples" => length(iv),
                           "excess" => Dict("min" => mn(d), "q05" => q(d, 0.05), "median" => q(d, 0.5), "q95" => q(d, 0.95), "max" => mx(d)),
                           "chains" => Dict(string(c) => Dict(g => mean(ktot[g][iv][chain[iv] .== c]) for g in carriers) for c in sort(unique(chain[iv]))),
                           "mga" => Any[])
    @printf(io, "\n== %s: %d samples; excess δ = C(k)/C* − 1: min %.4f, 5%% %.4f, median %.4f, 95%% %.4f, max %.4f\n", v, length(iv),
            mn(d), q(d, 0.05), q(d, 0.5), q(d, 0.95), mx(d))
    @printf(io, "   chain means (MW): %s\n", join(("$c: " * join(("$g $(round(Int, ent["chains"][string(c)][g]))" for g in carriers), " ")
                                                for c in sort(unique(chain[iv]))), "; "))
    for L in lines
        for ε in sort(unique(first.(collect(keys(L.env)))))
            εo = ε * L.total / Cs                               # the same absolute slack in units of our optimum
            sel = iv[δ[iv] .<= εo]
            @printf(io, "   PyPSA %s ε %.3f (ours %.4f): %d samples within the budget\n", L.dir, ε, εo, length(sel))
            @printf(io, "     %-10s %12s %12s | %12s %12s %12s %8s %8s\n", "carrier", "PyPSA min", "PyPSA max", "samples min", "median", "max", "outside", "span")
            for g in carriers
                e = get(L.env, (ε, g), nothing)
                (e === nothing || !haskey(e, "min") || !haskey(e, "max")) && continue
                x = ktot[g][sel]
                lo, hi = e["min"], e["max"]
                tol = 1e-3 * max(hi, 1.0)
                nout = count(y -> y < lo - tol || y > hi + tol, x)
                span = isempty(x) ? NaN : (maximum(x) - minimum(x)) / max(hi - lo, 1e-9)
                @printf(io, "     %-10s %12.0f %12.0f | %12.0f %12.0f %12.0f %8d %8.3f\n", g, lo, hi, mn(x), q(x, 0.5), mx(x), nout, span)
                push!(ent["mga"], Dict("pypsa" => L.dir, "eps" => ε, "eps_ours" => εo, "carrier" => g, "pypsa_min" => lo, "pypsa_max" => hi,
                                       "n" => length(sel), "samples_min" => mn(x), "samples_median" => q(x, 0.5), "samples_max" => mx(x),
                                       "outside" => nout, "span" => span))
            end
        end
    end
    rep["variants"][v] = ent
end
txt = String(take!(io))
print(txt)
write(joinpath(out, "report_h11.txt"), txt)
open(f -> TOML.print(f, rep), joinpath(out, "report_h11.toml"), "w")
println("wrote $(joinpath(out, "report_h11.toml"))")
