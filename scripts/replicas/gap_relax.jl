# The start-pair mixing test on the records of replica runs with planted starts (`replica_start_from`,
# campaign H28; the estimator and its rules: gap_relax_lib.jl; docs/system/data.md §8).
#
#   julia --project=. scripts/replicas/gap_relax.jl [--pool] [--window prod|all] [--groups A,B] [--key <observable>]...
#                                                    <out dir> <run dir> [<run dir> ...]
#
# A run dir holds out.h5 (`replicas/<c>/knodes`, `ktot`, `row_sweeps`, `chains/<c>/start` = the planted
# group) and config.toml (run from the repository root: its data path). The chains form two groups by
# their start kind (`--groups NL,DE` fixes which is A; default: the order of first appearance; a group may
# be a union of start kinds, `--groups S1+S3,S2+S4`). `--key <observable>` (repeatable; a name below, with or
# without the `nlde` mark) adds an observable to the verdict lines and `gap_series.csv`. With
# `--pool` the chains of all runs are pooled into one test (the runs must have the same records); else
# each run is judged alone. `--window prod` (default) fits on the production records (the kernel
# frozen), `all` on every record from the start. Observables, per run (or the pool):
#   x                the solar placement (k_NL1_1 − k_DE1_9)/(k_NL1_1 + k_DE1_9) (h26_read.jl; only where the
#                    system has both nodes, as has the `nlde` mark);
#   <carrier> net, <carrier> c<d>#j   the "net" and country-level Haar coefficients of every k field
#                    (criterion_lib.jl `field_bases`, MW); the solar one separating NL1 1 from DE1 9 is
#                    marked `nlde` (the smallest country-level support with the two on opposite signs);
#   <carrier> total  the carrier totals (MW).
# Outputs in <out dir>/<name>/ (<name> the run dir's name, or "pool"):
#   gap_relax.csv    per observable: g0, g_end, s_pool, z_end, met, λ (per step) with bootstrap sd and
#                    95 % interval, τ_fit and its interval, the records fitted, τ_pt, τ_lb (steps), the same in
#                    operation sweeps (× sweeps per step of the production: what the program ran, the mean
#                    over the runs), the chains that crossed, and in the chains' own sweeps (× the mean
#                    per-chain sweeps per step, `inner`);
#   gap_series.csv   g(t) and se(t) per record (step) of the key observables: x, the NL/DE solar contrast,
#                    the solar total and those of `--key`;
#   gap_relax.toml   the verdict lines of the key observables, sweeps per step, groups, window.
using Statistics, Printf, Random
import ESMSampling
const ML = ESMSampling
const H5 = ML.HDF5
include(joinpath(@__DIR__, "criterion_lib.jl"))       # field_bases
include(joinpath(@__DIR__, "gap_relax_lib.jl"))

function read_gap_run(dir)
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    H5.h5open(joinpath(dir, "out.h5"), "r") do f
        spc = haskey(f, "replicas/record_every") ? Int(read(f["replicas/record_every"])) : 1
        nch = length(filter(k -> tryparse(Int, k) !== nothing, keys(f["replicas"])))
        ch = [(; start=string(read(f["chains/$c/start"])), ktot=read(f["replicas/$c/ktot"]), knodes=read(f["replicas/$c/knodes"]),
                 rsw=haskey(f, "replicas/$c/row_sweeps") ? vec(read(f["replicas/$c/row_sweeps"])) : nothing,
                 inner=vec(read(f["replicas/$c/inner"]))) for c in 1:nch]
        (; cfg, spc, ch, carriers=String.(read(f["replicas/carriers"])), name=basename(normpath(dir)))
    end
end

"Operation sweeps per replica step over the production records (the row sweeps recorded per host checkpoint; else the sweeps per step)."
function sweeps_per_step(chs, spc, nw)
    c = chs[1]
    c.rsw !== nothing && length(c.rsw) > nw && return sum(c.rsw[nw+1:end]) / ((length(c.rsw) - nw) * spc)
    return mean(mean(x.inner[nw+1:end]) for x in chs)
end

"Sweeps per replica step per chain over the production records, mean over the chains (`inner`)."
chain_sweeps_per_step(chs, nw) = mean(mean(x.inner[nw+1:end]) for x in chs)

"The observables: name => chains × records, and the names of the key ones (x, the NL/DE solar contrast where the nodes exist, the solar total)."
function observables(P, chs, carriers)
    E = P.E; sys = E.sys
    sups = [collect(sp.B.support) for sp in E.kspecs]
    off = vcat(0, cumsum(length.(sups)))
    bases = field_bases(E.parts, sups, ML.transfer_edges(sys))
    fs = findfirst(c -> c == "solar", carriers)
    ia = findfirst(n -> sys.nodes[n] == "NL1 1", sups[fs]); ib = findfirst(n -> sys.nodes[n] == "DE1 9", sups[fs])
    obs = Pair{String,Matrix{Float64}}[]
    stack(f) = reduce(vcat, [reshape(f(c), 1, :) for c in chs])
    pair = ia !== nothing && ib !== nothing
    pair && push!(obs, "x" => stack(c -> (c.knodes[off[fs]+ia, :] .- c.knodes[off[fs]+ib, :]) ./ (c.knodes[off[fs]+ia, :] .+ c.knodes[off[fs]+ib, :])))
    nlde = ""
    for (f, B) in enumerate(bases)
        r = off[f]+1:off[f+1]
        cand = [j for j in eachindex(B.labels) if startswith(B.labels[j], "c")]
        jsep = 0
        if f == fs && pair
            sep = [j for j in cand if B.U[ia, j] * B.U[ib, j] < 0]
            isempty(sep) || (jsep = sep[argmin(B.sizes[sep])])
        end
        for j in eachindex(B.labels)
            (B.labels[j] == "net" || startswith(B.labels[j], "c")) || continue
            nm = "$(carriers[f]) $(B.labels[j])#$j" * (j == jsep ? " nlde" : "")
            j == jsep && (nlde = nm)
            push!(obs, nm => stack(c -> vec(B.U[:, j]' * c.knodes[r, :])))
        end
        push!(obs, "$(carriers[f]) total" => stack(c -> c.ktot[f, :]))
    end
    return obs, filter(!isempty, [pair ? "x" : "", nlde, "solar total"])
end

fmt(v) = v isa AbstractFloat ? (isnan(v) ? "NaN" : isinf(v) ? (v > 0 ? "Inf" : "-Inf") : @sprintf("%.6g", v)) : string(v)

"The key observables with those of `--key` appended (a name with or without the `nlde` mark)."
function add_keys(key, names, extra)
    key = copy(key)
    for k in extra
        i = findfirst(n -> n == k || n == k * " nlde", names)
        i === nothing && error("gap_relax: --key \"$k\" is not an observable; e.g. $(join(names[1:min(6, end)], ", "))")
        names[i] in key || push!(key, names[i])
    end
    return key
end

"""
The groups' names and chain indices from the chains' start kinds: `groups` two names, each a start kind or a
union "S1+S3"; `nothing`: the two start kinds in order of first appearance.
"""
function group_chains(starts, groups)
    gs = groups === nothing ? unique(starts) : groups
    length(gs) == 2 || error("gap_relax: two groups needed, the chains have start kinds $(unique(starts))")
    A = findall(in(split(gs[1], '+')), starts); B = findall(in(split(gs[2], '+')), starts)
    (isempty(A) || isempty(B)) && error("gap_relax: group $(gs[1]) has $(length(A)) chains, $(gs[2]) $(length(B))")
    isempty(intersect(A, B)) || error("gap_relax: the groups $(gs[1]) and $(gs[2]) share chains")
    return gs, A, B
end

function judge(outdir, name, chs, cfg, spc, carriers, P; window="prod", groups=nothing, keys=String[], sps=nothing)
    starts = [c.start for c in chs]
    gs, A, B = group_chains(starts, groups)
    nrec = size(chs[1].ktot, 2)
    nw = cfg.mlda_warmup ÷ spc
    t = spc .* (1:nrec)
    win = window == "all" ? (1:nrec) : (nw+1:nrec)
    sps === nothing && (sps = sweeps_per_step(chs, spc, nw))
    cps = chain_sweeps_per_step(chs, nw)
    obs, key = observables(P, chs, carriers)
    key = add_keys(key, first.(obs), keys)
    d = joinpath(outdir, name); mkpath(d)
    rows = Any[]
    series = Dict{String,Any}()
    for (k, (nm, X)) in enumerate(obs)
        r = gap_relax(X, A, B, t; win, rng=MersenneTwister(1000 + k))
        push!(rows, (nm, r))
        nm in key && (series[nm] = r)
    end
    open(joinpath(d, "gap_relax.csv"), "w") do io
        println(io, "observable,g0,g_end,s_pool,z0,informative,z_end,met,lambda_per_step,lambda_sd,lambda_lo,lambda_hi,tau_fit_steps,tau_lo_steps,tau_hi_steps,n_fit,tau_pt_steps,tau_lb_steps,dt_steps,sweeps_per_step,tau_fit_sweeps,tau_lb_sweeps,crossed,chain_sweeps_per_step,tau_fit_chain_sweeps,tau_lb_chain_sweeps")
        for (nm, r) in rows
            println(io, join(vcat("\"$nm\"", fmt.([r.g0, r.gend, r.spool, r.z0]), string(r.informative), fmt(r.zend), string(r.met),
                                  fmt.([r.λ, r.λsd, r.λlo, r.λhi, r.τfit, r.τlo, r.τhi]), string(r.nfit),
                                  fmt.([r.τpt, r.τlb, r.Δt, sps, r.τfit * sps, r.τlb * sps]), "\"$(join(r.crossed, ' '))\"",
                                  fmt.([cps, r.τfit * cps, r.τlb * cps])), ","))
        end
    end
    open(joinpath(d, "gap_series.csv"), "w") do io
        println(io, "step," * join(("\"g $k\",\"se $k\"" for k in key), ","))
        for i in 1:nrec
            println(io, string(t[i]), ",", join((fmt(series[k].g[i]) * "," * fmt(series[k].se[i]) for k in key), ","))
        end
    end
    verdict(r) = (r.informative ? "" : @sprintf("UNINFORMATIVE (z0 %.2f < 2): ", r.z0)) * (r.met ? @sprintf("met (z_end %.2f); τ_fit %.0f steps [%.0f, %.0f] = %.0f sweeps", r.zend, r.τfit, r.τlo, r.τhi, r.τfit * sps) :
                         @sprintf("not met (z_end %.1f); τ_lb %.3g steps = %.3g sweeps (τ_pt %.3g, τ_fit %.3g [%.3g, %.3g] steps); crossed %s",
                                  r.zend, r.τlb, r.τlb * sps, r.τpt, r.τfit, r.τlo, r.τhi, isempty(r.crossed) ? "none" : join(r.crossed, " ")))
    open(joinpath(d, "gap_relax.toml"), "w") do io
        println(io, "groups = [\"$(gs[1])\", \"$(gs[2])\"]\nchains_A = $(A)\nchains_B = $(B)\nwindow = \"$window\"\nrecords = $(length(win))\nrecord_every = $spc")
        @printf(io, "sweeps_per_step = %.4g\n", sps)
        @printf(io, "chain_sweeps_per_step = %.4g\n", cps)
        for k in key
            println(io, "\"$k\" = \"$(verdict(series[k]))\"")
        end
        println(io, "not_met = [", join(("\"$nm\"" for (nm, r) in rows if !r.met), ", "), "]")
        println(io, "informative = [", join(("\"$nm\"" for (nm, r) in rows if r.informative), ", "), "]")
    end
    println("\n#### $name: groups A = $(gs[1]) $A, B = $(gs[2]) $B; window $window ($(length(win)) records × $spc steps), sweeps/step $(round(sps; digits=3)) (per chain $(round(cps; digits=3)))")
    for k in key
        println(@sprintf("  %-22s g0 %+.4g  g_end %+.4g  ", k, series[k].g0, series[k].gend), verdict(series[k]))
    end
    nm_not = [nm for (nm, r) in rows if !r.met]
    println("  not met: $(length(nm_not)) of $(length(rows)): ", join(nm_not, "; "))
    println("  informative (start gap z0 >= 2): ", join((@sprintf("%s (z0 %.1f, %s)", nm, r.z0, r.met ? "met" : "not met") for (nm, r) in rows if r.informative), "; "))
    return rows
end

function main(args)
    pool = "--pool" in args
    window = "prod"; groups = nothing; keys = String[]
    rest = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--pool"
        elseif a == "--window"; window = args[i+1]; i += 1
        elseif a == "--groups"; groups = String.(split(args[i+1], ",")); i += 1
        elseif a == "--key"; push!(keys, args[i+1]); i += 1
        else push!(rest, a)
        end
        i += 1
    end
    window in ("prod", "all") || error("--window prod|all")
    length(rest) >= 2 || error("usage: gap_relax.jl [--pool] [--window prod|all] [--groups A,B] [--key <observable>]... <out dir> <run dir> ...")
    outdir = rest[1]; runs = [read_gap_run(d) for d in rest[2:end]]
    cfg = runs[1].cfg
    P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
    if pool
        all(size(r.ch[1].ktot, 2) == size(runs[1].ch[1].ktot, 2) && r.spc == runs[1].spc && r.cfg.mlda_warmup == cfg.mlda_warmup for r in runs) ||
            error("--pool: the runs differ in records, record_every or warm-up")
        sps = mean(sweeps_per_step(r.ch, r.spc, r.cfg.mlda_warmup ÷ r.spc) for r in runs)
        judge(outdir, "pool", reduce(vcat, [r.ch for r in runs]), cfg, runs[1].spc, runs[1].carriers, P; window, groups, keys, sps)
    else
        for r in runs
            judge(outdir, r.name, r.ch, r.cfg, r.spc, r.carriers, P; window, groups, keys)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
