# The end-to-end criterion on the records of replica–Langevin runs (campaign H21; criterion_lib.jl
# for the estimators and their exact rules; docs/system/data.md "Replica criterion").
#
#   julia --project=. scripts/replicas/criterion.jl [--prod-steps N] <out dir> <run dir> [<run dir> ...]
#
# `--prod-steps N` (or env CRITERION_PROD_STEPS) ignores every record and probe past production step N
# (`window_run`); without it the whole production is read.
#
# A run dir holds out.h5 (the replica records, `replicas/<c>/...`), config.toml (the run's
# configuration; its `data` path is read from the repository root: run from there), summary_device.toml
# (the per-step device profile). Collected runs (campaigns/<id>/runs/) lack out.h5; the archive
# (/p/projects/coen/esm/archive/<id>/<run>/, read only) has it. Per run <out dir>/<run name>/:
#   carriers.csv    per carrier: production mean of the low and high chains, their sd, z, "met in production",
#                   the meeting step (−1: not met) and its wall seconds and GPU-hours;
#   contrasts.csv   per k field and space level (net, country c<d>, node n<d>): coefficients, not met,
#                   latest and median meeting step, largest production z, rms gap relative to the field's
#                   total (needs `replicas/<c>/knodes`; runs before it was recorded have none);
#   lag.csv         per carrier and chain: production mean of the probe gap/β_k∂K and its SE, D̃, sweeps per
#                   step (end of the run, production mean);
#   cost.csv        seconds per step by part (the profile), the wall seconds per step of the production,
#                   the host share, compile seconds, GPU-hours to the meeting of the slowest carrier and of
#                   the slowest coarse contrast;
#   criterion.toml  the same in one file.
# And <out dir>/ladder.csv, ladder_fits.csv across the runs: per run N, T, rows, step seconds,
# host share, sweeps per step, the meeting steps of the slowest carrier and the slowest coarse
# contrast, GPU-hours to them; the fitted exponents of every column in N (equal T) and in T (equal
# N) where three rungs exist.
using Statistics, Printf, Random
import ESMSampling
const ML = ESMSampling
include(joinpath(@__DIR__, "criterion_lib.jl"))
const H5 = ML.HDF5

rd(f, k) = read(f[k])

"Read the records of one run directory."
function read_run(dir::AbstractString)
    h5 = joinpath(dir, "out.h5")
    isfile(h5) || error("$dir: no out.h5 (collected runs keep only summaries; use the archive directory)")
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    prof = Dict{String,Float64}()
    sd = joinpath(dir, "summary_device.toml")
    isfile(sd) && (d = ML.TOML.parsefile(sd); prof = Dict(k => Float64(v) for (k, v) in get(d, "device_profile_seconds", Dict())))
    H5.h5open(h5, "r") do f
        spc = haskey(f, "replicas/record_every") ? Int(rd(f, "replicas/record_every")) : 1   # the CPU driver records every step
        nch = length(filter(k -> tryparse(Int, k) !== nothing, keys(f["replicas"])))
        chains = map(1:nch) do c
            g = "replicas/$c/"
            has(k) = haskey(f, g * k)
            pr = haskey(f, g * "probe") ? Dict(k => rd(f, g * "probe/" * k) for k in keys(f[g*"probe"])) : Dict{String,Any}()
            (; start=string(rd(f, "chains/$c/start")), ktot=rd(f, g * "ktot"), knodes=has("knodes") ? rd(f, g * "knodes") : nothing,
             inner=vec(rd(f, g * "inner")), time=rd(f, g * "time"), probe=pr, eta_w=rd(f, g * "eta_w"),
             Q=haskey(f, "chains/$c/Q") ? rd(f, "chains/$c/Q") : nothing)
        end
        return (; cfg, prof, spc, chains, steps=cfg.mlda_warmup + cfg.nsamples, carriers=String.(rd(f, "replicas/carriers")), dir,
                qnames=haskey(f, "quantity_names") ? String.(rd(f, "quantity_names")) : String[])
    end
end

"""
    window_run(R, prod_steps) -> R

The run R (`read_run`) cut to its first `prod_steps` production steps: every record of a step beyond
`mlda_warmup + prod_steps` is dropped (carriers, knodes, Q, inner, time, eta_w) together with the probes
of those steps, and `R.steps` becomes `mlda_warmup + prod_steps`. `nothing` or a window at least as long as
the production returns R unchanged.
"""
function window_run(R, prod_steps)
    (prod_steps === nothing || R.steps <= R.cfg.mlda_warmup + prod_steps) && return R
    prod_steps >= 0 || error("window_run: prod_steps = $prod_steps")
    nrec = size(R.chains[1].ktot, 2)
    keep = min(nrec, R.cfg.mlda_warmup ÷ R.spc + prod_steps ÷ R.spc)
    lastcol(A, n) = A isa AbstractArray && ndims(A) >= 2 && size(A, ndims(A)) == n ? A[ntuple(_ -> Colon(), ndims(A) - 1)..., 1:keep] : A
    chains = map(R.chains) do c
        np = haskey(c.probe, "it") ? size(c.probe["it"], 2) : 0
        sel = np > 0 ? findall(<=(R.cfg.mlda_warmup + prod_steps), c.probe["it"][1, :]) : Int[]
        pr = Dict{String,Any}(k => (np > 0 && ndims(v) >= 2 && size(v, ndims(v)) == np ? v[ntuple(_ -> Colon(), ndims(v) - 1)..., sel] : v) for (k, v) in c.probe)
        merge(c, (; ktot=lastcol(c.ktot, nrec), knodes=c.knodes === nothing ? nothing : lastcol(c.knodes, nrec), inner=c.inner[1:keep],
                  time=lastcol(c.time, nrec), probe=pr, eta_w=lastcol(c.eta_w, nrec), Q=c.Q === nothing ? nothing : lastcol(c.Q, nrec)))
    end
    return merge(R, (; chains, steps=R.cfg.mlda_warmup + prod_steps))
end

"The criterion of one run: a Dict of tables (vectors of NamedTuples) and scalars."
function criterion_run(R; P=nothing)
    cfg, spc, chains = R.cfg, R.spc, R.chains
    starts = [c.start for c in chains]
    nrec = size(chains[1].ktot, 2)
    nwarm_rec = cfg.mlda_warmup ÷ spc
    wall = chains[1].time[1, :]
    out = Dict{String,Any}()
    # (a) carriers
    car = NamedTuple[]
    for (i, nm) in enumerate(R.carriers)
        X = reduce(vcat, [reshape(c.ktot[i, :], 1, :) for c in chains])
        sm = series_meeting(X, starts, spc, wall; nwarm=nwarm_rec)
        push!(car, merge((; carrier=nm), sm, (; meet_gpu_h=sm.met ? sm.meet_wall / 3600 : NaN)))
    end
    out["carriers"] = car
    # (b) coarse contrasts
    con, totals = NamedTuple[], Float64[]
    source = "none"
    if P !== nothing
        E = P.E
        supports = [s.B.support for s in E.kspecs]
        length(supports) == length(R.carriers) || error("the model has $(length(supports)) k fields, the run $(length(R.carriers)) carriers")
        bases = field_bases(E.parts, supports, ML.transfer_edges(E.sys))
        if all(c.knodes !== nothing for c in chains)
            Ks = [c.knodes for c in chains]; source = "knodes"
        elseif all(c.Q !== nothing for c in chains) && !isempty(R.qnames)
            Ks = [country_pseudo_k(c.Q, R.qnames, R.carriers, supports, E.sys.country) for c in chains]; source = "country totals (Q)"
        else
            Ks = nothing
        end
        if Ks !== nothing
            con, totals = contrast_levels(Ks, length.(supports), bases, starts, spc, wall; nwarm=nwarm_rec)
            source == "knodes" || (con = filter(r -> r.kind in ("net", "country"), con))     # the node contrasts need the node values
            con = [merge(r, (; carrier=R.carriers[r.field], source, meet_gpu_h=r.meet_max >= 0 ? (wall[r.meet_max ÷ spc] - wall[1]) / 3600 : NaN)) for r in con]
        end
    end
    out["contrasts"] = con
    # (c) lag
    lag = NamedTuple[]
    for (ci, c) in enumerate(chains)
        isempty(c.probe) && continue
        ls = lag_stats(c.probe["gap"], vec(c.probe["dtilde"]), c.probe["it"][1, :], cfg.mlda_warmup)
        prod = c.inner[nwarm_rec+1:end]
        for (i, nm) in enumerate(R.carriers)
            push!(lag, (; chain=ci, start=c.start, carrier=nm, gap_mean=ls.gap_mean[i], gap_se=ls.gap_se[i], dtilde_mean=ls.dtilde_mean,
                        nprobes=ls.nprobes, inner_end=c.inner[end], inner_prod=isempty(prod) ? NaN : mean(prod)))
        end
    end
    out["lag"] = lag
    # (d) cost
    cp = isempty(R.prof) ? (; device_s=NaN, host_s=NaN, step_s=NaN, host_share=NaN, operation_s=NaN, redraw_wait_s=NaN, compile_s=NaN) : cost_parts(R.prof)
    wps = wall_per_step(wall, spc, nwarm_rec)
    slow_car = isempty(car) ? NaN : (all(c.met for c in car) ? maximum(c.meet_gpu_h for c in car) : Inf)
    slow_con = isempty(con) ? NaN : (all(r.n_notmet == 0 for r in con) ? maximum(r.meet_gpu_h for r in con) : Inf)
    meet_car = isempty(car) ? -1 : (all(c.met for c in car) ? maximum(c.meet_step for c in car) : -1)
    meet_con = isempty(con) ? -1 : (all(r.n_notmet == 0 for r in con) ? maximum(r.meet_max for r in con) : -1)
    levels = cfg.levels
    N, h = levels[end][1], levels[end][2]
    out["cost"] = (; cp..., wall_per_step_s=wps, gpu_h_to_meet_carriers=slow_car, gpu_h_to_meet_contrasts=slow_con,
                   meet_step_carriers=meet_car, meet_step_contrasts=meet_con, N=N, T=8760 ÷ h, hours=h,
                   rows=cfg.nchains * (cfg.replicas + 1), steps=R.steps,
                   inner_end=maximum(c.inner[end] for c in chains), inner_prod=mean(mean(c.inner[nwarm_rec+1:end]) for c in chains))
    out["totals"] = totals
    return out
end

function write_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join((x isa AbstractFloat ? @sprintf("%.6g", x) : string(x) for x in r), ","))
        end
    end
end

function write_run(outdir, name, X)
    d = joinpath(outdir, name); mkpath(d)
    write_csv(joinpath(d, "carriers.csv"), ["carrier", "m_low", "m_high", "s_pool", "z", "met_prod", "met", "meet_step", "meet_wall_s", "meet_gpu_h"],
              [(r.carrier, r.m_low, r.m_high, r.s_pool, r.z, r.met_prod, r.met, r.meet_step, r.meet_wall, r.meet_gpu_h) for r in X["carriers"]])
    write_csv(joinpath(d, "contrasts.csv"), ["carrier", "level", "kind", "ncoef", "n_notmet", "meet_max_step", "meet_med_step", "z_max", "gap_rel", "meet_gpu_h", "source"],
              [(r.carrier, r.level, r.kind, r.ncoef, r.n_notmet, r.meet_max, r.meet_med, r.z_max, r.gap_rel, r.meet_gpu_h, r.source) for r in X["contrasts"]])
    write_csv(joinpath(d, "lag.csv"), ["chain", "start", "carrier", "gap_mean", "gap_se", "dtilde_mean", "nprobes", "inner_end", "inner_prod"],
              [(r.chain, r.start, r.carrier, r.gap_mean, r.gap_se, r.dtilde_mean, r.nprobes, r.inner_end, r.inner_prod) for r in X["lag"]])
    c = X["cost"]
    write_csv(joinpath(d, "cost.csv"), collect(string.(keys(c))), [Tuple(values(c))])
    tm = Dict("carriers" => [Dict(string(k) => v for (k, v) in pairs(r)) for r in X["carriers"]],
              "cost" => Dict(string(k) => v for (k, v) in pairs(c)))
    sanitize(x) = x isa AbstractFloat && !isfinite(x) ? string(x) : x
    tm["carriers"] = [Dict(k => sanitize(v) for (k, v) in r) for r in tm["carriers"]]
    tm["cost"] = Dict(k => sanitize(v) for (k, v) in tm["cost"])
    open(io -> ML.TOML.print(io, tm; sorted=true), joinpath(d, "criterion.toml"), "w")
end

function ladder(outdir, names, Xs, Rs)
    rows = [(; run=n, N=X["cost"].N, T=X["cost"].T, family="M=$(R.cfg.replicas) chains=$(R.cfg.nchains) repair=$(R.cfg.replica_repair_rounds)",
             rows=X["cost"].rows, step_s=X["cost"].step_s, wall_step_s=X["cost"].wall_per_step_s, host_share=X["cost"].host_share,
             inner_prod=X["cost"].inner_prod, meet_carriers=Float64(X["cost"].meet_step_carriers), meet_contrasts=Float64(X["cost"].meet_step_contrasts),
             gpuh_carriers=X["cost"].gpu_h_to_meet_carriers, gpuh_contrasts=X["cost"].gpu_h_to_meet_contrasts) for (n, X, R) in zip(names, Xs, Rs)]
    write_csv(joinpath(outdir, "ladder.csv"), ["run", "N", "T", "rows", "step_s", "wall_step_s", "host_share", "inner_prod", "meet_step_carriers",
                                               "meet_step_contrasts", "gpuh_carriers", "gpuh_contrasts"],
              [(r.run, r.N, r.T, r.rows, r.step_s, r.wall_step_s, r.host_share, r.inner_prod, r.meet_carriers, r.meet_contrasts, r.gpuh_carriers, r.gpuh_contrasts) for r in rows])
    fits = NamedTuple[]
    for key in (:step_s, :wall_step_s, :inner_prod, :meet_carriers, :meet_contrasts, :gpuh_carriers, :gpuh_contrasts)
        append!(fits, ladder_fits(rows, key))
    end
    write_csv(joinpath(outdir, "ladder_fits.csv"), ["key", "axis", "fixed", "family", "n", "slope", "se"], [(f.key, f.axis, f.fixed, f.family, f.n, f.slope, f.se) for f in fits])
    return rows, fits
end

function main(args)
    args = collect(String, args)
    prod_steps = (v = get(ENV, "CRITERION_PROD_STEPS", "")) == "" ? nothing : parse(Int, v)
    if (i = findfirst(==("--prod-steps"), args)) !== nothing
        i < length(args) || error("--prod-steps needs a number")
        prod_steps = parse(Int, args[i+1]); deleteat!(args, i:i+1)
    end
    length(args) >= 2 || error("usage: criterion.jl [--prod-steps N] <out dir> <run dir> [<run dir> ...]")
    outdir = args[1]; mkpath(outdir)
    names, Xs, Rs = String[], Any[], Any[]
    Pcache = Dict{String,Any}()
    for dir in args[2:end]
        R = window_run(read_run(dir), prod_steps)
        key = R.cfg.data * string(R.cfg.levels)
        P = nothing
        if all(c.knodes !== nothing for c in R.chains) || all(c.Q !== nothing for c in R.chains)
            P = get!(Pcache, key) do
                first(ML.setup(R.cfg; rng=MersenneTwister(R.cfg.seed)))
            end
        end
        X = criterion_run(R; P=P)
        name = basename(rstrip(dir, '/'))
        write_run(outdir, name, X)
        push!(names, name); push!(Xs, X); push!(Rs, R)
        c = X["cost"]
        @printf("%s: N=%d T=%d, %d steps; carriers met in production %d/%d, meeting step of the slowest carrier %s; contrasts %s; %.2f s/step (host %.0f %%)\n",
                name, c.N, c.T, c.steps, count(r -> r.met_prod, X["carriers"]), length(X["carriers"]),
                c.meet_step_carriers >= 0 ? string(c.meet_step_carriers) : "not met",
                isempty(X["contrasts"]) ? "none recorded (no knodes)" : @sprintf("%d of %d coefficients not met", sum(r.n_notmet for r in X["contrasts"]), sum(r.ncoef for r in X["contrasts"])),
                c.wall_per_step_s, 100 * c.host_share)
    end
    ladder(outdir, names, Xs, Rs)
end

const THIS_FILE = @__FILE__
if abspath(PROGRAM_FILE) == THIS_FILE
    main(ARGS)
end
