# Partial out.h5 of a device replica run that stopped before its end (Slurm time limit): the records of the
# last snapshot, written in the layout of a finished run, so that scripts/replicas/criterion.jl reads them.
#
#   julia --project=. scripts/replicas/snapshot_out.jl <run dir> <out dir>
#
# <run dir> holds config.toml, snapshot.h5 (read only), run.log. Written to <out dir>:
#   out.h5        replicas/<c>/<record>, replicas/<c>/probe/<k> (= the snapshot's chains/<c>/trace, .../probe, read
#                 as in `read_records`), replicas/{carriers,feature_names,M,kappa_s,tilt,record_every,probe_slots},
#                 chains/<c>/{Q,start}, quantity_names, config/levels, calibration/beta, weather/transition,
#                 run/restarts, run/resumed_at_sweep. Not written: convergence/, device/, device_profile/
#                 (they come from the end of a run).
#   config.toml   the run's, with `out` = the new file and `nsamples` = the production steps recorded (a
#                 multiple of device_sweeps; criterion.jl takes the production length from the configuration).
#   partial.toml  original nsamples, recorded warm-up and production steps, the snapshot's `where`.
#   summary_device.toml  copied if the run dir has one.
# The Problem is built from the config only for the carrier and feature names, κ_s, the tilt and β
# (`ML.setup`, no device code).
using Random, Printf
import ESMSampling
const ML = ESMSampling
const H5 = ML.HDF5

function snapshot_out(rundir::AbstractString, outdir::AbstractString)
    snap = joinpath(rundir, "snapshot.h5")
    isfile(snap) || error("$rundir: no snapshot.h5")
    cfg0 = ML.load_config(joinpath(rundir, "config.toml"))
    spc, nwarm, nprod0 = cfg0.device_sweeps, cfg0.mlda_warmup, cfg0.nsamples
    mkpath(outdir)
    out = joinpath(outdir, "out.h5")
    # what the snapshot holds
    info = H5.h5open(snap, "r") do f
        (haskey(f, "driver") && read(f["driver"]) == "replicas") || error("$snap is not a replica snapshot")
        nch = Int(read(f["nchains"]))
        nrec = size(read(f["chains/1/trace/ktot"]), 2)
        (; it=Int(read(f["it"])), where_=String(read(f["where"])), phase=String(read(f["phase"])), restarts=Int(read(f["restarts"])), nch, nrec)
    end
    nwrec = nwarm ÷ spc
    prod_rec = max(nrec_prod(info.nrec, nwrec), 0)
    prod_steps = prod_rec * spc
    cfg = ML.load_config(joinpath(rundir, "config.toml"))
    # the Problem part (as replica_device_setup / run_replicas)
    P, sL, _ = ML.setup(cfg; rng=MersenneTwister(cfg.seed))
    P = ML.with_bias(P, false)
    sL = ML.evaluate!(P, sL)
    ctl = ML.ReplicaCtl(cfg, P)
    if cfg.tilt_functional == "resload_mean"
        kref = ML.knodes(P, sL.ℓ, sL.k)
        ctl.Φ = ML.TiltFunctional(P, kref; rng=MersenneTwister(cfg.seed + 5151), n=cfg.tilt_samples)
    end
    names = ML.monitor_names(P)
    isfile(out) && rm(out)
    H5.h5open(snap, "r") do s
        H5.h5open(out, "w") do f
            qrows = haskey(s, "chains/1/Q") ? size(s["chains/1/Q"], 1) : -1
            qrows == length(names) ? (f["quantity_names"] = names) :
                @warn "snapshot Q has $qrows rows, the current monitor_names $(length(names)): quantity_names not written (code changed since the run)"
            f["replicas/carriers"] = [ML.kcarrier(sp) for sp in P.E.kspecs]
            f["replicas/feature_names"] = ML.replica_feature_names(P)
            f["replicas/M"] = ctl.M
            f["replicas/kappa_s"] = ctl.κs
            f["replicas/tilt"] = ctl.Φ === nothing ? [ctl.λ, NaN, NaN] : [ctl.λ, ctl.Φ.μ, ctl.Φ.σ]
            for c in 1:info.nch
                g = "chains/$c"
                f["$g/start"] = read(s["$g/start"])
                if haskey(s, "$g/Q")
                    Q = read(s["$g/Q"])
                    f["$g/Q"] = Q
                end
                for k in keys(s["$g/trace"])
                    s["$g/trace/$k"] isa H5.Dataset && (f["replicas/$c/$k"] = read(s["$g/trace/$k"]))
                end
                haskey(s, "$g/probe") && for k in keys(s["$g/probe"])
                    s["$g/probe/$k"] isa H5.Dataset && (f["replicas/$c/probe/$k"] = read(s["$g/probe/$k"]))
                end
            end
            f["weather/transition"] = P.W.Ptr
            f["calibration/beta"] = [P.βk, P.βv]
            f["config/levels"] = read(s["config/levels"])
            f["run/restarts"] = info.restarts
            f["run/resumed_at_sweep"] = -1
            f["replicas/record_every"] = spc
            f["replicas/probe_slots"] = (ctl.probe_every > 0 ? 1 : 0)
        end
    end
    # config.toml and partial.toml
    d = ML.TOML.parsefile(joinpath(rundir, "config.toml"))
    d["out"] = out
    d["nsamples"] = prod_steps
    for k in ("checkpoint", "stop_file")
        haskey(d, k) && delete!(d, k)
    end
    open(joinpath(outdir, "config.toml"), "w") do io; ML.TOML.print(io, d); end
    open(joinpath(outdir, "partial.toml"), "w") do io
        ML.TOML.print(io, Dict("run_dir" => abspath(rundir), "snapshot_where" => info.where_, "snapshot_phase" => info.phase,
                               "snapshot_it" => info.it, "records" => info.nrec, "record_every" => spc,
                               "nsamples_original" => nprod0, "mlda_warmup" => nwarm,
                               "warmup_steps_recorded" => min(info.nrec, nwrec) * spc, "production_steps_recorded" => prod_steps,
                               "has_production" => prod_steps > 0))
    end
    sd = joinpath(rundir, "summary_device.toml")
    isfile(sd) && cp(sd, joinpath(outdir, "summary_device.toml"); force=true)
    @printf("%s: %s; %d records of %d (warm-up %d steps, production %d steps recorded of %d) -> %s\n", basename(rstrip(rundir, '/')),
            info.where_, info.nrec, (nwarm + nprod0) ÷ spc, min(info.nrec, nwrec) * spc, prod_steps, nprod0, out)
    prod_steps == 0 && println("  no production records: criterion.jl needs production steps")
    return out
end
nrec_prod(nrec, nwrec) = nrec - nwrec

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: snapshot_out.jl <run dir> <out dir>")
    snapshot_out(ARGS[1], ARGS[2])
end
