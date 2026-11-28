# Analysis of the operation-mixing runs of device/scripts/opmix_device.jl (ledger E34, campaign H15;
# docs/mixing_ladder.md). Root project, no Reactant (runs on CPU nodes and locally).
#
#   julia --project=. scripts/mixing/opmix_scales.jl run <run dir> [<run dir> ...]
#       per run, from its record (<run dir>/opmix/): summary_scales.csv, summary_scalars.csv,
#       summary_gaps.csv and the `analysis` table of summary_opmix.toml again (as the driver writes them at its end; for a
#       re-analysis, or for a run stopped before its end: its record so far);
#   julia --project=. scripts/mixing/opmix_scales.jl gaps <run dir> [<out dir>]
#       summary_gaps.csv alone (scale_lib.jl `write_gaps`: the gap between the two starts in 10 blocks
#       of the run, its e-folding), from the tier-B coefficients and the scalars of the record only (a
#       few hundred MB instead of the whole record), into <out dir> (default: the run directory; an
#       archived record is read, never written: give an out dir there);
#   julia --project=. scripts/mixing/opmix_scales.jl ladder <out dir> <run dir> [<run dir> ...]
#       across runs (their summary_opmix.toml and summary_scales.csv, e.g. collected into
#       campaigns/H15/runs/): the runs grouped into ladders, T (same N, capacities, families) and N
#       (same T, capacities, families); per ladder and scale key the slowest τ of the class against
#       T or N, the fitted exponent of log τ on log T (log N) with its standard error, in sweeps and
#       in device seconds (τ × device s/sweep); unresolved values are lower bounds and stay out of
#       the fit (counted). Keys: (field, time depth, space level) present in every run of the
#       ladder; per field the slowest resolved class; per field and time depth the slowest over the
#       space levels; per field and space kind (net, country c*, node n*) the slowest over the time
#       depths. Writes <out dir>/ladder.csv and <out dir>/ladder.toml.
using Statistics, Printf
include(joinpath(@__DIR__, "scale_lib.jl"))

"Rows of a CSV written by analyze_run as Dicts (strings; numbers parsed where they parse)."
function read_csv(path)
    lines = readlines(path)
    hdr = split(lines[1], ",")
    pv(x) = (v = tryparse(Float64, x); v === nothing ? (x == "true" ? true : x == "false" ? false : String(x)) : v)
    return [Dict{String,Any}(h => pv(v) for (h, v) in zip(hdr, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end

function run_mode(dirs)
    for d in dirs
        an = analyze_run(d; out=d)
        sp = joinpath(d, "summary_opmix.toml")
        if isfile(sp)
            s = SL_TOML.parsefile(sp)
            s["analysis"] = an
            open(io -> SL_TOML.print(io, s; sorted=true), sp, "w")
        else
            open(io -> SL_TOML.print(io, Dict("analysis" => an); sorted=true), sp, "w")
        end
        @printf("%s: %d sweeps, %d classes analysed\n", d, an["sweeps"], length(read_csv(joinpath(d, "summary_scales.csv"))))
    end
end

function gaps_mode(d, out=d)
    rdir = isfile(joinpath(d, "meta.h5")) ? d : joinpath(d, "opmix")
    R = read_record(rdir; parts=("sweep", "scalars", "bsweep", "coefB"))
    mkpath(out)
    g = write_gaps(R, joinpath(out, "summary_gaps.csv"))
    @printf("%s: %d tier-A and %d tier-B records; summary_gaps.csv in %s (block centres, tier B: %s)\n", d, length(R.sweep),
            length(R.bsweep), out, join(round.(Int, g["block_sweeps_tierB"]), " "))
end

"Slowest τ of a class row: (τ, unresolved) — the tier-B worst, unresolved when any of its coefficients is."
rowtau(r) = (Float64(r["tau_max"]), r["n_unresolved"] > 0 || !(r["tau_max"] isa Real) || !isfinite(r["tau_max"]))
spacekind(l) = l == "net" ? "net" : startswith(l, "c") ? "country" : "node"

function ladder_mode(out, dirs)
    runs = []
    for d in dirs
        isfile(joinpath(d, "summary_opmix.toml")) && isfile(joinpath(d, "summary_scales.csv")) || (println("skipped $d"); continue)
        s = SL_TOML.parsefile(joinpath(d, "summary_opmix.toml"))
        push!(runs, (; dir=d, T=Int(s["T"]), N=Int(s["N"]), cap=s["capacities"], fam=s["families"], sps=Float64(s["device_s_per_sweep"]),
                     sweeps=Int(s["sweeps"]), rows=read_csv(joinpath(d, "summary_scales.csv"))))
    end
    mkpath(out)
    csv = ["ladder,axis,key,x,tau_sweeps,unresolved,tau_device_s,slope,se,n_fit,n_unresolved"]
    summ = Dict{String,Any}()
    for axis in (:T, :N)
        other = axis == :T ? :N : :T
        groups = Dict{Any,Vector{Any}}()
        for r in runs
            push!(get!(groups, (getfield(r, other), r.cap, r.fam), Any[]), r)
        end
        for ((ov, cap, fam), rs) in groups
            length(unique(getfield.(rs, axis))) >= 2 || continue
            sort!(rs; by=r -> getfield(r, axis))
            lname = @sprintf("%s-ladder %s=%d %s %s", axis, other, ov, cap, fam)
            # keyed values per run: key => (τ, unresolved)
            function keyed(r)
                K = Dict{String,Tuple{Float64,Bool}}()
                upd!(k, τ, u) = (cur = get(K, k, nothing);
                                 (cur === nothing || (!u && (cur[2] || τ > cur[1])) || (u && cur[2] && τ > cur[1])) && (K[k] = (τ, u)))
                for row in r.rows
                    τ, u = rowtau(row)
                    f, td, sl = row["field"], Int(row["tdepth"]), row["slevel"]
                    K["$f|t$td|$sl"] = (τ, u)
                    upd!("$f|slowest", τ, u)
                    upd!("$f|t$td|any", τ, u)
                    upd!("$f|any|$(spacekind(sl))", τ, u)
                end
                return K
            end
            Ks = [keyed(r) for r in rs]
            common = intersect(Set.(keys.(Ks))...)
            res = Dict{String,Any}()
            for k in sort(collect(common))
                xs = Float64[getfield(r, axis) for r in rs]
                τs = [K[k][1] for K in Ks]; us = [K[k][2] for K in Ks]
                ok = .!us .& isfinite.(τs)
                fit = loglog_fit(xs[ok], τs[ok])
                for i in eachindex(rs)
                    push!(csv, join(Any[lname, axis, k, Int(xs[i]), fmtg(τs[i]), us[i], fmtg(τs[i] * rs[i].sps), fmtg(fit.slope), fmtg(fit.se),
                                        fit.n, count(us)], ","))
                end
                endswith(k, "|slowest") && (res[k] = Dict("x" => xs, "tau" => τs, "unresolved" => us, "slope" => fit.slope, "se" => fit.se,
                                                          "tau_device_s" => τs .* [r.sps for r in rs]))
            end
            summ[lname] = Dict("runs" => [r.dir for r in rs], "x" => [getfield(r, axis) for r in rs],
                               "device_s_per_sweep" => [r.sps for r in rs], "sweeps" => [r.sweeps for r in rs], "slowest" => res)
        end
    end
    open(io -> foreach(r -> println(io, r), csv), joinpath(out, "ladder.csv"), "w")
    open(io -> SL_TOML.print(io, summ; sorted=true), joinpath(out, "ladder.toml"), "w")
    for (ln, s) in sort(collect(summ); by=first)
        println(ln, ": x = ", s["x"], ", s/sweep ", [round(x; sigdigits=3) for x in s["device_s_per_sweep"]])
        for (k, v) in sort(collect(s["slowest"]); by=first)
            @printf("  %-28s τ %s  exponent %s ± %s\n", k, join((u ? ">" * fmtg(t) : fmtg(t) for (t, u) in zip(v["tau"], v["unresolved"])), " "),
                    fmtg(v["slope"]), fmtg(v["se"]))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = ARGS[1]
    mode == "run" ? run_mode(ARGS[2:end]) : mode == "ladder" ? ladder_mode(ARGS[2], ARGS[3:end]) :
        mode == "gaps" ? gaps_mode(ARGS[2:end]...) : error("mode $mode: run, gaps or ladder")
end
