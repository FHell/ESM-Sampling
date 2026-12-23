# One or many ladder cases.
#   julia --project=. -t 4 ladder/scripts/run_ladder.jl [options] CASE...
# CASE = mode:rung:variant:size:arm   (mode mix or cool; arm as in MoveLadder.Sampler)
# options: --list FILE (cases, one per line), --wall S (mix: seconds per case), --sweeps N, --beta1 B (cool),
#          --seed K, --out DIR (default results/ladder). Cases run on the Julia threads, one thread per case.
include(joinpath(@__DIR__, "..", "src", "MoveLadder.jl"))
using .MoveLadder
using Printf
import TOML
const M = MoveLadder

function parse_args(args)
    o = Dict("wall" => "60", "sweeps" => "40000", "seed" => "1", "out" => "results/ladder", "beta1" => "")
    cases = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--list"
            append!(cases, filter(l -> !isempty(l) && !startswith(l, "#"), strip.(readlines(args[i+=1]))))
        elseif startswith(a, "--")
            o[a[3:end]] = args[i+=1]
        else
            push!(cases, a)
        end
        i += 1
    end
    return o, cases
end

clean(x::AbstractFloat) = isfinite(x) ? x : string(x)
clean(x::Dict) = Dict(k => clean(v) for (k, v) in x)
clean(x::AbstractVector) = [clean(v) for v in x]
clean(x) = x

function run_case(case, o)
    mode, rung, variant, size, arm = split(case, ':')
    wall = parse(Float64, o["wall"])
    seed = parse(Int, o["seed"])
    n = parse(Int, size)
    r = M.make_rung(String(rung), n, String(variant))
    tag = "$(mode)_$(rung)_$(variant)_$(size)_$(arm)"
    if mode == "mix"
        res = M.mix_run(r, String(arm); maxsweeps=parse(Int, o["sweeps"]), wall, seed)
        res["violation"] < 1e-8 || println("INVALID ", case, ": violation ", res["violation"])
        row = [case, res["sweeps"], res["seconds_per_sweep"], res["slot_evals_per_sweep"]]
        haskey(res, "cells") && println("cells ", case, " ", res["cells"])
        for ob in res["obs"]
            append!(row, [ob["tau"], ob["closed"], ob["rhat"], ob["efold"], ob["meet"]])
        end
    else
        beta1 = isempty(o["beta1"]) ? Dict("R1" => 1024.0, "R2" => 128.0, "R3" => 128.0, "R4" => 256.0, "R5" => 256.0)[rung] : parse(Float64, o["beta1"])
        eqarm = Dict("R1" => "tilt", "R2" => "tilt", "R3" => "traj16+tilt", "R4" => "nested", "R5" => variant == "slack" ? "smoother+gcell" : "smoother+gprice")[rung]
        res = M.cool_run(r, String(arm), eqarm; beta1, seed, wall, eqwall=min(wall, 40.0))
        tag *= "_b$(round(Int, beta1))"
        row = [case, beta1, res["eq_excess"], res["eq_early"], res["eq_late"], res["smin"], res["timed_out"], join(res["excess"], ";")]
    end
    res["mode"] = String(mode)
    mkpath(o["out"])
    open(io -> TOML.print(io, clean(res)), joinpath(o["out"], tag * ".toml"), "w")
    write(joinpath(o["out"], tag * ".csv"), join(row, ",") * "\n")
    return nothing
end

function main(args)
    o, cases = parse_args(args)
    # compile before timing anything
    for (rung, v, arms) in (("R1", "b10", ("smoother+addwin+tilt", "rpair")), ("R2", "slack", ("addwin+tilt",)),
                            ("R3", "binding", ("traj16+tilt",)), ("R4", "binding", ("addwin+tilt+nested",)))
        for a in arms
            M.mix_run(M.make_rung(rung, 16, v), a; maxsweeps=20, wall=5.0)
        end
    end
    next = Threads.Atomic{Int}(1)
    io = ReentrantLock()
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn while true
            i = Threads.atomic_add!(next, 1)
            i > length(cases) && break
            t = @elapsed try
                run_case(cases[i], o)
            catch err
                lock(io) do
                    println("FAILED ", cases[i], ": ", sprint(showerror, err, catch_backtrace())[1:min(end, 2000)])
                end
            end
            lock(io) do
                @printf("done %-40s %6.1f s\n", cases[i], t)
                flush(stdout)
            end
        end
    end
end

main(ARGS)
