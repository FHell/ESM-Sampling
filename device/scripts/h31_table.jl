# The table of campaign H31 (campaigns/H31/campaign.toml, where the estimators are defined): meeting and arrival times and
# autocorrelation times of every (size, arm), and their ratios to 40 nodes x 24 h.
#
#   nice -n 19 julia --project=device -t 1 device/scripts/h31_table.jl RUN...
#
# RUN: a run directory with history.csv and ladder.txt (ladder_real.jl; the campaign's collected runs/*), or
# `ARM:N:T:file.h5[,continuation.h5...]` for the histories of gpair_check.jl / upair_check.jl.
# Prints the tables and writes nothing. The last table is an addition (campaign H32, move_ladder.md §13: Sokal's τ grows with
# the run length); the estimator of campaigns/H31/campaign.toml is the table before it, unchanged.
using ESMSampling, Statistics, Printf, TOML
include(joinpath(@__DIR__, "lagtau.jl"))
const H5 = ESMSampling.HDF5

const OBS = ("Khyd", "Kphs", "exph", "op", "dump", "gas")
const CONTRASTS = ("Khyd", "Kphs")                 # meeting of the two start groups
const ARRIVE = ("Khyd", "Kphs", "op", "dump", "gas")
const REL = Dict("op" => 0.01, "dump" => 0.05, "gas" => 0.005)     # arrival tolerance, relative to the reference
const XC = 0.05                                    # contrasts: fraction of the initial gap (meeting and arrival)
const HALF = 4                                     # smoothing: running mean over s−4…s+4
const HOLD = 50                                    # a time needs the tolerance to hold for this many following sweeps

"(arm, N, T, X): X[name] is a (chains, sweeps + 1) matrix."
function load(spec)
    if isdir(spec)
        meta = TOML.parsefile(joinpath(spec, "ladder.txt"))
        lines = readlines(joinpath(spec, "history.csv"))
        cols = split(lines[1], ",")
        rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
        C = Int(maximum(r[2] for r in rows)); S = Int(maximum(r[1] for r in rows)) + 1
        col(n) = (j = findfirst(==(n), cols); X = zeros(C, S); for r in rows; X[Int(r[2]), Int(r[1])+1] = r[j]; end; X)
        X = Dict("Khyd" => col("Khyd"), "Kphs" => col("Kphs"), "exph" => col("exph"), "op" => col("op"),
                 "dump" => col("dump_TWh"), "gas" => col("gas_TWh"))
        return (arm=meta["arm"], N=meta["N"], T=meta["T"], X=X)
    end
    arm, N, T, files = split(spec, ":")
    X = Dict{String,Matrix{Float64}}()
    for (i, f) in enumerate(split(files, ","))
        H5.h5open(String(f), "r") do h
            K, sc, names, car = read(h["K"]), read(h["scalars"]), read(h["scalar_names"]), read(h["unit_carrier"])
            agg(c) = dropdims(sum(K[:, car .== c, :]; dims=2); dims=2)
            col(n) = sc[:, findfirst(==(n), names), :]
            Y = Dict("Khyd" => agg("hydro"), "Kphs" => agg("PHS"), "exph" => col("export_plus_halves_TWh"), "op" => col("op"),
                     "dump" => col("dump_MWh") ./ 1e6, "gas" => col("gas_TWh"))
            for (k, v) in Y
                X[k] = i == 1 ? Matrix{Float64}(v) : hcat(X[k], v[:, 2:end])
            end
        end
    end
    return (arm=String(arm), N=parse(Int, N), T=parse(Int, T), X=X)
end

smooth(x) = [mean(@view x[max(1, i - HALF):min(end, i + HALF)]) for i in eachindex(x)]

"First sweep s ≥ 1 from which |d| ≤ tol holds for the HOLD following sweeps; nothing otherwise."
function holds(d, tol)
    run = 0
    for s in 1:length(d)-1                       # d[s+1] is sweep s
        run = abs(d[s+1]) <= tol ? run + 1 : 0
        run > HOLD && return s - HOLD
    end
    return nothing
end

"Meeting of the start groups (chains a against chains b), normalised by the initial gap; also the rms gap over the second half."
function meeting(x, a, b, tol=XC)
    d = vec(mean(x[a, :]; dims=1) .- mean(x[b, :]; dims=1))
    d ./= d[1]
    return holds(smooth(d), tol), sqrt(mean(abs2, @view d[end÷2:end]))
end

function sokal_tau(x)
    n = length(x); y = x .- mean(x); v = sum(abs2, y) / n
    v > 0 || return NaN
    t = 1.0
    for k in 1:n-1
        t += 2 * sum(@view(y[1:n-k]) .* @view(y[1+k:n])) / n / v
        k >= 5t && break
    end
    return t
end

"Mean over chains of τ on the second half; (τ, resolved)."
function tau(x)
    late = size(x, 2)÷2+1:size(x, 2)
    t = mean(sokal_tau(x[c, late]) for c in axes(x, 1))
    return t, length(late) / t >= 20
end

tail(x, frac) = x[max(1, end - round(Int, frac * length(x)) + 1):end]

function main(specs)
    runs = map(load, specs)
    sizes = sort(unique((r.N, r.T) for r in runs))
    res = Dict{Tuple{Int,Int,String},Dict{String,Any}}()
    for (N, T) in sizes
        rs = [r for r in runs if (r.N, r.T) == (N, T)]
        best = rs[argmin([mean(tail(vec(mean(r.X["op"]; dims=1)), 0.2)) for r in rs])]
        ref = Dict{String,Float64}(); drift = Dict{String,Float64}(); tol = Dict{String,Float64}()
        for o in ARRIVE
            m = vec(mean(best.X[o]; dims=1))
            ref[o] = mean(tail(m, 0.2))
            k = max(1, round(Int, 0.1 * length(m)))
            gap = abs(mean(best.X[o][1:end÷2, 1]) - mean(best.X[o][end÷2+1:end, 1]))
            tol[o] = o in CONTRASTS ? XC * gap : REL[o] * abs(ref[o])
            drift[o] = abs(mean(m[end-k+1:end]) - mean(m[end-2k+1:end-k])) / tol[o]
        end
        @printf("\n== N = %d, T = %d: reference from arm %s (%d sweeps): %s; its drift between the last two tenths / tolerance: %s\n", N, T,
                best.arm, size(best.X["op"], 2) - 1, join((@sprintf("%s %.6g ± %.3g", o, ref[o], tol[o]) for o in ARRIVE), ", "),
                join((@sprintf("%s %.2f", o, drift[o]) for o in ARRIVE), ", "))
        for r in rs
            C, S = size(r.X["op"]); h = C ÷ 2
            out = Dict{String,Any}("sweeps" => S - 1)
            for o in CONTRASTS
                out["meet_$o"], out["rms_$o"] = meeting(r.X[o], 1:h, h+1:C)
                out["wide_$o"] = meeting(r.X[o], 1:h, h+1:C, 2XC)[1]
                out["tight_$o"] = meeting(r.X[o], 1:h, h+1:C, 0.6XC)[1]
                # spread: the meeting time of each pair (one chain of each start)
                out["pairs_$o"] = [meeting(r.X[o], [i], [h + i], 2XC)[1] for i in 1:h]
            end
            for o in ("op", "gas", "dump")
                out["drift_$o"] = trend_sd(tail(vec(mean(r.X[o]; dims=1)), 0.25))
            end
            for o in ARRIVE
                out["arr_$o"] = holds(smooth(vec(mean(r.X[o]; dims=1))) .- ref[o], tol[o])
            end
            for o in ("Khyd", "Kphs", "exph", "op")
                out["tau_$o"] = tau(r.X[o])
            end
            res[(N, T, r.arm)] = out
        end
    end
    f(t) = t === nothing ? "-" : string(t)
    println("\nmeeting time of the two start groups, sweeps (\"-\": not met); at x = 0.05; wide: x = 0.1, tight: x = 0.03; pairs: one chain of each start, x = 0.1; rms: normalised gap, second half")
    @printf("%-5s %5s %-5s %6s | %6s %6s %6s %9s %6s | %6s %6s %6s %9s %6s | %s\n", "N", "T", "arm", "sweeps",
            "Khyd", "wide", "tight", "pairs", "rms", "Kphs", "wide", "tight", "pairs", "rms",
            "drift over the last quarter, sd (! above 1: not level): op gas dump")
    keys_ = sort(collect(keys(res)); by=k -> (k[3], k[1], k[2]))
    for k in keys_
        o = res[k]
        @printf("%-5d %5d %-5s %6d | %6s %6s %6s %9s %6.3f | %6s %6s %6s %9s %6.3f |", k..., o["sweeps"],
                f(o["meet_Khyd"]), f(o["wide_Khyd"]), f(o["tight_Khyd"]), join(f.(o["pairs_Khyd"]), "/"), o["rms_Khyd"],
                f(o["meet_Kphs"]), f(o["wide_Kphs"]), f(o["tight_Kphs"]), join(f.(o["pairs_Kphs"]), "/"), o["rms_Kphs"])
        for q in ("op", "gas", "dump")
            d = o["drift_$q"]
            @printf(" %6.2f%s", d, abs(d) > 1 ? "!" : " ")
        end
        println()
    end
    println("\narrival time at the reference, sweeps (4-chain mean; \"-\": not arrived)")
    @printf("%-5s %5s %-5s | %6s %6s %6s %6s %6s\n", "N", "T", "arm", ARRIVE...)
    for k in keys_
        @printf("%-5d %5d %-5s | %6s %6s %6s %6s %6s\n", k..., (f(res[k]["arr_$o"]) for o in ARRIVE)...)
    end
    println("\nautocorrelation time, sweeps (second half, mean of chains; \"*\": not resolved, n/tau < 20)")
    @printf("%-5s %5s %-5s | %8s %8s %8s %8s\n", "N", "T", "arm", "Khyd", "Kphs", "exph", "op")
    st((t, ok)) = @sprintf("%.1f%s", t, ok ? "" : "*")
    for k in keys_
        @printf("%-5d %5d %-5s | %8s %8s %8s %8s\n", k..., (st(res[k]["tau_$o"]) for o in ("Khyd", "Kphs", "exph", "op"))...)
    end
    println("\nratios to N = 40, T = 365 of the same arm (\">r\": not met, the run's length over the base time; \"?\": no base time)")
    base = (40, 365)
    @printf("%-5s %5s %-5s | %9s %9s %9s %9s | %9s %9s\n", "N", "T", "arm", "meet Khyd", "meet Kphs", "arr op", "arr dump", "tau Khyd", "tau exph")
    for k in keys_
        (k[1], k[2]) == base && continue
        haskey(res, (base..., k[3])) || continue
        b, o = res[(base..., k[3])], res[k]
        ratio(key) = b[key] === nothing ? "?" : o[key] === nothing ? @sprintf(">%.1f", (o["sweeps"] - HOLD) / b[key]) :
                     @sprintf("%.2f", o[key] / b[key])
        rt(key) = (o[key][2] && b[key][2]) ? @sprintf("%.2f", o[key][1] / b[key][1]) : "n.r."
        @printf("%-5d %5d %-5s | %9s %9s %9s %9s | %9s %9s\n", k..., ratio("meet_Khyd"), ratio("meet_Kphs"), ratio("arr_op"), ratio("arr_dump"),
                rt("tau_Khyd"), rt("tau_exph"))
    end
end

const LAGOBS = ("Khyd", "Kphs", "exph", "op")
const POOLARMS = ("FG", "FG1", "FGKF")

"""
The pooled lag estimate (lagtau.jl) on the late halves: per size, σ²_c pooled over the lines of FG, FG1, FGKF; every line cut
to the same number of late sweeps (that of the shortest of the pool). FC lines (H32) use the same variances.
"""
function lag_table(specs)
    runs = map(load, specs)
    println("\npooled lag estimate, τ_K = 1 + 2 Σ ρ(k ≤ K) on the late halves, variance per chain pooled over FG, FG1, FGKF of the size",
            " (L: lower bound, E: standard error above a quarter; lines must have met)")
    println("exph start check (lagtau.jl; chains against their common mean): S their spread is beyond the errors from τ_K, D first and",
            " last fifth of the late half differ; either: the τ of exph is not one")
    @printf("%-5s %5s %-5s %6s %5s |%s | %s\n", "N", "T", "arm", "late", "K",
            join((@sprintf(" %-36s", "$o: τ_100, τ_K (ρ(K))") for o in LAGOBS)), "exph: spread fifth flag")
    for (N, T) in sort(unique((r.N, r.T) for r in runs))
        rs = [r for r in runs if (r.N, r.T) == (N, T)]
        pool = [r for r in rs if r.arm in POOLARMS]
        isempty(pool) && continue
        n = minimum(size(r.X["Khyd"], 2) for r in pool) ÷ 2
        late(x) = x[:, size(x, 2)-min(n, size(x, 2))+1:end]
        for r in sort([r for r in rs if r.arm in (POOLARMS..., "FC")]; by=r -> r.arm)
            m = min(n, size(r.X["Khyd"], 2) ÷ 2)
            K = max(100, m ÷ 20)
            @printf("%-5d %5d %-5s %6d %5d |", N, T, r.arm, m, K)
            for o in LAGOBS
                v = lag_var([late(p.X[o]) for p in pool])
                l = lag_line([r.X[o][:, end-m+1:end]], v; Kl=K)
                @printf(" %-36s", l === nothing ? "too short" :
                        @sprintf("%.1f±%.1f%s, %.1f±%.1f%s (%.2f)", l.short.τ, l.short.se, lag_flag(l.short), l.long.τ, l.long.se,
                                 lag_flag(l.long), l.long.ρ))
            end
            v = lag_var([late(p.X["exph"]) for p in pool])
            x = r.X["exph"][:, end-m+1:end]
            l = lag_line([x], v; Kl=K)
            if l !== nothing
                ref = fill(mean(x), size(x, 1))
                c = start_check([x], v, l.long.τ, ref)
                @printf(" | %5.2f %6.2f %s", c.spread, c.fifth, start_flag(c))
            end
            println()
        end
    end
end

isempty(ARGS) ? println("usage: h31_table.jl RUN... (see the header)") : (main(ARGS); lag_table(ARGS))
