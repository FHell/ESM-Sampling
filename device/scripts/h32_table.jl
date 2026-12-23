# The tables of campaign H32 (campaigns/H32/campaign.toml, where the estimators and rules are defined): exchange arms (held
# state): autocorrelation times from lag differences with pooled variances, per size, the checks that the starts are
# forgotten, ratios over the sizes; full sweeps: the drop of the cost and its parts at equal sweeps and at equal wall time,
# with and without the loop draws.
#
#   nice -n 19 julia --project=device -t 1 device/scripts/h32_table.jl RUN...
#
# RUN: run directories of ladder_real.jl (history.csv, ladder.txt, timing.csv). Needs no model code. Prints, writes nothing.
using Statistics, Printf, TOML
include(joinpath(@__DIR__, "lagtau.jl"))

const XARMS = ("G1", "G16", "GN", "LMG", "LMGH")
const DECIDE = ("Khyd", "expnet")                      # hydro contrast first, net export (lines and links) second
const MAIN = (DECIDE..., "exph", "Kphs", "op")          # exph is reported only
const CUTOBS = (ntuple(i -> "cut$i", 7)..., ntuple(i -> "bcut$i", 7)...)
const COSTS = ("op", "gas_TWh", "dump_TWh", "c_gen", "c_storage", "c_shed", "c_dump", "c_line", "c_link", "c_wall")
base(a) = replace(a, r"\+O$" => "")

function load(dir)
    meta = TOML.parsefile(joinpath(dir, "ladder.txt"))
    cols = String[]; rows = Vector{Float64}[]
    for (i, l) in enumerate(eachline(joinpath(dir, "history.csv")))
        i == 1 ? (cols = split(l, ",")) : push!(rows, parse.(Float64, split(l, ",")))
    end
    C = Int(maximum(r[2] for r in rows)); S = Int(maximum(r[1] for r in rows)) + 1
    X = Dict{String,Matrix{Float64}}()
    for o in unique((MAIN..., CUTOBS..., COSTS...))
        j = findfirst(==(o), cols); j === nothing && continue
        A = zeros(C, S); foreach(r -> A[Int(r[2]), Int(r[1])+1] = r[j], rows); X[o] = A
    end
    wall = zeros(S)                                     # seconds of the moves up to each sweep
    tf = joinpath(dir, "timing.csv")
    if isfile(tf)
        for l in Iterators.drop(eachline(tf), 1)
            v = parse.(Float64, split(l, ","))
            s = Int(v[1]) + 1
            s <= S && (wall[s] = sum(@view v[2:end-1]))
        end
    end
    return (arm=meta["arm"], N=meta["N"], T=meta["T"], seed=meta["seed"], start=(meta["start"], meta["start_sweep"]), X=X,
            wall=cumsum(wall))
end

# ---------------------------------------------------------------------------
# exchange arms
# ---------------------------------------------------------------------------

"""
One group (the exchange runs of one size: one distribution per chain). Everything cut to the shortest run; the first quarter
is the burn-in; σ²_c pooled over all runs of the group on the rest. Per observable and arm: the lines at the common window Kc
and at the group's own, and the start check (lagtau.jl) with the own window's τ against the chain means of the whole group
(weighted by the runs' errors).
"""
function group(runs, Kc)
    n = minimum(size(r.X["Khyd"], 2) for r in runs)
    late = n÷4+1:n
    Kown = max(100, length(late) ÷ 20)
    out = Dict{String,Any}()
    for o in (MAIN..., CUTOBS...)
        all(r -> haskey(r.X, o), runs) || continue
        v = lag_var([r.X[o][:, late] for r in runs])
        all(>(1e-12), v) || continue
        arms = Dict{String,Any}()
        for a in unique(r.arm for r in runs)
            rs = sort([r for r in runs if r.arm == a]; by=r -> r.seed)
            xs = [r.X[o][:, late] for r in rs]
            com = lag_line(xs, v; Kl=max(100, min(Kc, Kown)))
            own = lag_line(xs, v; Kl=Kown)
            com === nothing || (arms[a] = (; com, own, xs, seeds=[r.seed for r in rs]))
        end
        # reference mean per chain: runs weighted by 1/τ (their lengths are equal)
        ref = [sum(mean(x[c, :]) / max(l.own.long.τ, 1) for l in values(arms) for x in l.xs) /
               sum(1 / max(l.own.long.τ, 1) for l in values(arms) for x in l.xs) for c in eachindex(v)]
        for (a, l) in arms
            s = start_check(l.xs, v, l.own.long.τ, ref)
            arms[a] = (; l..., check=s, flag=start_flag(s))
        end
        out[o] = (; arms, sd=sqrt.(v))
    end
    return out, (n - 1, n ÷ 4, length(late), Kown)
end

fmtw(w) = @sprintf("%7.1f ± %-5.1f%-2s ρ %5.2f", w.τ, w.se, lag_flag(w), w.ρ)
armorder(a) = (findfirst(==(base(a)), XARMS), a)

function print_group(key, res, info)
    sweeps, burn, late, Kown = info
    @printf("\n== N = %d, T = %d, exchange arms from %s (sweep %d): %d sweeps (common), burn-in %d, %d used, K = 100 / %d\n",
            key[1], key[2], key[3][1], key[3][2], sweeps, burn, late, Kown)
    println("   flags: L lower bound (ρ(K) not decayed), E error above a quarter; start: S chain means spread beyond their errors,",
            " D first and last fifth differ. A START FLAG MEANS NO τ FOR THAT LINE.")
    for o in MAIN
        haskey(res, o) || continue
        println("-- $o", o == "exph" ? " (reported only)" : "", " (pooled sd per chain ", join((@sprintf("%.3g", s) for s in res[o].sd), " "), ")")
        @printf("   %-7s %-33s %-33s %-26s %-22s %s\n", "arm", "τ_100", "τ_K (own K)", "tail fit: τ ± se, τ_e", "start: spread, fifth", "replicates τ_K")
        for a in sort(collect(keys(res[o].arms)); by=armorder)
            x = res[o].arms[a]; f = x.own.fit
            @printf("   %-7s %s  %s  %-26s %5.2f %6.2f %-9s %s\n", a, fmtw(x.own.short), fmtw(x.own.long),
                    f === nothing ? "-" : @sprintf("%.1f ± %.1f, %.0f (to %d)", f.τ, f.se, f.τe, f.K2), x.check.spread, x.check.fifth,
                    isempty(x.flag) ? "ok" : "NO τ " * x.flag, join((@sprintf("%.1f", t) for t in x.own.long.reps), " "))
        end
    end
    println("-- cut observables (net exchange between the halves of a cell, half-year contrast): pooled sd, τ_100 / τ_K, flags")
    arms = sort(collect(keys(res["Khyd"].arms)); by=armorder)
    @printf("   %-6s %10s |%s\n", "cut", "sd TWh", join((@sprintf(" %-18s", a) for a in arms)))
    for o in CUTOBS
        haskey(res, o) || continue
        @printf("   %-6s %10.3g |", o, mean(res[o].sd))
        for a in arms
            x = res[o].arms[a]
            @printf(" %6.1f/%6.1f%-4s ", x.own.short.τ, x.own.long.τ, lag_flag(x.own.long) * x.flag)
        end
        println()
    end
end

"Flags of two lines at one window."
both(h, l, hf, lf) = join(unique(collect(lag_flag(h) * lag_flag(l) * hf * lf)))

function ratios(bysize, Kc)
    println("\n== ratios over the sizes (T = 365), common window K = $Kc; flags of either size (S, D: no τ, the ratio does not count)")
    @printf("%-7s %-7s | %-18s %-18s %-18s | %-18s %-18s %-18s\n", "obs", "arm", "τ_100 76/40", "256/76", "256/40", "τ_Kc 76/40", "256/76", "256/40")
    arms = sort(unique(a for r in values(bysize) if haskey(r, "Khyd") for a in keys(r["Khyd"].arms)); by=armorder)
    for o in MAIN, a in arms
        cells = String[]
        for pick in (x -> x.com.short, x -> x.com.long), (hi, lo) in ((76, 40), (256, 76), (256, 40))
            if all(N -> haskey(bysize, N) && haskey(bysize[N], o) && haskey(bysize[N][o].arms, a), (hi, lo))
                x, y = bysize[hi][o].arms[a], bysize[lo][o].arms[a]
                h, l = pick(x), pick(y)
                r = h.τ / l.τ
                push!(cells, @sprintf("%5.2f ± %.2f %s", r, abs(r) * hypot(h.se / h.τ, l.se / l.τ), both(h, l, x.flag, y.flag)))
            else
                push!(cells, "-")
            end
        end
        @printf("%-7s %-7s | %-18s %-18s %-18s | %-18s %-18s %-18s\n", o, a, cells...)
    end
    println("\n== an arm over GN+O at the same size (common window)")
    for o in DECIDE, a in ("LMG+O", "LMGH+O"), N in sort(collect(keys(bysize)))
        haskey(bysize[N], o) && all(b -> haskey(bysize[N][o].arms, b), (a, "GN+O")) || continue
        x, y = bysize[N][o].arms[a], bysize[N][o].arms["GN+O"]
        r = x.com.long.τ / y.com.long.τ
        @printf("%-7s %-7s N = %3d: %5.2f ± %.2f %s\n", o, a, N, r, abs(r) * hypot(x.com.long.se / x.com.long.τ, y.com.long.se / y.com.long.τ),
                both(x.com.long, y.com.long, x.flag, y.flag))
    end
end

# ---------------------------------------------------------------------------
# full sweeps
# ---------------------------------------------------------------------------

"Mean over the sweeps s−w+1…s of every chain (history column: sweep + 1)."
window(X, s, w) = vec(mean(@view X[:, max(2, s - w + 2):s+1]; dims=2))

"The last sweep of a run whose wall time is at most t."
sweep_at(r, t) = clamp(searchsortedlast(r.wall, t + 1e-6) - 1, 1, length(r.wall) - 1)

function full_sweeps(runs)
    for key in sort(unique((r.N, r.T, r.start[1]) for r in runs))
        rs = sort([r for r in runs if (r.N, r.T, r.start[1]) == key]; by=r -> r.arm)
        @printf("\n== full sweeps, N = %d, T = %d, from %s\n", key...)
        println("   the drop of each cost from sweep 0 to the mean of the 50 sweeps up to s (4-chain mean, then ± sd of the chains); op and",
                " parts in MEUR, gas and dump in TWh")
        for r in rs
            S = size(r.X["op"], 2) - 1
            @printf("   %-6s %4d sweeps, %.1f s/sweep\n", r.arm, S, r.wall[end] / max(S, 1))
            for o in COSTS
                haskey(r.X, o) || continue
                u = startswith(o, "c_") || o == "op" ? 1e6 : 1.0
                print("      ", rpad(o, 10))
                for s in unique(filter(<=(S), [100, 200, 300, 400, 500, S]))
                    d = (window(r.X[o], s, 50) .- r.X[o][:, 1]) ./ u
                    @printf(" s=%-4d %9.3f ± %-7.3f", s, mean(d), std(d))
                end
                println()
            end
        end
        for r in rs
            endswith(r.arm, "+O") || continue
            j = findfirst(q -> q.arm == base(r.arm), rs); j === nothing && continue
            q = rs[j]
            n = min(size(r.X["op"], 2), size(q.X["op"], 2)) - 1
            println("   -- $(r.arm) minus $(q.arm), chain by chain (mean ± standard error over the chains); helps: mean < 0, |mean| > 2 se and > 1 MEUR")
            for o in ("op", "gas_TWh", "dump_TWh")
                u = o == "op" ? 1e6 : 1.0
                drop(x, s) = (window(x.X[o], s, 50) .- x.X[o][:, 1]) ./ u
                t = min(q.wall[end], r.wall[end])                    # the wall time both reached
                for (what, sr, sq) in (("equal sweeps", n, n), ("equal wall time", sweep_at(r, t), sweep_at(q, t)))
                    d = drop(r, sr) .- drop(q, sq)
                    m, se = mean(d), std(d) / sqrt(length(d))
                    @printf("      %-9s %-16s (sweep %d against %d): %9.3f ± %-8.3f %s\n", o, what, sr, sq, m, se,
                            o == "op" ? (m < 0 && abs(m) > 2se && abs(m) > 1 ? "HELPS" : abs(m) > 2se && m > 0 ? "hurts" : "not shown") : "")
                end
            end
        end
    end
end

function main(dirs)
    runs = load.(dirs)
    ex = [r for r in runs if base(r.arm) in XARMS]
    full = [r for r in runs if !(base(r.arm) in XARMS)]
    if !isempty(ex)
        ks = sort(unique((r.N, r.T, r.start) for r in ex))
        # the common long window: that of the shortest group
        Kc = max(100, minimum((m = minimum(size(r.X["Khyd"], 2) for r in ex if (r.N, r.T, r.start) == k); (m - m ÷ 4) ÷ 20) for k in ks))
        res = Dict{Any,Any}()
        for k in ks
            res[k], info = group([r for r in ex if (r.N, r.T, r.start) == k], Kc)
            print_group(k, res[k], info)
        end
        if length(unique(first.(ks))) == length(ks)
            ratios(Dict(k[1] => res[k] for k in ks if k[2] == 365), Kc)
        else
            println("\nno ratios: more than one start state per size")
        end
    end
    isempty(full) || full_sweeps(full)
end

isempty(ARGS) ? println("usage: h32_table.jl RUN... (see the header)") : main(ARGS)
