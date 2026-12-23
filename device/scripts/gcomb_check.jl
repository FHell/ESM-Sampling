# Combinations of node-to-node gas exchanges at equilibrium: upair + one exchange arm, everything else held, from one
# state; the autocorrelation times of the contrasts and of op, and the work of the exchange per sweep and step.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/gcomb_check.jl CONFIG ARM STATE MINUTES [MAXSWEEPS] [OUTDIR]
#   nice -n 19 julia --project=device -t 1 device/scripts/gcomb_check.jl table DIR...    (Sokal τ per run; biased low in short runs)
#   nice -n 19 julia --project=device -t 1 device/scripts/gcomb_check.jl lags DIR...     (length-independent; all DIRs: one state)
#
# STATE: a state file *.h5, or ctrl (the H23 snapshot, 40 nodes x 24 h). ARM: terms joined by "+":
#   G<n>   gpair, n uniform pairs per step
#   N<n>   near pairs (device/src/gnear.jl), n per step
#   C      every internal cell of the tree once per step (:gcell, global)
#   L      the same with local cells below the top 3 levels (halo 1), inside the scaling rule
#   M<n>   near pairs with the local operator (cell + 1 hop), inside the scaling rule
# and the suffix "@R": 8 random trees (seeds 1…8), one drawn per sweep for the terms N and C.
# Work: Σ over draws of the lines and nodes a draw visits, divided by N, per sweep, step and chain. For N terms also
# `local`: what the draws would visit with the cell + 1 hop operator of :gcell (the drawn cell's domain; cells across AC
# components: the whole components).
# Seeds: upair (1, sweep, 1), uniform pairs (1, sweep, 3), cells (1, sweep, 4), near pairs (1, sweep, 5); L as C, M as N.
# Output OUTDIR/<config>_<ARM>/: history.csv, summary.txt. GCOMB_SEED (environment): a replicate with other random numbers
# (directory suffix _s<seed>). GCOMB_NMAX (environment, `table`): each replicate cut to that many sweeps — τ estimates grow
# with the run length while n/τ is small, so arms are compared at equal length. STATE far with GCOMB_FULL=1: the far starts with the fast families + :slevel before upair in
# every sweep (the comparison with FG of campaign H31; same family seeds; directory suffix _far). `table` pools the replicates of a run (τ and n/τ from all their chains).
include(joinpath(@__DIR__, "gcell_check.jl"))

const TAUOBS = ("Khyd", "exph", "Kphs", "op")

function sokal(x)
    n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; t = 1.0
    for k in 1:n÷3
        t += 2 * sum(@view(y[1:n-k]) .* @view(y[1+k:n])) / n / v
        k >= 5t && break
    end
    return t
end

"Mean and τ (mean over chains) of each observable on the late sweeps; X[obs] is (chains, sweeps + 1)."
function tau_line(X)
    ns = size(X["Khyd"], 2) - 1
    late = max(min(ns ÷ 5, 1000), 50)+1:ns+1
    out = Dict{String,Any}("sweeps" => ns, "late" => length(late))
    for o in TAUOBS
        ts = [sokal(X[o][c, late]) for c in axes(X[o], 1)]
        out[o] = (mean=mean(X[o][:, late]), tau=mean(ts), chains=ts)
    end
    return out
end

function print_tau(io, label, out)
    @printf(io, "%-22s sweeps %5d |", label, out["sweeps"])
    for o in TAUOBS
        v = out[o]
        r = out["late"] / v.tau
        @printf(io, " %s %.5g tau %.1f%s (n/tau %.0f) |", o, v.mean, v.tau, r >= 30 ? "" : "*", r)
    end
    println(io)
end

function read_dir(d)
    lines = readlines(joinpath(d, "history.csv"))
    cols = split(lines[1], ",")
    rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    C = Int(maximum(r[2] for r in rows)); S = Int(maximum(r[1] for r in rows)) + 1
    col(n) = (j = findfirst(==(n), cols); X = zeros(C, S); for r in rows; X[Int(r[2]), Int(r[1])+1] = r[j]; end; X)
    nmax = parse(Int, get(ENV, "GCOMB_NMAX", "1000000000"))
    return Dict(o => col(o)[:, 1:min(S, nmax + 1)] for o in TAUOBS)
end

"Replicates (directories that differ by _s<seed>) pooled: τ averaged over all chains, late sweeps summed."
function table(dirs)
    groups = Dict{String,Vector{String}}()
    for d in dirs
        push!(get!(groups, replace(basename(rstrip(d, '/')), r"_s\d+$" => ""), String[]), d)
    end
    for k in sort(collect(keys(groups)))
        outs = [tau_line(read_dir(d)) for d in groups[k]]
        pooled = Dict{String,Any}("sweeps" => sum(o["sweeps"] for o in outs), "late" => sum(o["late"] for o in outs))
        for o in TAUOBS
            ts = reduce(vcat, [x[o].chains for x in outs])
            pooled[o] = (mean=mean(x[o].mean for x in outs), tau=mean(ts), chains=ts)
        end
        print_tau(stdout, k, pooled)
        for o in TAUOBS
            ts = pooled[o].chains
            @printf("      %-5s chains %s; standard error of the mean τ %.0f %%\n", o, join((@sprintf("%.0f", t) for t in ts), " "),
                    100 * std(ts) / sqrt(length(ts)) / mean(ts))
        end
        foreach(l -> startswith(l, "work") && println("    ", l), readlines(joinpath(groups[k][1], "summary.txt")))
        println("      sweeps per replicate: ", join((o["sweeps"] for o in outs), " "))
    end
end

# ---------------------------------------------------------------------------
# length-independent comparison of arms
# ---------------------------------------------------------------------------
# All runs of one table start from the same state and move the same coordinates, so chain c of every run samples the same
# conditional distribution: its variance σ²_c is taken pooled over all the runs given, and the autocorrelation of a run is
# ρ(k) = 1 − ⟨(x(t+k) − x(t))²⟩ / (2σ²_c), which needs no mean of the run and has no bias in the run's length. τ_K =
# 1 + 2 Σ_{k ≤ K} ρ(k) (a fixed window: the part of τ up to lag K, the same quantity for every run).

const SKIP = 100                      # sweeps left out at the start of every run

function lagtable(dirs; lags=(10, 30, 100), K=100)
    runs = Dict{String,Vector{Dict{String,Matrix{Float64}}}}()
    for d in dirs
        X = read_dir(d)
        size(X["Khyd"], 2) > SKIP + 2K || continue
        push!(get!(runs, replace(basename(rstrip(d, '/')), r"_s\d+$" => ""), []), X)
    end
    allruns = reduce(vcat, values(runs))
    C = size(allruns[1]["Khyd"], 1)
    mv = Dict(o => [begin
                        v = reduce(vcat, [X[o][c, SKIP+1:end] for X in allruns])
                        (mean(v), var(v))
                    end for c in 1:C] for o in TAUOBS)
    for o in TAUOBS
        dev = [abs(mean(mean(X[o][c, SKIP+1:end]) for X in rs) - mv[o][c][1]) / sqrt(mv[o][c][2]) for rs in values(runs) for c in 1:C]
        @printf("%-5s pooled sd per chain %s; arm means against the pooled mean, in sd: median %.2f, max %.2f\n", o,
                join((@sprintf("%.3g", sqrt(x[2])) for x in mv[o]), " "), median(dev), maximum(dev))
    end
    @printf("\n%-22s %6s |%s\n", "run", "sweeps", join((@sprintf(" %-34s", "$o: ρ(10) ρ(30) ρ(100)  τ_$K ± se") for o in TAUOBS)))
    for k in sort(collect(keys(runs)))
        rs = runs[k]
        @printf("%-22s %6d |", k, sum(size(X["Khyd"], 2) - 1 for X in rs))
        for o in TAUOBS
            ρ = Vector{Float64}[]                                   # per (run, chain), lags 1…K
            for X in rs, c in 1:C
                x = @view X[o][c, SKIP+1:end]
                n = length(x)
                push!(ρ, [1 - sum(abs2(x[t+l] - x[t]) for t in 1:n-l) / (n - l) / (2 * mv[o][c][2]) for l in 1:K])
            end
            m = mean(ρ)
            τs = [1 + 2sum(r) for r in ρ]
            @printf(" %5.2f %5.2f %5.2f %6.1f ± %-5.1f |", (m[l] for l in lags)..., mean(τs), std(τs) / sqrt(length(τs)))
        end
        println()
    end
end

function gcomb_run(V, G_, arm, S, minutes, maxsw, outdir; seed)
    T, C, N = V.M.T, V.C, V.M.N
    G, GN = G_.G, G_.GN
    sys_, levels = V.P.E.sys, V.P.E.parts[1:end-1]
    L = length(V.M.lb)
    terms = split(replace(arm, "@R" => ""), "+")
    random = endswith(arm, "@R")
    ea, ek = collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1))
    merges = random ? [DV.random_merges(MersenneTwister(k), N, ea, ek) for k in 1:8] : [DV.gas_merges(N, ea, ek, levels)]
    trees = [DV.gas_tree(G, sys_, levels; merges=m) for m in merges]                       # global operators
    visit(c) = c.nD + length(c.ring) + sum(length(d.lines) for d in c.doms; init=0)
    cellwork = [sum(visit, t.cells) for t in trees]
    laws = [DV.near_law(GN, m) for m in merges]
    ltrees = [DV.gas_tree(G, sys_, levels; d0=0, halo=1, merges=m) for m in merges]       # near pairs: all local
    ctrees = [DV.gas_tree(G, sys_, levels; d0=3, halo=1, merges=m) for m in merges]       # local cells
    loc = [[visit(c) for c in t.cells] for t in ltrees]
    lcellwork = [sum(visit, t.cells) for t in ctrees]
    H = Matrix{Float64}[]
    work = Dict{String,Float64}(); secs = Dict{String,Float64}()
    function record!()
        _, parts = DV.cost_parts(V.M, S)
        Lv, K, sc = observe_upair(V, S, parts)
        push!(H, history_row(V, Lv, K, sc))
    end
    function save(sw)
        ML.atomic_write(joinpath(outdir, "history.csv")) do tmp
            open(tmp, "w") do io
                println(io, "sweep,chain,", join(HCOLS, ","))
                for (s, x) in enumerate(H), c in axes(x, 1)
                    println(io, s - 1, ",", c, ",", join((@sprintf("%.10g", v) for v in @view x[c, :]), ","))
                end
            end
        end
        X = Dict(o => reduce(hcat, [x[:, findfirst(==(o), HCOLS)] for x in H]) for o in TAUOBS)
        ML.atomic_write(joinpath(outdir, "summary.txt")) do tmp
            open(tmp, "w") do io
                sw > 100 && print_tau(io, arm, tau_line(X))
                for k in sort(collect(keys(work)))
                    @printf(io, "work %-12s per sweep and step: %9.2f\n", k, work[k] / (max(sw - 1, 1) * T * C * N))
                end
                for k in sort(collect(keys(secs)))
                    @printf(io, "seconds %-9s per sweep: %.3f\n", k, secs[k] / max(sw - 1, 1))
                end
            end
        end
    end
    record!()
    full = get(ENV, "GCOMB_FULL", "0") == "1"
    pl = full ? V.pl((DV.FAMILIES_FAST..., :slevel)) : nothing
    t0 = time(); sw = 0
    while sw < maxsw && time() - t0 < 60minutes
        sw += 1
        k = random ? rand(sweep_rngs(seed, sw, 9, 1)[1], 1:8) : 1
        if full
            t1 = time()
            st, g = DV.run_sweeps_g(flat_of(V, S), DV.guard_zeros(C, length(pl.fams)), pl.cp, pl.sp, pl.k, pl.dev, 1,
                                    sweep_rngs(seed, sw, 0, 1)[1], Val(pl.fams))
            DV.unflat!(S, st)
            secs["fam"] = get(secs, "fam", 0.0) + time() - t1
        end
        r0, p0 = DV.cost_parts(V.M, S)
        r = copy(r0); dc = zeros(C)
        x = DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, sweep_rngs(seed, sw, 1, N); ndraw=T)
        dc .+= x.dcost
        for term in terms
            t1 = time()
            if term == "C"
                y = DV.gcell_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, trees[k], V.P.βv, sweep_rngs(seed, sw, 4, C))
                work["cells"] = get(work, "cells", 0.0) + cellwork[k] * T * C
            elseif term == "L"
                y = DV.gcell_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, ctrees[k], V.P.βv, sweep_rngs(seed, sw, 4, C))
                work["cells_local"] = get(work, "cells_local", 0.0) + lcellwork[k] * T * C
            elseif term[1] == 'M'
                n = parse(Int, term[2:end])
                y, wl = DV.gnear_local_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, laws[k], ltrees[k], V.P.βv,
                                              sweep_rngs(seed, sw, 5, C); ndraw=n, touched=loc[k])
                work["near_local"] = get(work, "near_local", 0.0) + wl
            elseif term[1] == 'G'
                n = parse(Int, term[2:end])
                y = DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, V.P.βv, sweep_rngs(seed, sw, 3, C); ndraw=n)
                work["uniform"] = get(work, "uniform", 0.0) + n * (N + L) * T * C
            elseif term[1] == 'N'
                n = parse(Int, term[2:end])
                y, wl = DV.gnear_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, laws[k], V.P.βv, sweep_rngs(seed, sw, 5, C);
                                        ndraw=n, touched=loc[k])
                work["near"] = get(work, "near", 0.0) + n * (N + L) * T * C
                work["near_local"] = get(work, "near_local", 0.0) + wl
            else
                error("term $term")
            end
            secs[String(term)] = get(secs, String(term), 0.0) + time() - t1
            dc .+= y.dcost
        end
        rn, pn = DV.cost_parts(V.M, S)
        maximum(abs.(rn .- r)) < 1e-2 || error("sweep $sw: residual cache drifted by $(maximum(abs.(rn .- r))) MW")
        mism = maximum(abs.((pn.op .- p0.op) .- dc))
        mism < 1e-8 * maximum(abs.(p0.op)) + 1 || error("sweep $sw: cost bookkeeping off by $mism EUR")
        record!()
        sw == 1 && (empty!(secs); empty!(work))            # the first sweep compiles: seconds and work from the second
        (sw % 200 == 0 || (full && sw % 10 == 0)) && (save(sw); println("sweep $sw, $(round((time() - t0) / 60; digits=1)) min"); flush(stdout))
    end
    save(sw)
    write_opmix_snapshot(joinpath(outdir, "state.h5"), S, Dict("sweeps" => sw))
    print(read(joinpath(outdir, "summary.txt"), String))
    println("done: $sw sweeps; peak memory $(round(Sys.maxrss() / 2^30; digits=2)) GB")
end

function gcomb_main(args)
    args[1] == "table" && return table(args[2:end])
    args[1] == "lags" && return lagtable(args[2:end])
    cfgfile, arm, start, minutes = args[1], args[2], args[3], parse(Float64, args[4])
    maxsw = length(args) >= 5 ? parse(Int, args[5]) : 100_000
    root = length(args) >= 6 ? args[6] : "results/gcomb"
    cfg = ML.load_config(cfgfile)
    cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
    V = start == "ctrl" ? upair_setup("ctrl") : upair_setup("far"; cfg)
    start in ("ctrl", "far") || (read_opmix_snapshot!(start, V.S) === nothing && error("no state $start"))
    G_ = gpair_setup(V)
    S = deepcopy(V.S)
    seed = parse(Int, get(ENV, "GCOMB_SEED", string(cfg.seed)))
    outdir = joinpath(root, "$(replace(basename(cfgfile), ".toml" => ""))_$arm" * (seed == cfg.seed ? "" : "_s$seed") * (start == "far" ? "_far" : ""))
    mkpath(outdir)
    println("gcomb $arm from $start: T = $(V.M.T), N = $(V.M.N), lines $(length(V.M.lb)); threads $(Threads.nthreads())")
    gcomb_run(V, G_, arm, S, minutes, maxsw, outdir; seed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    gcomb_main(ARGS)
end
