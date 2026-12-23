# Campaign H31: how far-apart starts meet, and how long a chain remembers, against the number of nodes and time steps, at
# fixed weather and capacities. The moves of gpair_check.jl in the dispatch of a problem given by a config file (any N and
# step: `opmix_problem`, the reference capacities), 2 + 2 chains from the far starts of `make_starts!`, preemption-safe.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/ladder_real.jl CONFIG ARM MAXSWEEPS [MINUTES]
#
# Through hpc/run.sh (script mode): the run directory's config as CONFIG, which names `out`, `checkpoint`, `stop_file` and
# the cache. ARM, per sweep (T: time steps, U: long storage units with a gas unit at their node, N_g: nodes with gas):
#   S     the present moves: the fast families, :slevel and :slong (the control)
#   FG    fast families + :slevel, upair (T draws per unit of U), gpair with one draw per gas node and step (T·N_g)
#   FG1   as FG with one gpair draw per step (T)
#   FGKF  fast families + :slevel, upair and gpair with end kinds, and rupair with free followers and kinds
#
# State, history and sweep count are one atomic HDF5 file (`checkpoint`), written every `checkpoint_minutes`, at the end
# and when the stop file appears (then exit 75). A restarted run reads it and continues: the random generators are seeded
# from (seed, sweep), so the continuation equals the uninterrupted run up to round-off of the rebuilt residual cache.
# Outputs beside `out`: history.csv (per sweep and chain, small: collected into git), out (HDF5, per unit), timing.csv.
include(joinpath(@__DIR__, "gpair_check.jl"))

const LARMS = ("S", "FG", "FG1", "FGKF")
const HCOLS = ("Khyd", "Lhyd", "Kphs", "Lphs", "Kh2", "exph", "op", "gas_TWh", "dump_TWh", "shed_TWh")
const MOVES = ("fam", "upair", "rupair", "gpair")

"The per-chain history columns (C, length(HCOLS)) of state S (contrasts and levels in TWh, op in EUR)."
function history_row(V, L, K, sc)
    col(n) = sc[:, findfirst(==(n), SCNAMES)]
    return hcat(sys(K, V, "hydro"), sys(L, V, "hydro"), sys(K, V, "PHS"), sys(L, V, "PHS"), sys(K, V, "H2"),
                col("export_plus_halves_TWh"), col("op"), col("gas_TWh"), col("dump_MWh") ./ 1e6, col("shed_MWh") ./ 1e6)
end

sweep_rngs(seed, sweep, tag, n) = [MersenneTwister(UInt32[seed % UInt32, sweep % UInt32, tag % UInt32, i % UInt32]) for i in 1:n]

mutable struct History
    L::Vector{Matrix{Float32}}; K::Vector{Matrix{Float32}}; H::Vector{Matrix{Float64}}
    t::Vector{Vector{Float64}}; mismatch::Vector{Float64}
end
History() = History(Matrix{Float32}[], Matrix{Float32}[], Matrix{Float64}[], Vector{Float64}[], Float64[])
nsweeps(h::History) = length(h.H) - 1

stack3(x) = cat(x...; dims=3)

function write_history(f, V, h::History)
    f["hist/L"] = stack3(h.L); f["hist/K"] = stack3(h.K); f["hist/H"] = stack3(h.H)
    f["hist/t"] = reduce(hcat, h.t); f["hist/mismatch"] = h.mismatch
    f["hist/columns"] = collect(HCOLS); f["hist/moves"] = collect(MOVES)
    f["unit_column"] = V.obsq; f["unit_carrier"] = [V.scar[q] for q in V.obsq]; f["unit_node"] = [V.snode[q] for q in V.obsq]
    f["unit_E_TWh"] = [V.ks[1, q] * V.M.sh[q] / 1e6 for q in V.obsq]
end

function read_history(path)
    h = History()
    ML.HDF5.h5open(path, "r") do f
        L, K, H, t = read(f["hist/L"]), read(f["hist/K"]), read(f["hist/H"]), read(f["hist/t"])
        for s in axes(H, 3)
            push!(h.L, L[:, :, s]); push!(h.K, K[:, :, s]); push!(h.H, H[:, :, s]); push!(h.t, t[:, s])
        end
        append!(h.mismatch, read(f["hist/mismatch"]))
    end
    return h
end

function save_all(V, S, h::History, ck, out, meta)
    ML.atomic_write(ck; sync=true) do tmp
        ML.HDF5.h5open(tmp, "w") do f
            f["theta"] = Array(S.θ); f["omega"] = Array(S.ω); f["uc"] = Array(S.uc); f["e"] = Array(S.e); f["u"] = Array(S.u)
            f["counters/sweeps"] = nsweeps(h)
            for (k, v) in meta
                f["meta/$k"] = v
            end
            write_history(f, V, h)
        end
    end
    ML.atomic_write(out) do tmp
        ML.HDF5.h5open(tmp, "w") do f
            for (k, v) in meta
                f["meta/$k"] = v
            end
            write_history(f, V, h)
        end
    end
    dir = dirname(abspath(out))
    ML.atomic_write(joinpath(dir, "ladder.txt")) do tmp
        open(tmp, "w") do io
            for k in ("arm", "N", "T", "chains", "seed")
                println(io, k, " = ", meta[k] isa AbstractString ? repr(meta[k]) : meta[k])
            end
            println(io, "sweeps = ", nsweeps(h))
        end
    end
    ML.atomic_write(joinpath(dir, "history.csv")) do tmp
        open(tmp, "w") do io
            println(io, "sweep,chain,", join(HCOLS, ","))
            for (s, H) in enumerate(h.H), c in axes(H, 1)
                println(io, s - 1, ",", c, ",", join((@sprintf("%.8g", x) for x in @view H[c, :]), ","))
            end
        end
    end
    ML.atomic_write(joinpath(dir, "timing.csv")) do tmp
        open(tmp, "w") do io
            println(io, "sweep,", join(("t_" .* MOVES), ","), ",mismatch_EUR")
            for s in 2:length(h.t)
                println(io, s - 1, ",", join((@sprintf("%.3f", x) for x in h.t[s]), ","), ",", @sprintf("%.3g", h.mismatch[s]))
            end
        end
    end
end

function ladder_run(V, G_, arm, maxsw, minutes, ck, out, stopfile, every; seed)
    S = deepcopy(V.S); T = V.M.T; C = V.C; N = V.M.N
    meta = Dict{String,Any}("arm" => arm, "N" => N, "T" => T, "chains" => C, "seed" => seed)
    h = History()
    if isfile(ck)
        read_opmix_snapshot!(ck, S)
        ML.HDF5.h5open(ck, "r") do f
            for k in ("arm", "N", "T", "chains", "seed")
                read(f["meta/$k"]) == meta[k] || error("checkpoint $ck: $k = $(read(f["meta/$k"])), this run has $(meta[k])")
            end
        end
        h = read_history(ck)
        println("resume from $ck at sweep $(nsweeps(h))")
    else
        _, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(h.L, Float32.(L)); push!(h.K, Float32.(K)); push!(h.H, history_row(V, L, K, sc))
        push!(h.t, zeros(length(MOVES))); push!(h.mismatch, 0.0)
    end
    pl = V.pl(arm == "S" ? (DV.FAMILIES_FAST..., :slevel, :slong) : (DV.FAMILIES_FAST..., :slevel))
    ru_own = [DV.RUnit(u.q, u.n) for u in V.units]
    kinds = arm == "FGKF"
    ng = length(G_.GN.nodes)
    ndraw_g = arm == "FG1" ? 1 : ng
    t0 = time(); tsave = time()
    function report(sw)
        H = h.H[end]
        @printf("sw %5d | %s | t %s | mem %.1f GB\n", sw,
                join((@sprintf("%s %s", HCOLS[j], join((j == 7 ? @sprintf("%.5g", x) : @sprintf("%.3f", x) for x in H[:, j]), " ")) for j in (1, 3, 6, 7, 8, 9)), " | "),
                join((@sprintf("%.2f", x) for x in h.t[end]), " "), Sys.maxrss() / 2^30)
        flush(stdout)
    end
    report(nsweeps(h))
    while nsweeps(h) < maxsw
        sw = nsweeps(h) + 1
        t = zeros(length(MOVES))
        t1 = time()
        st = flat_of(V, S)
        g = DV.guard_zeros(C, length(pl.fams))
        drng = sweep_rngs(seed, sw, 0, 1)[1]
        st, g = DV.run_sweeps_g(st, g, pl.cp, pl.sp, pl.k, pl.dev, 1, drng, Val(pl.fams))
        DV.unflat!(S, st)
        t[1] = time() - t1
        mism = 0.0
        if arm != "S"
            r0, p0 = DV.cost_parts(V.M, S)
            r = copy(r0); dc = zeros(C)
            if kinds
                t1 = time()
                x = DV.rupair_sweep!(S.θ, S.u, S.e, S.ω, r, V.M, V.ks, V.kg, G_.G, G_.GN, ru_own, V.P.βv, sweep_rngs(seed, sw, 1, C);
                                     ndraw=T, follow=:own, kinds=true)
                t[2] = time() - t1; dc .+= x.dcost
                t1 = time()
                x = DV.rupair_sweep!(S.θ, S.u, S.e, S.ω, r, V.M, V.ks, V.kg, G_.G, G_.GN, G_.ru, V.P.βv, sweep_rngs(seed, sw, 2, C);
                                     ndraw=T, follow=:free, kinds=true)
                t[3] = time() - t1; dc .+= x.dcost
            else
                t1 = time()
                x = DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, sweep_rngs(seed, sw, 1, N); ndraw=T)
                t[2] = time() - t1; dc .+= x.dcost
            end
            t1 = time()
            x = DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G_.G, G_.GN, V.P.βv, sweep_rngs(seed, sw, 3, C); ndraw=ndraw_g, kinds)
            t[4] = time() - t1; dc .+= x.dcost
            rn, pn = DV.cost_parts(V.M, S)
            maximum(abs.(rn .- r)) < 1e-2 || error("sweep $sw: residual cache drifted by $(maximum(abs.(rn .- r))) MW")
            mism = maximum(abs.((pn.op .- p0.op) .- dc))
            mism < 1e-8 * maximum(abs.(p0.op)) + 1 || error("sweep $sw: cost bookkeeping off by $mism EUR")
        end
        _, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(h.L, Float32.(L)); push!(h.K, Float32.(K)); push!(h.H, history_row(V, L, K, sc)); push!(h.t, t); push!(h.mismatch, mism)
        report(sw)
        stop = !isempty(stopfile) && isfile(stopfile)
        over = minutes > 0 && time() - t0 > 60minutes
        if stop || over || sw == maxsw || time() - tsave > 60every
            save_all(V, S, h, ck, out, meta); tsave = time()
        end
        if stop
            rm(stopfile; force=true)
            println("stop file: state saved at sweep $sw")
            return 75
        end
        over && break
    end
    tm = [mean(x[i] for x in h.t[2:end]) for i in eachindex(MOVES)]
    println("done: $(nsweeps(h)) sweeps; mean seconds per sweep ", join(("$(MOVES[i]) $(round(tm[i]; digits=2))" for i in eachindex(MOVES)), ", "),
            "; max mismatch $(maximum(h.mismatch)) EUR; peak memory $(round(Sys.maxrss() / 2^30; digits=2)) GB")
    return 0
end

function ladder_main(args)
    length(args) >= 3 || error("usage: ladder_real.jl CONFIG ARM MAXSWEEPS [MINUTES]")
    cfg = ML.load_config(args[1])
    arm, maxsw = args[2], parse(Int, args[3])
    minutes = length(args) >= 4 ? parse(Float64, args[4]) : 0.0
    arm in LARMS || error("ARM $arm: one of $(LARMS)")
    isempty(cfg.cache_dir) && (cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"))
    out = cfg.out
    mkpath(dirname(abspath(out)))
    ck = isempty(cfg.checkpoint) ? replace(out, r"\.h5$" => "") * "_state.h5" : cfg.checkpoint
    V = upair_setup("far"; cfg)
    G_ = gpair_setup(V)
    d0 = [sys(observe_upair(V, V.S, DV.cost_parts(V.M, V.S)[2])[2], V, cr) for cr in ("hydro", "PHS")]
    println("ladder $arm: T = $(V.M.T), N = $(V.M.N), Δt = $(V.M.Δt) h, chains $(V.C), lines $(length(V.M.lb)), links $(length(V.M.kcap)), ",
            "gas nodes $(length(G_.GN.nodes)), upair units $(length(V.units)), rupair units $(length(G_.ru)), templates $(size(G_.G.Df, 2)); ",
            "start contrasts hydro $(round.(d0[1]; digits=2)) PHS $(round.(d0[2]; digits=3)); threads $(Threads.nthreads())")
    return ladder_run(V, G_, arm, maxsw, minutes, ck, out, cfg.stop_file, cfg.checkpoint_minutes; seed=cfg.seed)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(ladder_main(ARGS))
end
