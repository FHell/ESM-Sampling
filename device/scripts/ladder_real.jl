# Campaign H31: how far-apart starts meet, and how long a chain remembers, against the number of nodes and time steps, at
# fixed weather and capacities (also campaign H32: the gas exchanges at equilibrium). The moves of gpair_check.jl in the
# dispatch of a problem given by a config file (any N and step: `opmix_problem`, the reference capacities), 2 + 2 chains from
# the far starts of `make_starts!` or from a state file, preemption-safe.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/ladder_real.jl CONFIG ARM MAXSWEEPS [MINUTES] [start=FILE] [seed=S]
#
# Through hpc/run.sh (script mode): the run directory's config as CONFIG, which names `out`, `checkpoint`, `stop_file` and
# the cache. ARM, per sweep (T: time steps, U: long storage units with a gas unit at their node, N_g: nodes with gas):
#   S     the present moves: the fast families, :slevel and :slong (the control)
#   FG    fast families + :slevel, upair (T draws per unit of U), gpair with one draw per gas node and step (T·N_g)
#   FG1   as FG with one gpair draw per step (T)
#   FGKF  fast families + :slevel, upair and gpair with end kinds, and rupair with free followers and kinds
#   FC    fast families + :slevel, upair, then the combination inside the scaling rule (move_ladder.md §13): local tilt
#         cells, N near pairs per step with the local operator (N: nodes), 4 gpair draws per step
# Exchange arms (no families, everything else held; they need start=): upair, then
#   G1, G16, GN   1, 16 or N gpair draws per step
#   LMG           the combination of FC
#   LMGH          as LMG with a halo that grows with the cell (half the cell's extent in line hops, `grown_halo`)
# Suffix "+O" (every arm): after that, every loop flow over the DC links once per step (device/src/gloop.jl), in the full
# cycle basis of the link graph. It moves every link on a cycle, so the +O exchange arms hold other coordinates than the
# arms without it (FG and the others may also begin from a state, start=).
# History also holds expnet (the half-year contrast of the net export of the export side over lines and links, TWh; exph
# counts the lines only) and the parts of op (EUR): c_gen (units), c_storage, c_shed, c_dump, c_line (line overload),
# c_link (link limits), c_wall (the other box walls).
# start=FILE: the state the chains begin from (a snapshot of this driver or of gpair_check.jl; a relative name is looked up
# in \$LADDER_STARTS, default \$ESM_PROJ/campaigns/H32/data; read only at the first start, a resumed run uses its snapshot).
# seed=S replaces the config's seed. History also holds cut1 … cut7: the half-year contrast of the net exchange (lines and
# links, TWh) from one half to the other of the tree cells of the top three levels (cut1: the root, then its children's, then
# their children's, as far as the tree has them), and bcut1 … bcut7: the same over the substantial splits (`tree_cuts`).
#
# State, history and sweep count are one atomic HDF5 file (`checkpoint`), written every `checkpoint_minutes`, at the end
# and when the stop file appears (then exit 75). A restarted run reads it and continues: the random generators are seeded
# from (seed, sweep), so the continuation equals the uninterrupted run up to round-off of the rebuilt residual cache.
# Outputs beside `out`: history.csv (per sweep and chain, small: collected into git), out (HDF5, per unit), timing.csv.
include(joinpath(@__DIR__, "gpair_check.jl"))

const XARMS = ("G1", "G16", "GN", "LMG", "LMGH")     # exchange only, from a state
const LARMS = ("S", "FG", "FG1", "FGKF", "FC", XARMS...)
const HCOLS = ("Khyd", "Lhyd", "Kphs", "Lphs", "Kh2", "exph", "op", "gas_TWh", "dump_TWh", "shed_TWh")
const CUTS = (ntuple(i -> "cut$i", 7)..., ntuple(i -> "bcut$i", 7)...)
const COSTS = ("c_gen", "c_storage", "c_shed", "c_dump", "c_line", "c_link", "c_wall")
const LCOLS = (HCOLS..., CUTS..., "expnet", COSTS...)    # the columns of this driver's history (history_row gives HCOLS)
const MOVES = ("fam", "upair", "rupair", "gpair", "cells", "near", "loop", "other")   # other: the rest of the sweep (bookkeeping, history)

"The per-chain history columns (C, length(HCOLS)) of state S (contrasts and levels in TWh, op in EUR)."
function history_row(V, L, K, sc)
    col(n) = sc[:, findfirst(==(n), SCNAMES)]
    return hcat(sys(K, V, "hydro"), sys(L, V, "hydro"), sys(K, V, "PHS"), sys(L, V, "PHS"), sys(K, V, "H2"),
                col("export_plus_halves_TWh"), col("op"), col("gas_TWh"), col("dump_MWh") ./ 1e6, col("shed_MWh") ./ 1e6)
end

"""
Two lists of up to seven tree cells (root first; each the two halves of a cell, padded with empty ones): `top`, the cells of
the top three levels of the tree; `bal`, the same over the substantial splits only (a split whose smaller half holds less
than a tenth of the cell's nodes is passed over, into the larger half; the greedy tree peels islands and single nodes off
first, so its own top levels are not the large scales).
"""
function tree_cuts(merges)
    key(v) = sort(v)
    cell = Dict(key(vcat(A, B)) => (A, B) for (A, B) in merges)
    function levels(skip)
        out = [Tuple{Vector{Int},Vector{Int}}[] for _ in 1:3]
        function visit(set, d)
            (d > 3 || length(set) < 2) && return nothing
            A, B = cell[key(set)]
            while skip && min(length(A), length(B)) < 0.1 * (length(A) + length(B))
                big = length(A) >= length(B) ? A : B
                length(big) < 2 && break
                A, B = cell[key(big)]
            end
            push!(out[d], (A, B))
            visit(A, d + 1); visit(B, d + 1)
        end
        visit(last(merges) |> x -> vcat(x...), 1)
        x = reduce(vcat, out)
        return vcat(x, [(Int[], Int[]) for _ in length(x)+1:7])
    end
    return vcat(levels(false), levels(true))
end

"(C, length(cuts)): first half minus second half of the year of the net flow from half A to half B of each cut, TWh."
function cut_row(V, G, S, cuts)
    M = V.M; T = M.T; h = T ÷ 2
    X = zeros(V.C, length(cuts))
    for (j, (A, B)) in enumerate(cuts)
        side = zeros(Int, M.N); side[A] .= 1; side[B] .= 2
        sgn(a, b) = side[a] == 1 && side[b] == 2 ? 1.0 : side[a] == 2 && side[b] == 1 ? -1.0 : 0.0
        for e in eachindex(G.lb)
            s = sgn(G.bus0[e], G.bus1[e]); s == 0 && continue
            a, b, w = G.bus0[e], G.bus1[e], s * G.lb[e] * M.Δt / 1e6
            for t in 1:T, c in 1:V.C
                X[c, j] += (t <= h ? w : -w) * (S.θ[c, t, a] - S.θ[c, t, b])
            end
        end
        for k in eachindex(G.lbus0)
            s = sgn(G.lbus0[k], G.lbus1[k]); s == 0 && continue
            w = s * M.kcap[k] * M.Δt / 1e6
            for t in 1:T, c in 1:V.C
                X[c, j] += (t <= h ? w : -w) * clamp(S.u[c, t, k], -1.0, 1.0)
            end
        end
    end
    return X
end

"(C): `exph` with the links: the half-year contrast of the net export of the nodes φ > 0 over lines and links, TWh."
function net_export(V, G, S, exph)
    M = V.M; T = M.T; h = T ÷ 2
    x = copy(exph)
    for k in eachindex(M.kcap)
        a, b = V.φ[G.lbus0[k]] > 0, V.φ[G.lbus1[k]] > 0
        a == b && continue
        for t in 1:T, c in 1:V.C
            x[c] += (a ? 1 : -1) * (t <= h ? 1 : -1) * M.kcap[k] * clamp(S.u[c, t, k], -1.0, 1.0) * M.Δt / 1e6
        end
    end
    return x
end

"(C, 7): the parts of op in EUR (`COSTS`); parts: `cost_parts` of the state."
function cost_row(V, G, S, parts)
    M = V.M; C = V.C; cvdt = M.c_viol * M.Δt
    line, link = zeros(C), zeros(C)
    for e in eachindex(G.lb), t in 1:M.T, c in 1:C
        line[c] += cvdt * DV.line_over(G, e, G.lb[e] * (S.θ[c, t, G.bus0[e]] - S.θ[c, t, G.bus1[e]]))
    end
    for k in eachindex(M.kcap), t in 1:M.T, c in 1:C
        link[c] += cvdt * M.kcap[k] * abs(S.u[c, t, k] - clamp(S.u[c, t, k], -1.0, 1.0))
    end
    return hcat(parts.gen, parts.storage, M.c_shed .* parts.shed, M.c_dump .* parts.dump, line, link, parts.penalty .- line .- link)
end

sweep_rngs(seed, sweep, tag, n) = [MersenneTwister(UInt32[seed % UInt32, sweep % UInt32, tag % UInt32, i % UInt32]) for i in 1:n]

mutable struct History
    L::Vector{Matrix{Float32}}; K::Vector{Matrix{Float32}}; H::Vector{Matrix{Float64}}
    t::Vector{Vector{Float64}}; mismatch::Vector{Float64}
end
History() = History(Matrix{Float32}[], Matrix{Float32}[], Matrix{Float64}[], Vector{Float64}[], Float64[])
nsweeps(h::History) = length(h.H) - 1

stack3(x) = stack(x)                                 # not cat(x...): 20 000 sweeps

function write_history(f, V, h::History)
    f["hist/L"] = stack3(h.L); f["hist/K"] = stack3(h.K); f["hist/H"] = stack3(h.H)
    f["hist/t"] = reduce(hcat, h.t); f["hist/mismatch"] = h.mismatch
    f["hist/columns"] = collect(LCOLS); f["hist/moves"] = collect(MOVES)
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
            for k in ("arm", "N", "T", "chains", "seed", "start", "start_sweep")
                println(io, k, " = ", meta[k] isa AbstractString ? repr(meta[k]) : meta[k])
            end
            println(io, "sweeps = ", nsweeps(h))
        end
    end
    ML.atomic_write(joinpath(dir, "history.csv")) do tmp
        open(tmp, "w") do io
            println(io, "sweep,chain,", join(LCOLS, ","))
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

function ladder_run(V, G_, arm, maxsw, minutes, ck, out, stopfile, every; seed, start="")
    S = deepcopy(V.S); T = V.M.T; C = V.C; N = V.M.N
    meta = Dict{String,Any}("arm" => arm, "N" => N, "T" => T, "chains" => C, "seed" => seed,
                            "start" => isempty(start) ? "far" : basename(start), "start_sweep" => 0)
    loops = endswith(arm, "+O")
    base = loops ? String(chop(arm; tail=2)) : arm
    exonly = base in XARMS
    combo = base in ("FC", "LMG", "LMGH")
    G, GN = G_.G, G_.GN
    levels = V.P.E.parts[1:end-1]
    merges = DV.gas_merges(N, collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1)), levels)
    cuts = tree_cuts(merges)
    lset = loops ? DV.loop_set(G, V.M, V.P.E.sys; basis=:all) : nothing
    loops && println("loops: $(lset.K) per step")
    if combo
        halo = base == "LMGH" ? DV.grown_halo : 1
        ctree = DV.gas_tree(G, V.P.E.sys, levels; d0=3, halo, merges)       # local cells below the top 3 levels
        ntree = DV.gas_tree(G, V.P.E.sys, levels; d0=0, halo, merges)       # near pairs: all local
        law = DV.near_law(GN, merges)
        none = zeros(Int, length(ntree.cells))                              # work counts not kept
    end
    function row(L, K, sc, parts)
        H = history_row(V, L, K, sc)
        return hcat(H, cut_row(V, G, S, cuts), net_export(V, G, S, H[:, findfirst(==("exph"), HCOLS)]), cost_row(V, G, S, parts))
    end
    h = History()
    if isfile(ck)
        read_opmix_snapshot!(ck, S)
        ML.HDF5.h5open(ck, "r") do f
            meta["start_sweep"] = read(f["meta/start_sweep"])
            for k in ("arm", "N", "T", "chains", "seed", "start")
                read(f["meta/$k"]) == meta[k] || error("checkpoint $ck: $k = $(read(f["meta/$k"])), this run has $(meta[k])")
            end
        end
        h = read_history(ck)
        println("resume from $ck at sweep $(nsweeps(h))")
    else
        if !isempty(start)
            cnt = read_opmix_snapshot!(start, S)
            cnt === nothing && error("no start state $start")
            meta["start_sweep"] = Int(get(cnt, "sweeps", 0))
        end
        _, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(h.L, Float32.(L)); push!(h.K, Float32.(K)); push!(h.H, row(L, K, sc, parts))
        push!(h.t, zeros(length(MOVES))); push!(h.mismatch, 0.0)
    end
    pl = exonly ? nothing : V.pl(base == "S" ? (DV.FAMILIES_FAST..., :slevel, :slong) : (DV.FAMILIES_FAST..., :slevel))
    ru_own = [DV.RUnit(u.q, u.n) for u in V.units]
    kinds = base == "FGKF"
    ng = length(G_.GN.nodes)
    ndraw_g = base in ("FG1", "G1") ? 1 : base == "G16" ? 16 : base == "GN" ? N : combo ? 4 : ng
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
        t = zeros(length(MOVES)); tsweep = time()
        if !exonly
            t1 = time()
            st = flat_of(V, S)
            g = DV.guard_zeros(C, length(pl.fams))
            drng = sweep_rngs(seed, sw, 0, 1)[1]
            st, g = DV.run_sweeps_g(st, g, pl.cp, pl.sp, pl.k, pl.dev, 1, drng, Val(pl.fams))
            DV.unflat!(S, st)
            t[1] = time() - t1
        end
        mism = 0.0
        if base != "S"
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
            if combo
                t1 = time()
                x = DV.gcell_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, ctree, V.P.βv, sweep_rngs(seed, sw, 4, C))
                t[5] = time() - t1; dc .+= x.dcost
                t1 = time()
                x, _ = DV.gnear_local_sweep!(S.θ, S.u, S.ω, r, V.M, G, GN, law, ntree, V.P.βv, sweep_rngs(seed, sw, 5, C);
                                             ndraw=N, touched=none)
                t[6] = time() - t1; dc .+= x.dcost
            end
            t1 = time()
            x = DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G_.G, G_.GN, V.P.βv, sweep_rngs(seed, sw, 3, C); ndraw=ndraw_g, kinds)
            t[4] = time() - t1; dc .+= x.dcost
            if loops
                t1 = time()
                y = DV.gloop_sweep!(S.θ, S.u, V.M, lset, V.P.βv, sweep_rngs(seed, sw, 7, C))
                t[7] = time() - t1; dc .+= y.dcost
            end
            rn, pn = DV.cost_parts(V.M, S)
            maximum(abs.(rn .- r)) < 1e-2 || error("sweep $sw: residual cache drifted by $(maximum(abs.(rn .- r))) MW")
            mism = maximum(abs.((pn.op .- p0.op) .- dc))
            mism < 1e-8 * maximum(abs.(p0.op)) + 1 || error("sweep $sw: cost bookkeeping off by $mism EUR")
        end
        _, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(h.L, Float32.(L)); push!(h.K, Float32.(K)); push!(h.H, row(L, K, sc, parts)); push!(h.t, t); push!(h.mismatch, mism)
        t[end] = time() - tsweep - sum(t)
        (exonly && sw % 100 != 0 && sw != 1) || report(sw)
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

base_arm(arm) = replace(arm, r"\+O$" => "")

function ladder_main(args)
    opt = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in args if occursin(r"^(start|seed)=", a)))
    args = [a for a in args if !occursin(r"^(start|seed)=", a)]
    length(args) >= 3 || error("usage: ladder_real.jl CONFIG ARM MAXSWEEPS [MINUTES] [start=FILE] [seed=S]")
    cfg = ML.load_config(args[1])
    arm, maxsw = args[2], parse(Int, args[3])
    minutes = length(args) >= 4 ? parse(Float64, args[4]) : 0.0
    base_arm(arm) in LARMS || error("ARM $arm: one of $(LARMS), with or without +O")
    isempty(cfg.cache_dir) && (cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"))
    haskey(opt, "seed") && (cfg.seed = parse(Int, opt["seed"]))
    start = get(opt, "start", "")
    if !isempty(start) && !isabspath(start)
        start = joinpath(get(ENV, "LADDER_STARTS", joinpath(get(ENV, "ESM_PROJ", "/p/projects/coen/esm"), "campaigns", "H32", "data")), start)
    end
    base_arm(arm) in XARMS && isempty(start) && error("arm $arm needs start=FILE")
    out = cfg.out
    mkpath(dirname(abspath(out)))
    ck = isempty(cfg.checkpoint) ? replace(out, r"\.h5$" => "") * "_state.h5" : cfg.checkpoint
    V = upair_setup("far"; cfg)
    G_ = gpair_setup(V)
    d0 = [sys(observe_upair(V, V.S, DV.cost_parts(V.M, V.S)[2])[2], V, cr) for cr in ("hydro", "PHS")]
    println("ladder $arm: T = $(V.M.T), N = $(V.M.N), Δt = $(V.M.Δt) h, chains $(V.C), lines $(length(V.M.lb)), links $(length(V.M.kcap)), ",
            "gas nodes $(length(G_.GN.nodes)), upair units $(length(V.units)), rupair units $(length(G_.ru)), templates $(size(G_.G.Df, 2)); ",
            "start contrasts hydro $(round.(d0[1]; digits=2)) PHS $(round.(d0[2]; digits=3)); threads $(Threads.nthreads())")
    return ladder_run(V, G_, arm, maxsw, minutes, ck, out, cfg.stop_file, cfg.checkpoint_minutes; seed=cfg.seed, start)
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(ladder_main(ARGS))
end
