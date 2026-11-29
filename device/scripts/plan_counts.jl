# Plan counts of every device family (check C1 of docs/move_scaling.md §4.2; ledger E34,
# docs/mixing_ladder.md): the plan of an opmix run built on plain arrays (no compile) for each
# shape, and per family the rounds per sweep, sites per round, real moves per chain and sweep, the
# line-sampler form, the slope-jump cap, the slope-jump entries and the dense points × columns of a
# site, the elements per site of the largest tensor of a round (`round_elements`, the memory budget's
# unit); per shape the padding sizes: units per node (`gmax`), the padded line count of the non-θ
# families (`family_degree`), the cell–class groups of the aggregate blocks per bucket width (groups and
# their padding, `block_groups`), the cells per partition level and their largest size (`ncmax`), the
# distance-2 colours, the time classes; and the summed sites × slope-jump entries per sweep of the
# one-unit blocks `:sblk{L}` and of the aggregates `:sblkg{L}u{U}` (their ratio: the budget's check).
#
#   nice -n 19 julia --project=device -t 4 device/scripts/plan_counts.jl <out dir> <config> [<config> ...]
#
# Environment: FAMILIES (all, the default, fast, blocks (every storage block family: one unit and the aggregates), or a
# comma-separated list of families), CAPACITIES (heuristic, the default, or lp), NCHAINS
# (default 4; the memory split of a round depends on it), SPARSE_PACK (sites per step of the sparse families: default cfg.sparse_pack), BUDGET_MB (256), BACKEND (gpu: the jump-form
# choice of the GPU runs, `JUMP_RATIO`). Writes <out dir>/plan_counts_<config>.csv and prints the tables.
using ESMSampling, ESMDevice, Random, Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "opmix_lib.jl"))

outdir = ARGS[1]
mkpath(outdir)
fset = get(ENV, "FAMILIES", "all")
capacities = get(ENV, "CAPACITIES", "heuristic")
nch = parse(Int, get(ENV, "NCHAINS", "4"))
budget = parse(Float64, get(ENV, "BUDGET_MB", "256")) * 2.0^20
backend = get(ENV, "BACKEND", "gpu")

function plan_counts(cpath)
    t0 = time()
    cfg = ML.load_config(cpath); cfg.verbose = false
    cfg.nchains = nch
    pr = opmix_problem(cfg, capacities)
    P = pr.P
    L = ML.nlevels(P) - 1
    M, ix = DV.pack(P, L)
    chains = [pr.s0 for _ in 1:nch]
    S = DV.to_device(P, M, ix, chains)
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    ci = DV.cell_info(P, LM, ix)
    src = DV.host_sources(P, LM, ix; chains=nch)
    fams = fset == "all" ? DV.device_families(M, ci; dshapes=false, groups=src.groups) : fset == "fast" ? DV.FAMILIES_FAST :
           fset == "blocks" ? ((DV.blksym(L, DV.tracking(M)) for L in DV.BLOCK_LENGTHS)..., DV.group_families(DV.tracking(M), src.groups)...) :
           Tuple(Symbol.(split(fset, ",")))
    tsetup = time() - t0
    tplan = @elapsed pl = DV.plan(M, S, P.βv; cls=DV.proxy_class(S.dnet, DV.load_shares(P, chains)), families=fams, cells=ci,
                                  budget=budget, backend=backend, rng=MersenneTwister(ML.restart_seed(cfg, 0) + 303),
                                  sources=src, tables=DV.host_tables(nothing),
                                  slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget,
                                  sparse_pack=DV.resolve_sparse_pack(haskey(ENV, "SPARSE_PACK") ? parse(Float64, ENV["SPARSE_PACK"]) : cfg.sparse_pack, M.N))
    tp = pl.tp
    mv = DV.moves_per_sweep(pl)
    st, cp, sp, k = pl.st, pl.cp, pl.sp, pl.k
    T, N = M.T, M.N
    col = DV.colour_d2(tp)
    tcl = DV.tclasses(T)
    nc = [length(c) for c in ci.nodes]
    ncm = [DV.ncmax(ci, q) for q in eachindex(ci.nodes)]
    gr = tp.ctx.groups
    gsum = join([@sprintf("%d: %d (padding %.2f)", U, count(==(U), gr.bucket), U * count(==(U), gr.bucket) / sum(length(gr.units[g]) for g in findall(==(U), gr.bucket)))
                 for U in gr.buckets], ", ")
    head = @sprintf("%s: T = %d, N = %d, lines %d, links %d, U_g %d, U_s %d; gmax %d, max degree (family_degree) %d, cell–class groups per bucket width %s, budget ratio %.2f, cells per level %s (largest %s), distance-2 colours %d, time classes %s; %d chains, budget %.0f MB, backend %s; setup %.0f s, plan %.0f s, %d families",
                    cpath, T, N, size(M.Dl, 2), length(M.kcap), length(ix.gidx), length(ix.sidx), DV.gmax(tp),
                    DV.family_degree(:tpot, tp, nothing), gsum, tp.ctx.group_budget, nc, ncm, maximum(col), string(length.(tcl)),
                    nch, budget / 2^20, backend, tsetup, tplan, length(pl.fams))
    println(head)
    rows = ["family,rounds,sites_per_round,moves_per_chain_sweep,moves_per_TN,form,cap,entries,dense_points,dense_cols,round_elements"]
    @printf("%-10s %6s %7s %9s %8s %5s %6s %8s %12s %10s\n", "family", "rounds", "sites", "moves", "mv/TN", "form", "cap", "entries", "dense p×c", "elements")
    sums = Dict(:sblk => [0.0, 0.0, 0.0], :sblkg => [0.0, 0.0, 0.0])        # sites × entries, sites × cap, rounds per sweep
    for f in pl.fams
        tab = pl.dev[f]
        B, R = size(tab.on)
        tb = DV.build(Val(f), st, cp, sp, DV.probe_rows(tab, 1, 64), 1, k)[1]
        np, ncl = DV.dense_size(tb, k; K=DV.nroots(Val(f)))
        ent = DV.jump_size(tb, k; K=DV.nroots(Val(f)))[1]
        usej = DV.jumpform(pl, f)
        el = DV.round_elements(Val(f), tb, k, usej)
        @printf("%-10s %6d %7d %9d %8.3f %5s %6d %8d %6d×%-5d %10d\n", f, R, B, mv[f], mv[f] / (T * N), usej ? "jump" : "dense",
                DV.jumpcap(pl, f), ent, np, ncl, el)
        push!(rows, @sprintf("%s,%d,%d,%d,%.5g,%s,%d,%d,%d,%d,%d", f, R, B, mv[f], mv[f] / (T * N), usej ? "jump" : "dense",
                             DV.jumpcap(pl, f), ent, np, ncl, el))
        bi = DV.blkinfo(f)
        if bi !== nothing
            sm = sums[bi[2] == 1 ? :sblk : :sblkg]
            sm[1] += mv[f] * ent; sm[2] += mv[f] * (DV.jumpcap(pl, f) > 0 ? DV.jumpcap(pl, f) : ent); sm[3] += R
        end
    end
    if sums[:sblk][1] > 0 || sums[:sblkg][1] > 0
        foot = @sprintf("block sums per chain and sweep: one-unit :sblk sites × entries %.4g (× cap %.4g, %d rounds), aggregates :sblkg sites × entries %.4g (× cap %.4g, %d rounds), ratio %.2f (× cap %.2f)",
                        sums[:sblk][1], sums[:sblk][2], sums[:sblk][3], sums[:sblkg][1], sums[:sblkg][2], sums[:sblkg][3],
                        sums[:sblkg][1] / max(sums[:sblk][1], 1.0), sums[:sblkg][2] / max(sums[:sblk][2], 1.0))
        println(foot)
        push!(rows, "# " * foot)
    end
    name = splitext(basename(cpath))[1]
    open(joinpath(outdir, "plan_counts_$(name).csv"), "w") do io
        println(io, "# ", head)
        foreach(r -> println(io, r), rows)
    end
    return nothing
end

for cpath in ARGS[2:end]
    plan_counts(cpath)
    GC.gc()
end
