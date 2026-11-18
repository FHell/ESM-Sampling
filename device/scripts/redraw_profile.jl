# Host cost of the plan build and of the site redraws between device calls (docs/move_scaling.md §8):
# the set-up path of opmix_device.jl / plan_counts.jl (the H15 problem at the config's shape, heuristic
# capacities, the two dispatch starts), then
#   * the plan, built by `plan_prof`, a copy of `DV.plan` with timings per family and stage (schedule,
#     host_table, commitment flags, the probe that chooses the line-sampler form, the memory split,
#     `jump_cap`, device_table); it returns the same plan (keep it in step with `plan`, rounds.jl);
#   * `redraw_prof`, a copy of the loop of `DV.redraw_tables` (sources.jl) with timings per family and
#     stage (family_rounds: the site draws and packing; shuffle and chunking; host_table: `site_cols`
#     per site; the shape and commitment check; device_table) and the allocation, the table bytes and
#     the columns per site of the uploaded tables; the same stream consumption as `redraw_tables`;
#     one warm-up call, then one measured call;
#   * two calls of `DV.redraw_tables` itself (the first includes compilation), live heap and maxrss.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/redraw_profile.jl <config> [<config> ...]
#
# Environment: NCHAINS (4), BUDGET_MB (256), BACKEND (gpu: the jump-form choice of the GPU runs).
# Plain arrays only (no compile). The hourly 40-node plan takes about 10 minutes and 13+ GB.
using ESMSampling, ESMDevice, Random, Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "opmix_lib.jl"))

"redraw_tables with per-family, per-stage timings (the same stream consumption as redraw_tables)."
function redraw_prof(pl, M, rng)
    tp = pl.tp
    rows = []
    for f in pl.fams
        DV.redrawn(f) || continue
        ho = pl.host[f]
        B0, R0 = size(ho.on)
        s1 = @timed DV.family_rounds(Val(f), tp, M, DV.tclasses(tp.T), rng)
        rs = s1.value
        s2 = @timed begin
            rounds = Vector{Vector{Tuple}}(); rest = Vector{Vector{Tuple}}()
            for r in rs
                isempty(r) && continue
                shuffle!(rng, r)
                ch = [collect(Tuple, c) for c in Iterators.partition(r, B0)]
                push!(rounds, ch[1]); append!(rest, ch[2:end])
            end
            append!(rounds, sort(rest; by=length, rev=true))
            length(rounds) > R0 && (rounds = rounds[1:R0])
            while length(rounds) < R0; push!(rounds, Tuple[]); end
            rounds
        end
        rounds = s2.value
        nsite = sum(length, rounds)
        s3 = @timed DV.host_table(f, tp, rounds; D=DV.family_degree(f, tp, rounds), R=R0, B=B0)
        ht = s3.value
        s4 = @timed begin
            ok = all(k -> size(getfield(ht, k)) == size(getfield(ho, k)), keys(ho))
            if ok && haskey(ht, :gq) && pl.meta[f].uc !== nothing
                dt0 = pl.dev[f]
                ok = !any(j -> !DV.ucon(dt0, j) && any(q -> q > 0 && M.guc[q] > 0, ht.gq[:, j, :]), 1:size(ht.gq, 2))
            end
            ok
        end
        s5 = @timed DV.device_table(pl, f, ht)
        dt = s5.value
        nb = sum(x isa AbstractArray ? sizeof(x) : 0 for x in values(dt))
        cols = sum(x isa AbstractArray ? length(x) ÷ max(1, size(x, 1) * (ndims(x) >= 2 ? size(x, ndims(x)) : 1)) : 0 for (k, x) in pairs(dt) if !(k in DV.TABLE_STATIC); init=0)
        push!(rows, (f=f, B=B0, R=R0, sites=nsite, draw=s1.time, chunk=s2.time, host=s3.time, check=s4.time, dev=s5.time,
                     alloc=(s1.bytes + s2.bytes + s3.bytes + s4.bytes + s5.bytes) / 1e9, gc=s1.gctime + s2.gctime + s3.gctime + s4.gctime + s5.gctime,
                     mb=nb / 1e6, cols=cols, ok=s4.value))
    end
    return rows
end

function print_prof(rows; io=stdout)
    @printf(io, "%-12s %5s %6s %8s %8s %8s %8s %8s %8s %8s %6s %8s %5s\n", "family", "R", "B", "sites", "draw", "chunk", "host", "check", "dev", "alloc GB", "gc", "MB", "cols")
    tot = zeros(8)
    for r in sort(rows; by=r -> -(r.draw + r.chunk + r.host + r.check + r.dev))
        @printf(io, "%-12s %5d %6d %8d %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %6.2f %8.1f %5d %s\n", r.f, r.R, r.B, r.sites, r.draw, r.chunk, r.host, r.check, r.dev, r.alloc, r.gc, r.mb, r.cols, r.ok ? "" : "KEPT")
        tot .+= [r.sites, r.draw, r.chunk, r.host, r.check, r.dev, r.alloc, r.mb]
    end
    @printf(io, "%-12s %5s %6s %8d %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %6s %8.1f\n", "TOTAL", "", "", tot[1], tot[2], tot[3], tot[4], tot[5], tot[6], tot[7], "", tot[8])
    @printf(io, "total seconds %.2f\n", sum(tot[2:6]))
end

"plan() with per-family, per-stage timings (same steps, same result)."
function plan_prof(M, S, β; κmin=1.0, families, bmax=Dict{Symbol,Int}(), bdefault=1 << 15, cpumap=false, cls=nothing,
                   rng, cells, budget, jump=:auto, backend="gpu", sources, tables, slong_moves, slong_hours, group_budget, cap_margin=DV.JUMP_MARGIN)
    TT = Dict{Symbol,Vector{Float64}}()   # family => [schedule, host_table, meta, probe, split+host_table, jump_cap, device_table]
    tm(f, i, x) = (get!(TT, f, zeros(7))[i] += x)
    ctx = DV.sched_ctx(; families=families, cells=cells, sources=sources, tables=tables, slong_moves=slong_moves, slong_hours=slong_hours,
                       group_budget=group_budget)
    tp = DV.topo(M; ctx=ctx)
    # one schedule call (the split rules of :gen/:pair read the whole family list); its time under :schedule
    t = @elapsed sch = DV.schedule(tp, M; families=families, bmax=bmax, bdefault=bdefault, rng=rng)
    tm(:schedule, 1, t)
    fams = Tuple(f for f in families if haskey(sch, f) && !isempty(sch[f]))
    tcom = @elapsed (sp, cp, k, st) = (DV.static_params(M), DV.chain_params(M, S; cls=cls), DV.consts(M, β; κmin=κmin, cpumap=cpumap), DV.flat_state(M, S))
    C = size(st.θ, 1)
    ht = Dict{Symbol,Any}()
    for f in fams; tm(f, 2, @elapsed ht[f] = DV.host_table(f, tp, sch[f]; D=DV.family_degree(f, tp, sch[f]))); end
    meta = Dict{Symbol,Any}()
    for f in fams
        t = @elapsed begin
            uc = nothing
            if haskey(ht[f], :gq)
                gq = ht[f].gq
                uc = DV.ucbits(DV.redrawn_sites(f) ? DV.uc_cols_any(tp, M, gq) : [any(q -> q > 0 && M.guc[q] > 0, gq[:, j, :]) for j in 1:size(gq, 2)])
            end
            meta[f] = merge(DV.default_meta(f, tp), (uc=uc,))
        end
        tm(f, 3, t)
    end
    for f in fams
        (f in DV.FAMILIES || f in DV.FAMILIES_FAST) && continue
        t0 = time()
        tab = DV.device_table(f, ht[f], tp; meta=meta[f])
        tb = DV.build(Val(f), st, cp, sp, DV.probe_rows(tab, 1, 64), 1, k)[1]
        usej = if jump === :auto
            np, nc = DV.dense_size(tb, k; K=DV.nroots(Val(f)))
            np * nc >= get(DV.JUMP_RATIO, backend, DV.JUMP_RATIO["cpu"]) * DV.jump_size(tb, k; K=DV.nroots(Val(f)))[1]
        else
            jump === :all || (jump !== :none && f in jump)
        end
        bf = budget / (8.0 * C * DV.round_elements(Val(f), tb, k, usej))
        tm(f, 4, time() - t0); t0 = time()
        if size(tab.on, 1) > bf
            b = max(1, floor(Int, bf))
            sch[f] = [ch for r in sch[f] for ch in DV.chunks(r, cld(length(r), cld(length(r), b)))]
            ht[f] = DV.host_table(f, tp, sch[f]; D=DV.family_degree(f, tp, sch[f]))
        end
        tm(f, 5, time() - t0); t0 = time()
        cap = usej ? DV.jump_cap(f, DV.device_table(f, ht[f], tp; meta=meta[f]), st, cp, sp, k; margin=cap_margin) : 0
        meta[f] = merge(meta[f], (jump=usej, cap=cap))
        tm(f, 6, time() - t0)
    end
    metas = NamedTuple{fams}(Tuple(meta[f] for f in fams))
    hts = NamedTuple{fams}(Tuple(ht[f] for f in fams))
    dd = Dict{Symbol,Any}()
    for f in fams; tm(f, 7, @elapsed dd[f] = DV.device_table(f, hts[f], tp; meta=metas[f])); end
    dts = NamedTuple{fams}(Tuple(dd[f] for f in fams))
    return (tp=tp, sched=sch, fams=fams, host=hts, dev=dts, meta=metas, sp=sp, cp=cp, k=k, st=st), TT, tcom
end

function print_planprof(TT, tcom; io=stdout)
    @printf(io, "plan stages per family (s): schedule, host_table, uc meta, probe build (form), split, jump_cap, device_table\n")
    tot = zeros(7)
    for (f, v) in sort(collect(TT); by=x -> -sum(x[2]))
        sum(v) > 0.05 && @printf(io, "%-12s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f  | %8.2f\n", f, v..., sum(v))
        tot .+= v
    end
    @printf(io, "%-12s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f  | %8.2f (+ params %.2f)\n", "TOTAL", tot..., sum(tot), tcom)
end

"Problem set-up, profiled plan, profiled redraws (two warm calls of redraw_tables)."
function prof_all(cpath; nch=4, budget=256 * 2.0^20, backend="gpu")
    t0 = time()
    cfg = ML.load_config(cpath); cfg.verbose = false; cfg.nchains = nch
    pr = opmix_problem(cfg, "heuristic"); P = pr.P; L = ML.nlevels(P) - 1
    M, ix = DV.pack(P, L)
    chains = [pr.s0 for _ in 1:nch]
    S = DV.to_device(P, M, ix, chains)
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    ci = DV.cell_info(P, LM, ix)
    src = DV.host_sources(P, LM, ix; chains=nch)
    fams = DV.device_families(M, ci; dshapes=false, groups=src.groups)
    tsetup = time() - t0
    GC.gc()
    st = @timed plan_prof(M, S, P.βv; cls=DV.proxy_class(S.dnet, DV.load_shares(P, chains)), families=fams, cells=ci,
                          budget=budget, backend=backend, rng=MersenneTwister(ML.restart_seed(cfg, 0) + 303),
                          sources=src, tables=DV.host_tables(nothing), slong_moves=cfg.storage_long_moves,
                          slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget)
    pl, TT, tcom = st.value
    @printf("%s: T = %d, N = %d, setup %.1f s, plan %.1f s (alloc %.1f GB, gc %.1f s), %d families\n", cpath, M.T, M.N, tsetup,
            st.time, st.bytes / 1e9, st.gctime, length(pl.fams))
    print_planprof(TT, tcom)
    GC.gc()
    @printf("after plan: live heap %.2f GB, maxrss %.2f GB; plan host tables %.2f GB, device tables %.2f GB\n", Base.gc_live_bytes() / 1e9, Sys.maxrss() / 1e9,
            Base.summarysize(pl.host) / 1e9, Base.summarysize(pl.dev) / 1e9)
    flush(stdout)
    sr = MersenneTwister(12345)
    rows = redraw_prof(pl, M, sr)       # warm-up
    rows = redraw_prof(pl, M, sr)
    print_prof(rows)
    for i in 1:2
        t = @timed DV.redraw_tables(pl, M, sr)
        @printf("redraw_tables call %d: %.2f s, alloc %.2f GB, gc %.2f s, dropped %d, families redrawn %d of %d\n", i, t.time, t.bytes / 1e9, t.gctime, t.value[2], length(t.value[1]), length(pl.fams))
        i == 2 && @printf("redrawn device tables %.2f GB\n", Base.summarysize(t.value[1]) / 1e9)
    end
    GC.gc()
    @printf("live heap %.2f GB, maxrss %.2f GB\n", Base.gc_live_bytes() / 1e9, Sys.maxrss() / 1e9)
    flush(stdout)
    return nothing
end

const NCH = parse(Int, get(ENV, "NCHAINS", "4"))
const BUDGET = parse(Float64, get(ENV, "BUDGET_MB", "256")) * 2.0^20
const BACKEND = get(ENV, "BACKEND", "gpu")
for cpath in ARGS
    prof_all(cpath; nch=NCH, budget=BUDGET, backend=BACKEND)
    GC.gc()
end
