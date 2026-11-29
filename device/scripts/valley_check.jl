# E40 (docs/valley.md §4): the direct check of the trajectory move on plain arrays. From a snapshot of an operation-mixing
# run (opmix_device.jl; chains 1…C/2 start A, the rest start B), two arms at about equal CPU time:
#   arm S: per sweep the fast families + :slevel + :slong (the present long-storage moves);
#   arm F: per sweep the fast families + :slevel + one trajectory move (device/src/ehmm.jl) on every long storage
#          unit of `carriers` with a gas unit at its node, in random order, lattice step drawn from `hEs`, a random cut.
# Records per sweep the level L (mean stored energy) and the half-year contrast K (GWh) of those units per chain.
#
#   include("device/scripts/valley_check.jl")      # in a session with opmix_lib.jl loaded (ML, DV, opmix_problem, …)
#   V = valley_setup("campaigns/H18/t40_24h_haar.toml", "/p/tmp/hellmann/esm/runs/H18/H18-t40_24h_haar-3658035_1/snapshot.h5")
#   RS = valley_arm(V, :S; budget_s=420); RF = valley_arm(V, :F; budget_s=420); valley_report(V, RS); valley_report(V, RF)
isdefined(Main, :ObsSpec) || include(joinpath(@__DIR__, "opmix_lib.jl"))
using Random, Statistics, Printf

"Problem, snapshot state, plans of both arms and the units of the trajectory move."
function valley_setup(cfgpath, snapshot; carriers=("hydro",), capacities="heuristic")
    cfg = ML.load_config(cfgpath)
    pr = opmix_problem(cfg, capacities)
    P, s0 = pr.P, pr.s0
    L = ML.nlevels(P) - 1
    C = cfg.nchains
    M, ix = DV.pack(P, L)
    chains = [s0 for _ in 1:C]
    S = DV.to_device(P, M, ix, chains)
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    snapshot === nothing || read_opmix_snapshot!(snapshot, S)
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    ci, src, wsh = DV.cell_info(P, LM, ix), DV.host_sources(P, LM, ix; chains=C), DV.load_shares(P, chains)
    pl(fams) = DV.plan(M, S, P.βv; cls=DV.proxy_class(S.dnet, wsh), families=fams, cells=ci, budget=256 * 2.0^20, jump=:auto,
                       backend=cfg.device_backend, rng=MersenneTwister(303), sources=src, tables=DV.host_tables(nothing),
                       slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget)
    plF, plS = pl((DV.FAMILIES_FAST..., :slevel)), pl((DV.FAMILIES_FAST..., :slevel, :slong))
    ks = DV.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    kg = DV.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    gas = Dict(gnode[g] => g for g in eachindex(gnode) if P.E.gens[ix.gidx[g][1]].carrier == "gas")
    units = [q for q in eachindex(snode) if P.E.stors[ix.sidx[q][1]].carrier in carriers && M.sh[q] >= cfg.storage_long_hours &&
             haskey(gas, snode[q]) && ks[1, q] * M.sh[q] / M.Δt >= 1.0]
    return (; cfg, P, M, ix, C, S, plF, plS, ks, kg, gas, snode, units)
end

"The flat state of host state S with its residual cache."
function valley_flat(V, S)
    Rid = x -> deepcopy(x)
    st = DV.flat_state(V.M, S)
    rb, _ = DV.rebuild_program(V.M, DV.rebuild_dims(V.C, V.M, V.ix), Rid, (st, S.kg, S.ks, S.dnet, S.cren, S.capren); compile=false)
    return rb(st, S.kg, S.ks, S.dnet, S.cren, S.capren)[1]
end

"Level and half-year contrast (C, units), GWh."
function valley_obs(V, S)
    T = V.M.T
    E(q) = V.ks[1, q] * V.M.sh[q] / 1e3
    return ([E(q) * mean(S.e[c, :, q]) for c in 1:V.C, q in V.units],
            [E(q) * (mean(S.e[c, 1:T÷2, q]) - mean(S.e[c, T÷2+1:T, q])) for c in 1:V.C, q in V.units])
end

"One arm (:S or :F) for at most `nsw` sweeps or `budget_s` seconds; the history of (L, K) per sweep and the times."
function valley_arm(V, arm::Symbol; nsw=1000, budget_s=420.0, seed=5, K=64, hEs=(2e3, 8e3, 32e3))
    S = deepcopy(V.S); st = valley_flat(V, S)
    pl = arm === :F ? V.plF : V.plS
    g = DV.guard_zeros(V.C, length(pl.fams))
    rng = MersenneTwister(seed); drng = MersenneTwister(collect(reinterpret(UInt32, [UInt64(seed)])))
    T = V.M.T
    hist = [valley_obs(V, S)]; t0 = time(); tm = 0.0; tf = 0.0
    for _ in 1:nsw
        t1 = time()
        st, g = DV.run_sweeps_g(st, g, pl.cp, pl.sp, pl.k, pl.dev, 1, drng, Val(pl.fams))
        tm += time() - t1
        DV.unflat!(S, st)
        if arm === :F
            t1 = time()
            r = copy(DV.cost_parts(V.M, S)[1])
            for q in shuffle(rng, V.units)
                n = V.snode[q]
                site = DV.EhmmSite(q, V.gas[n], n, rand(rng, 1:T), hEs[rand(rng, 1:length(hEs))])
                DV.ehmm_apply!(S.e, S.ω, r, V.M, V.ks, V.kg, site, V.P.βv, rand(rng, V.C, T), rand(rng, V.C, T); K=K)
            end
            st = valley_flat(V, S)
            tf += time() - t1
        end
        push!(hist, valley_obs(V, S))
        time() - t0 > budget_s && break
    end
    return (; arm, hist, sweeps=length(hist) - 1, tm, tf, total=time() - t0, S)
end

"Displacements from the start: per unit and chain, the system sums, the A−B gaps."
function valley_report(V, R)
    H = R.hist; n = R.sweeps; hA = V.C ÷ 2
    L0, K0 = H[1]; Ln, Kn = H[end]
    gap(X) = vec(mean(X[1:hA, :]; dims=1) .- mean(X[hA+1:end, :]; dims=1))
    println(@sprintf("arm %s: %d sweeps, %.1f s/sweep (families %.1f, trajectory moves %.1f); median |ΔL| %.1f, |ΔK| %.1f GWh (max %.0f, %.0f)",
                     R.arm, n, R.total / n, R.tm / n, R.tf / n, median(abs.(Ln .- L0)), median(abs.(Kn .- K0)),
                     maximum(abs.(Ln .- L0)), maximum(abs.(Kn .- K0))))
    println("   system contrast per chain ", round.(vec(sum(K0; dims=2)); digits=0), " → ", round.(vec(sum(Kn; dims=2)); digits=0))
    println("   system level per chain ", round.(vec(sum(L0; dims=2)); digits=0), " → ", round.(vec(sum(Ln; dims=2)); digits=0))
    println("   Σ|A−B| level ", round(sum(abs, gap(L0)); digits=0), " → ", round(sum(abs, gap(Ln)); digits=0),
            ", contrast ", round(sum(abs, gap(K0)); digits=0), " → ", round(sum(abs, gap(Kn)); digits=0))
end
