# Unit-rule random pairs in time (`:upair`, device/src/upair.jl) in the full dispatch at fixed weather and capacities:
# the direct check on arrays, modelled on valley_check.jl. One process per (start, arm):
#
#   nice -n 19 julia --project=device -t 4 device/scripts/upair_check.jl START ARM MINUTES [MAXSWEEPS] [OUTDIR]
#
# START: ctrl | traj (the H23 snapshots, read only) | far (make_starts!, chains 1,2 start A, 3,4 start B)
# ARM (per sweep): S    fast families + :slevel + :slong (the present long-storage moves)
#                  U    fast families + :slevel + T upair draws per long storage unit with a gas unit at its node
#                  U32  the same with 32 draws
#                  U5   5 passes of the fast families + :slevel, then T upair draws
#                  UO   T upair draws only, everything else held
# Writes OUTDIR/START_ARM.h5 (history, rewritten every 5 sweeps) and START_ARM_state.h5 (the chains' node arrays).
include(joinpath(@__DIR__, "opmix_lib.jl"))
using Random, Statistics, Printf, LinearAlgebra
BLAS.set_num_threads(1)

const H23 = "/p/tmp/hellmann/esm/runs/H23"
const SNAPS = Dict("ctrl" => "$H23/H23-t40_24h_ctrl-3659492_1/snapshot.h5",
                   "traj" => "$H23/H23-t40_24h_traj-3659492_2/snapshot.h5")
const CARR = ("hydro", "PHS", "H2")

"Problem, device state (the far starts, or a H23 snapshot: start = ctrl | traj) and unit lists; cfg: default H23's control."
function upair_setup(start; cfg=nothing, capacities="heuristic")
    if cfg === nothing
        cfg = ML.load_config("campaigns/H23/t40_24h_ctrl.toml")
        cfg.cache_dir = joinpath(get(ENV, "UPAIR_CACHE", "results/upair/cache")); cfg.cache_mirror = ""
    end
    pr = opmix_problem(cfg, capacities)
    P, s0 = pr.P, pr.s0
    L = ML.nlevels(P) - 1
    C = cfg.nchains
    M, ix = DV.pack(P, L)
    S = DV.to_device(P, M, ix, [s0 for _ in 1:C])
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    start == "far" || (read_opmix_snapshot!(SNAPS[start], S) === nothing && error("no snapshot"))
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    ci, src, wsh = DV.cell_info(P, LM, ix), DV.host_sources(P, LM, ix; chains=C), DV.load_shares(P, [s0 for _ in 1:C])
    pl(fams) = DV.plan(M, S, P.βv; cls=DV.proxy_class(S.dnet, wsh), families=fams, cells=ci, budget=256 * 2.0^20, jump=:auto,
                       backend=cfg.device_backend, rng=MersenneTwister(303), sources=src, tables=DV.host_tables(nothing),
                       slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget)
    ks = DV.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    kg = DV.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    scar = [P.E.stors[ix.sidx[q][1]].carrier for q in eachindex(snode)]
    gas = Dict(gnode[g] => g for g in eachindex(gnode) if P.E.gens[ix.gidx[g][1]].carrier == "gas")
    obsq = [q for q in eachindex(snode) if scar[q] in CARR && all(>(0.0), ks[:, q])]
    units = [DV.UpairUnit(q, gas[snode[q]], snode[q]) for q in obsq if M.sh[q] >= cfg.storage_long_hours &&
             haskey(gas, snode[q]) && minimum(ks[:, q]) * M.sh[q] / M.Δt >= 1.0 && minimum(kg[:, gas[snode[q]]]) * M.gav[gas[snode[q]]] >= 1.0]
    all(M.guc[u.g] == 0 for u in units) || error("a gas follower has fleet commitment")
    φ = tilt_sign(P)
    return (; cfg, P, M, ix, C, S, pl, ks, kg, obsq, scar, units, gas, gnode, snode, φ)
end

"The flat state of host state S with its residual cache."
function flat_of(V, S)
    Rid = x -> deepcopy(x)
    st = DV.flat_state(V.M, S)
    rb, _ = DV.rebuild_program(V.M, DV.rebuild_dims(V.C, V.M, V.ix), Rid, (st, S.kg, S.ks, S.dnet, S.cren, S.capren); compile=false)
    return rb(st, S.kg, S.ks, S.dnet, S.cren, S.capren)[1]
end

"Per unit level and half-year contrast (C, units) in TWh; system scalars (C, n)."
function observe_upair(V, S, parts)
    M = V.M; T = M.T; C = V.C; h = T ÷ 2
    E(c, q) = V.ks[c, q] * M.sh[q] / 1e6
    ec = clamp.(S.e, 0.0, 1.0)
    L = [E(c, q) * mean(@view ec[c, :, q]) for c in 1:C, q in V.obsq]
    K = [E(c, q) * (mean(@view ec[c, 1:h, q]) - mean(@view ec[c, h+1:T, q])) for c in 1:C, q in V.obsq]
    halves = [t <= h ? 1.0 : -1.0 for t in 1:T]
    gq = [g for (n, g) in V.gas]
    gasgen(c, t, g) = M.gav[g] * V.kg[c, g] * clamp(S.ω[c, t, g], 0.0, 1.0) * M.Δt / 1e6
    gas_h = [sum(halves[t] * gasgen(c, t, g) for t in 1:T, g in gq) for c in 1:C]
    gas_hx = [sum(halves[t] * V.φ[V.gnode[g]] * gasgen(c, t, g) for t in 1:T, g in gq) for c in 1:C]
    gas_tot = [sum(gasgen(c, t, g) for t in 1:T, g in gq) for c in 1:C]
    fx = DV.tmulT(DV.tmul(S.θ, M.Dl) .* reshape(M.lb, 1, 1, :), M.Dl)
    plus = findall(>(0), V.φ)
    exp_tot = [sum(@view fx[c, :, plus]) * M.Δt / 1e6 for c in 1:C]
    exp_h = [sum(halves[t] * fx[c, t, n] for t in 1:T, n in plus) * M.Δt / 1e6 for c in 1:C]
    sc = hcat(parts.op, parts.gen, parts.storage, parts.shed, parts.dump, parts.penalty, gas_tot, gas_h, gas_hx, exp_tot, exp_h)
    return L, K, sc
end
const SCNAMES = ["op", "gen", "storage", "shed_MWh", "dump_MWh", "penalty", "gas_TWh", "gas_halves_TWh", "gas_halves_x_country_TWh",
                 "export_plus_TWh", "export_plus_halves_TWh"]

sys(X, V, cr) = vec(sum(X[:, [V.scar[q] == cr for q in V.obsq]]; dims=2))

function upair_run(V, arm::String, start::String, minutes, maxsw, outdir; seed=5)
    S = deepcopy(V.S); T = V.M.T; C = V.C
    fams = arm == "S" ? (DV.FAMILIES_FAST..., :slevel, :slong) : (DV.FAMILIES_FAST..., :slevel)
    pl = arm == "UO" ? nothing : V.pl(fams)
    st = arm == "UO" ? nothing : flat_of(V, S)
    g = pl === nothing ? nothing : DV.guard_zeros(C, length(pl.fams))
    drng = MersenneTwister(collect(reinterpret(UInt32, [UInt64(seed)])))
    rngs = [MersenneTwister(1000seed + n) for n in 1:V.M.N]
    ndraw = arm == "S" ? 0 : arm == "U32" ? 32 : T
    passes = arm == "U5" ? 5 : 1
    nu = length(V.units)
    draws = zeros(Int, nu); guarded = zeros(Int, nu); moved = zeros(nu); samples = [Float32[] for _ in 1:nu]
    Ls, Ks, scs, tfam, tup, dK = Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Float64[], Float64[], Float64[]
    function record!(sw)
        r, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(Ls, L); push!(Ks, K); push!(scs, sc)
        hy, ph, h2 = sys(K, V, "hydro"), sys(K, V, "PHS"), sys(K, V, "H2")
        fmt(x) = join((@sprintf("%.3f", v) for v in x), " ")
        @printf("sw %4d | Khyd %s | Lhyd %s | Kphs %s | Lphs %s | Kh2 %s | op %s | t %.1f %.2f\n", sw, fmt(hy), fmt(sys(L, V, "hydro")),
                fmt(ph), fmt(sys(L, V, "PHS")), fmt(h2), join((@sprintf("%.5g", v) for v in sc[:, 1]), " "),
                isempty(tfam) ? 0.0 : tfam[end], isempty(tup) ? 0.0 : tup[end])
        flush(stdout)
        return r
    end
    function save()
        ML.atomic_write(joinpath(outdir, "$(start)_$(arm).h5")) do tmp
            ML.HDF5.h5open(tmp, "w") do f
                f["L"] = cat(Ls...; dims=3); f["K"] = cat(Ks...; dims=3); f["scalars"] = cat(scs...; dims=3)
                f["scalar_names"] = SCNAMES
                f["unit_column"] = V.obsq; f["unit_carrier"] = [V.scar[q] for q in V.obsq]; f["unit_node"] = [V.snode[q] for q in V.obsq]
                f["unit_E_TWh"] = [V.ks[1, q] * V.M.sh[q] / 1e6 for q in V.obsq]
                f["unit_site"] = Int[any(u.q == q for u in V.units) for q in V.obsq]
                f["t_families"] = tfam; f["t_upair"] = tup
                f["draws"] = draws; f["guarded"] = guarded; f["moved_MWh_sum"] = moved
                f["moved_MWh_median"] = [isempty(x) ? 0.0 : Float64(median(x)) for x in samples]
                f["site_column"] = [u.q for u in V.units]
                f["dcost_mismatch"] = dK
            end
        end
        write_opmix_snapshot(joinpath(outdir, "$(start)_$(arm)_state.h5"), S, Dict("sweeps" => length(Ls) - 1))
    end
    r = record!(0)
    t0 = time()
    for sw in 1:maxsw
        t1 = time()
        if pl !== nothing
            st, g = DV.run_sweeps_g(st, g, pl.cp, pl.sp, pl.k, pl.dev, passes, drng, Val(pl.fams))
            DV.unflat!(S, st)
            r = DV.cost_parts(V.M, S)[1]
        end
        push!(tfam, time() - t1)
        t1 = time()
        if ndraw > 0
            r = copy(r)
            op0 = DV.cost_parts(V.M, S)[2].op
            us = DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, rngs; ndraw=ndraw, keep=37)
            push!(tup, time() - t1)
            rn, pn = DV.cost_parts(V.M, S)
            push!(dK, maximum(abs.((pn.op .- op0) .- us.dcost)))
            maximum(abs.(rn .- r)) < 1e-4 || error("residual cache drifted: $(maximum(abs.(rn .- r)))")
            draws .+= us.draws; guarded .+= us.guarded; moved .+= us.moved
            for i in 1:nu; append!(samples[i], us.sample[i]); end
            pl === nothing || (st = flat_of(V, S))
            r = rn
        else
            push!(tup, 0.0)
        end
        record!(sw)
        done = time() - t0 > 60minutes || sw == maxsw
        (sw % 5 == 0 || done) && save()
        done && break
    end
    if ndraw > 0
        @printf("energy per draw (all units): mean %.0f MWh, median of unit medians %.0f MWh; box-guarded %.4f; cost bookkeeping mismatch max %.3g EUR\n",
                sum(moved) / sum(draws), median([median(x) for x in samples if !isempty(x)]), sum(guarded) / sum(draws), maximum(dK))
        for cr in CARR
            ii = [i for i in 1:nu if V.scar[V.units[i].q] == cr]
            isempty(ii) || @printf("  %-5s %2d sites: mean %.0f MWh, median %.0f MWh, box-guarded %.4f\n", cr, length(ii),
                                   sum(moved[ii]) / sum(draws[ii]), median(vcat(samples[ii]...)), sum(guarded[ii]) / sum(draws[ii]))
        end
    end
    @printf("done: %d sweeps, families %.2f s/sweep, upair %.3f s/sweep\n", length(Ls) - 1, mean(tfam), mean(tup))
end

if abspath(PROGRAM_FILE) == @__FILE__
    start, arm, minutes = ARGS[1], ARGS[2], parse(Float64, ARGS[3])
    maxsw = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1000
    outdir = length(ARGS) >= 5 ? ARGS[5] : "results/upair"
    mkpath(outdir)
    V = upair_setup(start)
    println("start $start arm $arm: T = $(V.M.T), N = $(V.M.N), Δt = $(V.M.Δt) h, β_v = $(V.P.βv); threads $(Threads.nthreads())")
    for cr in CARR
        all_ = [q for q in V.obsq if V.scar[q] == cr]; s = [u.q for u in V.units if V.scar[u.q] == cr]
        @printf("  %-5s units %2d (E %.2f TWh), with a gas site %2d (E %.2f TWh)\n", cr, length(all_),
                sum(V.ks[1, q] * V.M.sh[q] for q in all_) / 1e6, length(s), sum(V.ks[1, q] * V.M.sh[q] for q in s; init=0.0) / 1e6)
    end
    upair_run(V, arm, start, minutes, maxsw, outdir)
end
