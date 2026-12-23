# The gas exchanges between nodes (`:gpair`, `:rupair`, device/src/gpair.jl) with `:upair` in the full dispatch at fixed
# weather and capacities: arm runs on arrays, observables and output layout of upair_check.jl (written to results/gpair/).
#
#   nice -n 19 julia --project=device -t 4 device/scripts/gpair_check.jl START ARM MINUTES [MAXSWEEPS] [OUTDIR]
#
# START: ctrl | traj | far (as upair_check.jl), or a path to a state file (*.h5, then the file's name is used)
# ARM (per sweep), "upair" = T draws per long storage unit with a gas unit at its node:
#   UG    upair + T·N_gas gpair draws, everything else held
#   UGR   upair + rupair (T draws per unit: hydro, PHS of any duration, long H2) + gpair, everything else held
#   FG    fast families + :slevel, then as UG
#   FGR   fast families + :slevel, then as UGR
#   …K    end kinds (gas or residual): upair at the unit's own node with the four kind combinations (`rupair_sweep!`,
#         follow = :own, same units) and gpair with kinds
#   …KF   as …K, plus rupair with an independent follower (node, kind) per step (follow = :free)
# GPAIR_NDRAW (environment): gpair draws per step and sweep (default: one per gas node); suffix _n<k> in the file names.
include(joinpath(@__DIR__, "upair_check.jl"))

function gpair_setup(V)
    M = V.M
    G = DV.grid_templates(M, V.P.E.sys)
    GN = DV.gas_nodes(M, V.kg, V.gas)
    ru = [DV.RUnit(q, V.snode[q]) for q in V.obsq if (V.scar[q] == "PHS" || M.sh[q] >= V.cfg.storage_long_hours) &&
          minimum(V.ks[:, q]) * M.sh[q] / M.Δt >= 1.0]
    return (; G, GN, ru)
end

mutable struct Tally
    draws::Int; held::Int; moved::Float64; sample::Vector{Float32}; walls::Vector{Int}; t::Vector{Float64}
end
Tally() = Tally(0, 0, 0.0, Float32[], zeros(Int, length(DV.WALLS)), Float64[])
function add!(a::Tally, draws, held, moved, sample, walls)
    a.draws += draws; a.held += held; a.moved += moved; append!(a.sample, sample); a.walls .+= walls
end

function gpair_run(V, G_, arm::String, name::String, minutes, maxsw, outdir; seed=5)
    S = deepcopy(V.S); T = V.M.T; C = V.C
    full = startswith(arm, "F")
    kinds, free = occursin("K", arm), endswith(arm, "KF")
    moves = endswith(arm, "R") || free ? ("upair", "rupair", "gpair") : ("upair", "gpair")
    ndraw_g = parse(Int, get(ENV, "GPAIR_NDRAW", string(length(G_.GN.nodes))))
    ru_own = [DV.RUnit(u.q, u.n) for u in V.units]
    orng = [MersenneTwister(4000seed + c) for c in 1:C]
    pl = full ? V.pl((DV.FAMILIES_FAST..., :slevel)) : nothing
    st = full ? flat_of(V, S) : nothing
    g = full ? DV.guard_zeros(C, length(pl.fams)) : nothing
    drng = MersenneTwister(collect(reinterpret(UInt32, [UInt64(seed)])))
    urng = [MersenneTwister(1000seed + n) for n in 1:V.M.N]
    crng = [MersenneTwister(2000seed + c) for c in 1:C]
    grng = [MersenneTwister(3000seed + c) for c in 1:C]
    tl = Dict(m => Tally() for m in ("upair", "rupair", "gpair"))
    Ls, Ks, scs, tfam, mism = Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Float64[], Float64[]
    function record!(sw)
        r, parts = DV.cost_parts(V.M, S)
        L, K, sc = observe_upair(V, S, parts)
        push!(Ls, L); push!(Ks, K); push!(scs, sc)
        fmt(x) = join((@sprintf("%.3f", v) for v in x), " ")
        col(n) = sc[:, findfirst(==(n), SCNAMES)]
        k104 = K[:, findfirst(==(104), V.obsq)]
        @printf("sw %4d | Khyd %s | Lhyd %s | Kphs %s | Lphs %s | K104 %s | exph %s | op %s | dump %s | t %s\n", sw, fmt(sys(K, V, "hydro")),
                fmt(sys(L, V, "hydro")), fmt(sys(K, V, "PHS")), fmt(sys(L, V, "PHS")), fmt(k104), fmt(col("export_plus_halves_TWh")),
                join((@sprintf("%.5g", v) for v in col("op")), " "), join((@sprintf("%.4g", v) for v in col("dump_MWh")), " "),
                join((@sprintf("%s %.2f", m, isempty(tl[m].t) ? 0.0 : tl[m].t[end]) for m in moves), " ") *
                (isempty(tfam) ? "" : @sprintf(" fam %.1f", tfam[end])))
        flush(stdout)
        return r
    end
    function save()
        ML.atomic_write(joinpath(outdir, "$(name)_$(arm).h5")) do tmp
            ML.HDF5.h5open(tmp, "w") do f
                f["L"] = cat(Ls...; dims=3); f["K"] = cat(Ks...; dims=3); f["scalars"] = cat(scs...; dims=3)
                f["scalar_names"] = SCNAMES
                f["unit_column"] = V.obsq; f["unit_carrier"] = [V.scar[q] for q in V.obsq]; f["unit_node"] = [V.snode[q] for q in V.obsq]
                f["unit_E_TWh"] = [V.ks[1, q] * V.M.sh[q] / 1e6 for q in V.obsq]
                f["unit_site"] = Int[any(u.q == q for u in V.units) for q in V.obsq]
                f["t_families"] = tfam; f["dcost_mismatch"] = mism
                f["wall_names"] = collect(DV.WALLS)
                for m in moves
                    a = tl[m]
                    f["$m/t"] = a.t; f["$m/draws"] = a.draws; f["$m/held"] = a.held; f["$m/moved_MWh_sum"] = a.moved
                    f["$m/moved_MWh_median"] = isempty(a.sample) ? 0.0 : Float64(median(a.sample)); f["$m/walls"] = a.walls
                end
            end
        end
        write_opmix_snapshot(joinpath(outdir, "$(name)_$(arm)_state.h5"), S, Dict("sweeps" => length(Ls) - 1))
    end
    record!(0)
    t0 = time()
    for sw in 1:maxsw
        if full
            t1 = time()
            st, g = DV.run_sweeps_g(st, g, pl.cp, pl.sp, pl.k, pl.dev, 1, drng, Val(pl.fams))
            DV.unflat!(S, st)
            push!(tfam, time() - t1)
        end
        r0, p0 = DV.cost_parts(V.M, S)
        r = copy(r0); dc = zeros(C)
        for m in moves
            t1 = time()
            if m == "upair" && kinds
                x = DV.rupair_sweep!(S.θ, S.u, S.e, S.ω, r, V.M, V.ks, V.kg, G_.G, G_.GN, ru_own, V.P.βv, orng; ndraw=T,
                                     follow=:own, kinds=true)
                push!(tl[m].t, time() - t1)
                add!(tl[m], x.draws, x.held, x.moved, x.sample, x.walls)
            elseif m == "upair"
                x = DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, urng; ndraw=T, keep=101)
                push!(tl[m].t, time() - t1)
                add!(tl[m], sum(x.draws), sum(x.guarded), sum(x.moved), reduce(vcat, x.sample), zeros(Int, length(DV.WALLS)))
            else
                x = m == "rupair" ?
                    DV.rupair_sweep!(S.θ, S.u, S.e, S.ω, r, V.M, V.ks, V.kg, G_.G, G_.GN, G_.ru, V.P.βv, crng; ndraw=T,
                                     follow=free ? :free : :same, kinds=free) :
                    DV.gpair_sweep!(S.θ, S.u, S.ω, r, V.M, G_.G, G_.GN, V.P.βv, grng; ndraw=ndraw_g, kinds)
                push!(tl[m].t, time() - t1)
                add!(tl[m], x.draws, x.held, x.moved, x.sample, x.walls)
            end
            dc .+= x.dcost
        end
        rn, pn = DV.cost_parts(V.M, S)
        push!(mism, maximum(abs.((pn.op .- p0.op) .- dc)))
        maximum(abs.(rn .- r)) < 1e-3 || error("residual cache drifted: $(maximum(abs.(rn .- r)))")
        full && (st = flat_of(V, S))
        record!(sw)
        done = time() - t0 > 60minutes || sw == maxsw
        (sw % max(5, sw ÷ 20) == 0 || done) && save()
        done && break
    end
    for m in moves
        a = tl[m]
        @printf("%-6s %.2f s/sweep; energy per draw mean %.0f MWh, median %.0f MWh; box-guarded %.4f; walls (sampled sides) %s\n", m,
                mean(a.t), a.moved / a.draws, isempty(a.sample) ? 0.0 : median(a.sample), a.held / a.draws,
                m == "upair" && !kinds ? "-" : join(("$(DV.WALLS[i]) $(round(a.walls[i] / max(sum(a.walls), 1); digits=3))" for i in eachindex(DV.WALLS)), ", "))
    end
    @printf("done: %d sweeps, cost bookkeeping mismatch max %.3g EUR\n", length(Ls) - 1, maximum(mism))
end

if abspath(PROGRAM_FILE) == @__FILE__
    start, arm, minutes = ARGS[1], ARGS[2], parse(Float64, ARGS[3])
    maxsw = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1000
    outdir = length(ARGS) >= 5 ? ARGS[5] : "results/gpair"
    mkpath(outdir)
    suffix = haskey(ENV, "GPAIR_NDRAW") ? "_n" * ENV["GPAIR_NDRAW"] : ""
    if endswith(start, ".h5")
        V = upair_setup("ctrl"); read_opmix_snapshot!(start, V.S) === nothing && error("no state $start")
        name = replace(basename(start), ".h5" => "")
    else
        V = upair_setup(start); name = start
    end
    G_ = gpair_setup(V)
    println("start $start arm $arm: T = $(V.M.T), N = $(V.M.N), gas nodes $(length(G_.GN.nodes)), upair units $(length(V.units)), ",
            "rupair units $(length(G_.ru)); threads $(Threads.nthreads())")
    gpair_run(V, G_, arm, name * suffix, minutes, maxsw, outdir)
end
