# What holds the hydro contrast below the benchmark: one group of variables of a source state is put into the target
# state, each node's gas unit covering the change of the node's demand (unit rule; what the clamped output cannot cover
# goes into the residual), then `:upair` only. Groups: flows (angles and links), flows_half (only the change of their
# half-year means), nongas (non-gas dispatchable units), store (PHS, H2, batteries), resid (the gas takes the difference of
# the residuals: dump = curtailment against gas), hydro (the hydro trajectories themselves).
#   nice -n 19 julia --project=device -t 4 device/scripts/group_transplant.jl [SWEEPS]
include(joinpath(@__DIR__, "upair_check.jl"))

"Node demand components (C, T, N) of state S: net outflow (lines, links), non-gas generation, other storage load, residual."
function node_parts(V, S)
    M = V.M
    out = DV.tmulT(DV.tmul(S.θ, M.Dl) .* reshape(M.lb, 1, 1, :), M.Dl)
    uu = clamp.(S.u, -1.0, 1.0) .* reshape(M.kcap, 1, 1, :)
    out = out .+ DV.tmul(uu, M.K0) .- DV.tmul(uu, M.K1)
    gas = Set(values(V.gas))
    ng = [g for g in 1:size(M.G, 1) if !(g in gas)]
    gen = zeros(size(out))
    for g in ng
        n = V.gnode[g]
        for c in 1:V.C, t in 1:M.T
            gen[c, t, n] += M.gav[g] * V.kg[c, g] * clamp(S.ω[c, t, g], 0.0, 1.0)
        end
    end
    stor = zeros(size(out))
    T = M.T
    for q in axes(S.e, 3)
        V.scar[q] == "hydro" && continue
        n = V.snode[q]
        for c in 1:V.C, t in 1:T
            d = DV.soc_d(M.Δt, S.e[c, t, q], S.e[c, mod1(t + 1, T), q], M.sh[q], M.sqt[q])
            stor[c, t, n] += DV.soc_j(d, V.ks[c, q], M.sηin[q], M.sηout[q])
        end
    end
    return (; out, gen, stor, r=DV.cost_parts(M, S)[1], ng)
end

"The gas unit of every node takes the change dem (C, T, N) of its demand (utilization not clamped: the invariant is kept)."
function cover!(V, S, dem)
    for (n, g) in V.gas, c in 1:V.C, t in 1:V.M.T
        S.ω[c, t, g] += dem[c, t, n] / (V.M.gav[g] * V.kg[c, g])
    end
end

"Put the groups of `groups` from Src into S; returns (TWh of |demand change| handed to the gas, TWh of it in the residual)."
function transplant_groups!(V, S, Src, groups)
    M = V.M; T = M.T; h = T ÷ 2
    a, b = node_parts(V, S), node_parts(V, Src)
    r0 = a.r
    dem = zeros(size(a.out))
    θ0, u0 = copy(S.θ), copy(S.u)
    if "flows" in groups
        S.θ .= Src.θ; S.u .= Src.u
        dem .+= b.out .- a.out
    end
    if "flows_half" in groups
        for rng in (1:h, h+1:T)
            S.θ[:, rng, :] .+= mean(Src.θ[:, rng, :]; dims=2) .- mean(θ0[:, rng, :]; dims=2)
            S.u[:, rng, :] .+= mean(Src.u[:, rng, :]; dims=2) .- mean(u0[:, rng, :]; dims=2)
        end
        dem .+= node_parts(V, S).out .- a.out
    end
    if "nongas" in groups
        S.ω[:, :, a.ng] .= Src.ω[:, :, a.ng]
        dem .-= b.gen .- a.gen
    end
    if "store" in groups
        for q in axes(S.e, 3)
            V.scar[q] == "hydro" || (S.e[:, :, q] .= Src.e[:, :, q])
        end
        dem .+= b.stor .- a.stor
    end
    "resid" in groups && (dem .-= b.r .- a.r)
    cover!(V, S, dem)
    "hydro" in groups && transplant!(S, Src, V, 1:V.C)
    r1 = DV.cost_parts(M, S)[1]
    want = "resid" in groups ? b.r .- a.r : zero(r0)        # the residual change asked for
    "hydro" in groups && (want = zero(r0))
    Δt = M.Δt / 1e6 / V.C
    return sum(abs, dem) * Δt, sum(abs, r1 .- r0 .- want) * Δt
end

function transplant!(S, Src, V, chains)                     # hydro trajectories, as upair_transplant.jl
    M = V.M; T = M.T
    for u in V.units
        V.scar[u.q] == "hydro" || continue
        ps = DV.upair_params(M, V.ks, V.kg, u.q, u.g, u.n)
        esrc = Src.e[:, :, u.q]
        for c in 1:V.C
            p = ps[c]
            jold = [DV.upair_load(p, S.e[c, t, u.q], S.e[c, mod1(t + 1, T), u.q]) for t in 1:T]
            jnew = [DV.upair_load(p, esrc[chains[c], t], esrc[chains[c], mod1(t + 1, T)]) for t in 1:T]
            S.ω[c, :, u.g] .+= (jnew .- jold) ./ p.κg
            S.e[c, :, u.q] .= esrc[chains[c], :]
        end
    end
end

"upair only for nsw sweeps; prints and returns the mean hydro and unit-104 contrast over sweeps > nsw/5."
function follow(V, S, name, nsw; units=V.units)
    rngs = [MersenneTwister(77 + n) for n in 1:V.M.N]
    hy = [findfirst(==(q), V.obsq) for q in V.obsq if V.scar[q] == "hydro"]; i104 = findfirst(==(104), V.obsq)
    r = copy(DV.cost_parts(V.M, S)[1])
    Ks, K4 = Vector{Float64}[], Vector{Float64}[]
    first_ = Float64[]
    for sw in 0:nsw
        sw > 0 && DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, units, V.P.βv, rngs; ndraw=V.M.T)
        if sw == 0 || sw > nsw ÷ 5 || sw in (1, 2, 5)
            _, K, _ = observe_upair(V, S, DV.cost_parts(V.M, S)[2])
            k = [sum(K[c, hy]) for c in 1:V.C]
            sw == 0 && (first_ = k)
            sw > nsw ÷ 5 && (push!(Ks, k); push!(K4, K[:, i104]))
            sw in (1, 2, 5) && @printf("      %s sw %d: %s\n", name, sw, join((@sprintf("%.3f", x) for x in k), " "))
        end
    end
    m = mean(Ks); m4 = mean(K4)
    @printf("  %-22s start %s | mean sw>%d Khyd %s (all %.3f) | K104 %s (all %.3f)\n", name,
            join((@sprintf("%6.2f", x) for x in first_), " "), nsw ÷ 5, join((@sprintf("%.3f", x) for x in m), " "), mean(m),
            join((@sprintf("%.3f", x) for x in m4), " "), mean(m4))
    flush(stdout)
    return mean(m), mean(m4)
end

function group_case(V, tname, target, source, groups, nsw; hydro_only=false, save=nothing)
    S = deepcopy(V.S); read_opmix_snapshot!(target, S) === nothing && error("no state $target")
    Src = deepcopy(V.S); read_opmix_snapshot!(source, Src) === nothing && error("no state $source")
    d, clip = transplant_groups!(V, S, Src, groups)
    name = tname * "+" * (isempty(groups) ? "none" : join(groups, "+")) * (hydro_only ? " (hydro upair only)" : "")
    @printf("%s: gas asked to cover %.1f TWh (sum of |changes| per chain), of it %.2f TWh into the residual\n", name, d, clip)
    units = hydro_only ? [u for u in V.units if V.scar[u.q] == "hydro"] : V.units
    follow(V, S, name, nsw; units)
    save === nothing || write_opmix_snapshot(save, S, Dict("sweeps" => nsw))
end

"Capacities and weather of the two snapshots: the snapshots hold no capacities, so the check is on the run configurations."
function check_same_problem()
    a, b = (TOML_ = ML.load_config("$H23/H23-t40_24h_$(x)/config.toml") for x in ("ctrl-3659492_1", "traj-3659492_2"))
    same = [(f, getfield(a, f) == getfield(b, f)) for f in (:data, :weather_year, :levels, :init, :basis, :measure, :nchains)]
    println("run configurations ctrl vs traj: ", all(last, same) ? "same data, year, levels, init, basis, measure, chains" : same)
end

if abspath(PROGRAM_FILE) == @__FILE__
    nsw = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 100
    V = upair_setup("ctrl")
    check_same_problem()
    C_, T_ = SNAPS["ctrl"], SNAPS["traj"]
    for g in (String[], ["flows"], ["flows_half"], ["nongas"], ["store"], ["resid"], ["flows", "nongas", "store", "resid"], ["hydro"])
        group_case(V, "ctrl<-traj", C_, T_, g, nsw)
    end
    group_case(V, "ctrl<-traj", C_, T_, ["store"], nsw; hydro_only=true)
end
