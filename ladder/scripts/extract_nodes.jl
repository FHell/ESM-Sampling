# Extract one-node problems (rung R3r) from a real 40-node operation-mixing state (campaign H23, control run): one
# TOML file per node with a large hydro reservoir, everything outside the node held at the state.
#   julia --project=. ladder/scripts/extract_nodes.jl RUNDIR OUTDIR CACHEDIR [chain=1]
# RUNDIR holds config.toml and snapshot.h5 (read only). CACHEDIR takes the weather model cache.
# Root project only (no Reactant): the residual is rebuilt as device/src/core.jl `cost_parts` defines it, and checked:
# at beta_v the state's residual must be tiny at every node and step.
import ESMSampling
import TOML
using HDF5, Random, Statistics, Printf
const ML = ESMSampling
include(joinpath(@__DIR__, "..", "..", "scripts", "mixing", "opmix_problem.jl"))

hinge(U, V, sL, u) = begin
    n = length(U)
    u >= U[n] && return V[n] + sL * (u - U[n])
    j = searchsortedlast(U, u)
    j = clamp(j, 1, n - 1)
    V[j] + (V[j+1] - V[j]) / (U[j+1] - U[j]) * (u - U[j])
end

function main(rundir, outdir, cachedir, c=1)
    cfg = ML.load_config(joinpath(rundir, "config.toml"))
    cfg.cache_dir = cachedir
    cfg.cache_mirror = ""
    cfg.init = "heuristic"
    pr = opmix_problem(cfg, "heuristic")
    P, s0 = pr.P, pr.s0
    E = P.E
    sys = E.sys
    L = ML.nlevels(P) - 1
    lv, lk = P.lv[L+1], P.lk[L+1]
    T, N = lv.T, sys.N
    Δt = Float64(lv.h)
    θ, ω, e, ul = h5open(joinpath(rundir, "snapshot.h5"), "r") do f
        read(f["theta"]), read(f["omega"]), read(f["e"]), read(f["u"])
    end
    K(f) = vec(ML.nodevals(s0.k, lk, E.kspecs, f))
    gi = [(a, i) for (a, g) in enumerate(E.gens) if g.vf > 0 for i in eachindex(g.bus)]
    si = [(a, i) for (a, s) in enumerate(E.stors) for i in eachindex(s.bus)]
    cap(g, i) = g.kf > 0 ? clamp(K(g.kf)[i], E.kspecs[g.kf].lo[i], E.kspecs[g.kf].hi[i]) : g.kfix[i]
    scap(st, i) = st.kf > 0 ? clamp(K(st.kf)[i], E.kspecs[st.kf].lo[i], E.kspecs[st.kf].hi[i]) : st.kfix[i]
    # load minus renewables at a step length h (MW, node x step), from the data series of the year
    function dnet_at(h)
        lvh = ML.Layout(E.vspecs, N, h)
        W = ML.datamapped(E, ML.historical_weather(E, lvh, cfg.weather_year))
        dn = max.(W[1], 0.0)
        for g in E.gens
            g.vf == 0 || continue
            A = g.wf > 0 ? clamp.(W[g.wf], 0.0, 1.0) : repeat(g.avail, 1, size(dn, 2))
            for i in eachindex(g.bus)
                kv = cap(g, i)
                @views dn[g.bus[i], :] .-= A[i, :] .* kv
            end
        end
        return dn
    end
    # the state's own dnet (model coordinates of the year), as the device uses it
    Xn = ML.weather_nodes(P.W, L, s0.xs[end])
    dn = max.(Xn[1], 0.0)
    for g in E.gens
        g.vf == 0 || continue
        A = g.wf > 0 ? clamp.(Xn[g.wf], 0.0, 1.0) : repeat(g.avail, 1, T)
        for i in eachindex(g.bus)
            @views dn[g.bus[i], :] .-= A[i, :] .* cap(g, i)
        end
    end
    d24 = dnet_at(24)
    @printf("dnet: data series vs model coordinates at %g h: max |diff| %.3g MW (max |dnet| %.3g)\n", Δt, maximum(abs, d24 .- dn), maximum(abs, dn))
    # lines and links
    nl = length(sys.line_s)
    LT = E.lines
    other = copy(dn)                           # N x T, everything in the balance except own units and hydro
    for t in 1:T, l in 1:nl
        a, b = sys.line_bus0[l], sys.line_bus1[l]
        fl = (θ[c, t, a] - θ[c, t, b]) * sys.line_b[l]
        u = abs(fl) / sys.line_s[l]
        loss = LT.α[l] * sys.line_s[l]^2 * hinge(LT.U, LT.L, LT.sL, u)
        other[a, t] += fl + 0.5 * loss
        other[b, t] += -fl + 0.5 * loss
    end
    for t in 1:T, l in eachindex(sys.link_cap)
        y = clamp(ul[c, t, l], -1.0, 1.0)
        x = y * sys.link_cap[l]
        η = E.link_eta[l]
        other[sys.link_bus0[l], t] += x + (1 - η) * max(-x, 0.0)
        other[sys.link_bus1[l], t] += -x + (1 - η) * max(x, 0.0)
    end
    hydro = Int[]
    jst = zeros(length(si), T)                 # storage load (MW; positive = charging)
    for (q, (a, i)) in enumerate(si)
        st = E.stors[a]
        ks, h = scap(st, i), st.hours[i]
        for t in 1:T
            ec, ec1 = clamp(e[c, t, q], 0.0, 1.0), clamp(e[c, mod1(t + 1, T), q], 0.0, 1.0)
            d = h * (ec1 - ec) / Δt - st.qt[i]
            pc = d >= 0 ? (st.eta_in[i] > 0 ? d / st.eta_in[i] : 0.0) : 0.0
            mc = d >= 0 ? 0.0 : min(-d * st.eta_out[i], 1.0)
            jst[q, t] = ks * (pc - mc)
        end
        if st.carrier == "hydro"
            push!(hydro, q)
        else
            @views other[st.bus[i], :] .+= jst[q, :]
        end
    end
    # the residual of the state: other + hydro load - dispatch
    r = copy(other)
    for q in hydro
        a, i = si[q]
        @views r[E.stors[a].bus[i], :] .+= jst[q, :]
    end
    out = zeros(length(gi), T)
    for (j, (a, i)) in enumerate(gi)
        g = E.gens[a]
        out[j, :] .= g.avail[i] * cap(g, i) .* clamp.(ω[c, :, j], 0.0, 1.0)
        @views r[g.bus[i], :] .-= out[j, :]
    end
    @printf("residual of the snapshot state, chain %d: max |r| %.3g MW, mean |r| %.3g MW, max load %.3g MW\n",
            c, maximum(abs, r), mean(abs, r), maximum(dn))
    @printf("residual: shed (r>0) mean %.3g MW, max %.3g; dump (r<0) mean %.3g MW, max %.3g; system shed %.4g MWh, dump %.4g MWh\n", mean(max.(r, 0)), maximum(r), mean(max.(-r, 0)), -minimum(r), Δt * sum(max.(r, 0)), Δt * sum(max.(-r, 0)))
    βv = P.βv
    @printf("beta_v = %.4g per EUR, dt = %g h, c_shed %g, c_dump %g EUR/MWh\n", βv, Δt, E.c_shed, E.c_dump)
    fine = Dict(h => dnet_at(h) for h in (24, 6, 1))
    mkpath(outdir)
    E_of(q) = (a = si[q][1]; i = si[q][2]; st = E.stors[a]; scap(st, i) * st.hours[i] / 1e3)
    for q in sort(hydro; by=q -> -E_of(q))
        a, i = si[q]
        st = E.stors[a]
        n = st.bus[i]
        ks, h = scap(st, i), st.hours[i]
        units = []
        for (j, (b, k)) in enumerate(gi)
            g = E.gens[b]
            g.bus[k] == n || continue
            kv = cap(g, k)
            kv * g.avail[k] > 1.0 || continue
            push!(units, Dict("carrier" => g.carrier, "cap_MW" => g.avail[k] * kv, "old_cap_MW" => g.avail[k] * min(g.k0[k], kv),
                              "mc" => g.mc[k], "mc_old" => g.mc0[k], "committable" => g.ucf > 0, "uc" => collect(g.uc)))
        end
        any(u -> u["carrier"] == "gas", units) || continue
        ks * h > 2e5 || continue
        # release of the state (MW, electrical), spill removed from the inflow uniformly
        rel = -jst[q, :]
        inflow_MW = st.qt[i] * ks * st.eta_out[i]
        @printf("unit %d node %d (%s): energy %.0f GWh el, power %.0f MW, inflow %.0f MW, mean release %.0f MW; units %s\n",
                q, n, sys.nodes[n], ks * h * st.eta_out[i] / 1e3, ks, inflow_MW, mean(rel),
                join([@sprintf("%s %.0f MW @%.2f%s", u["carrier"], u["cap_MW"], u["mc"], u["committable"] ? " uc" : "") for u in units], ", "))
        for hfine in (24, 6, 1)
            Tf = T * Int(Δt) ÷ hfine
            # the state's "other" fluxes per day plus the intraday anomaly of load minus renewables
            day(t) = div((t - 1) * hfine, Int(Δt)) + 1
            d = fine[hfine]
            r_ = Int(Δt) ÷ hfine
            dmean = [mean(@view d[n, (k-1)*r_+1:k*r_]) for k in 1:T]
            load = [other[n, day(t)] + d[n, t] - dmean[day(t)] for t in 1:Tf]
            open(joinpath(outdir, "node_q$(q)_T$(Tf).toml"), "w") do io
                TOML.print(io, Dict("unit" => q, "node" => n, "name" => sys.nodes[n], "T" => Tf, "dt_h" => hfine, "beta" => βv,
                                    "c_shed" => E.c_shed, "c_dump" => E.c_dump, "load_MW" => load, "units" => units,
                                    "hydro_power_MW" => ks, "hydro_energy_MWh" => ks * h * st.eta_out[i],
                                    "hydro_inflow_MW" => inflow_MW, "hydro_release_MW_state_mean" => mean(rel),
                                    "eta_out" => st.eta_out[i], "hydro_mc" => st.mc[i], "source" => rundir, "chain" => c))
            end
        end
    end
    return nothing
end

main(ARGS[1], ARGS[2], ARGS[3], length(ARGS) > 3 ? parse(Int, ARGS[4]) : 1)
