# What the slow tail of the far starts is: the saved far states of the `FG`/`FGR` arms (gpair_check.jl) against the
# equilibrated states of the same arms from ctrl and traj. Static diagnostics on the node arrays, nothing is sampled.
#   nice -n 19 julia --project=device -t 4 device/scripts/tail_diagnose.jl [DIR]
# TAIL_SETS=kinds (environment): the far states of the FGK and FGKF arms instead of those of FG/FGR.
# Per state set (mean over its chains; for the equilibrium set also the sd over its chains):
#   balance and cost terms; dump, shed and gas by month and node; storage level and half-year contrast by carrier;
#   "same step": dump at some node while gas burns at another. Bound 1: Σ_t min(dump_t, gas_t). Bound 2: the amount a
#     greedy sequence of exchanges (nearest pairs first, the DC transfer templates of :gpair) moves without raising any
#     line or link overload;
#   "across steps": dump at step a while gas burns at step b at the node of a storage unit that has room (rating, state
#     of charge): greedy per unit, the energy of dump it absorbs; "netshift": the same with the surplus and the gas of
#     every node that can reach the unit's node within the line limits (each unit on its own).
include(joinpath(@__DIR__, "gpair_check.jl"))

const DIR = length(ARGS) >= 1 ? ARGS[1] : "results/gpair"
const EQ = "equilibrium" => ["ctrl_FG", "ctrl_FGR", "traj_FG", "traj_FGR"]
const SETS = get(ENV, "TAIL_SETS", "first") == "kinds" ?
    [EQ, "far FG ~200" => ["far_FG_state_FG"], "far FGK ~100" => ["far_FGK"], "far FGK ~200" => ["far_FGK_state_FGK"],
     "far FGKF ~100" => ["far_FGKF"], "far FGKF ~200" => ["far_FGKF_state_FGKF"]] :
    [EQ, "far FG ~100" => ["far_FG"], "far FG ~200" => ["far_FG_state_FG"],
     "far FGR ~100" => ["far_FGR"], "far FGR ~200" => ["far_FGR_state_FGR"]]

gas_power(V, S, c, t, n) = V.M.gav[V.gas[n]] * V.kg[c, V.gas[n]] * clamp(S.ω[c, t, V.gas[n]], 0.0, 1.0)
load_of(V, S, c, t, q) = DV.soc_j(DV.soc_d(V.M.Δt, S.e[c, t, q], S.e[c, mod1(t + 1, V.M.T), q], V.M.sh[q], V.M.sqt[q]),
                                  V.ks[c, q], V.M.sηin[q], V.M.sηout[q])

"Greedy same-step exchange of one step: dump (MW by node) against gas (MW by node) within line and link room."
function greedy_step!(dump, gas, f, u, G, order)
    moved = 0.0
    for n in sortperm(dump; rev=true)
        dump[n] > 1.0 || break
        for m in order[n]
            gas[m] > 1.0 && m != n || continue
            cn, cm = G.cols[n][1], G.cols[m][1]
            t = min(dump[n], gas[m])
            @inbounds for e in eachindex(f)
                d = G.Df[e, cn] - G.Df[e, cm]
                abs(d) > 1e-9 || continue
                s = G.ls[e]
                t = min(t, d > 0 ? (max(s, f[e]) - f[e]) / d : (min(-s, f[e]) - f[e]) / d)
                t > 1e-6 || break
            end
            for k in eachindex(u)
                d = G.Du[k, cn] - G.Du[k, cm]
                d != 0 || continue
                t = min(t, d > 0 ? (max(1.0, u[k]) - u[k]) / d : (min(-1.0, u[k]) - u[k]) / d)
            end
            t > 1e-6 || continue
            @inbounds for e in eachindex(f); f[e] += t * (G.Df[e, cn] - G.Df[e, cm]); end
            for k in eachindex(u); u[k] += t * (G.Du[k, cn] - G.Du[k, cm]); end
            dump[n] -= t; gas[m] -= t; moved += t
            dump[n] > 1.0 || break
        end
    end
    return moved
end

"Greedy shift of one unit: (dump absorbed, gas saved) in MWh, within rating and state of charge."
function greedy_unit(V, S, c, q, dump, gas)
    M = V.M; T = M.T
    e = S.e[c, :, q]
    j = [load_of(V, S, c, t, q) for t in 1:T]
    ks, h, ηin, ηout, qt = V.ks[c, q], M.sh[q], M.sηin[q], M.sηout[q], M.sqt[q]
    jmax, jmin = ηin > 0 ? ks : 0.0, ηout > 0 ? -ks : 0.0
    d = [DV.soc_d(M.Δt, e[t], e[mod1(t + 1, T)], h, qt) for t in 1:T]
    jof(x) = DV.soc_j(x, ks, ηin, ηout)
    du = h / M.Δt                                           # change of d per unit of SoC
    dabs, gsav = 0.0, 0.0
    for a in 1:T
        dump[a] > 1.0 && j[a] < jmax - 1.0 || continue
        room = 1.0 - e[mod1(a + 1, T)]
        for k in 1:T-1
            b = mod1(a + k, T)
            k > 1 && (room = min(room, 1.0 - e[b]))
            room > 1e-9 || break
            gas[b] > 1.0 && j[b] > jmin + 1.0 || continue
            ok(t) = (xa = jof(d[a] + du * t) - j[a]; xb = jof(d[b] - du * t) - j[b];
                     xa <= dump[a] + 1e-9 && -xb <= gas[b] + 1e-9 && j[a] + xa <= jmax + 1e-6 && j[b] + xb >= jmin - 1e-6)
            lo, hi = 0.0, room
            ok(hi) && (lo = hi)
            for _ in 1:30
                lo == hi && break
                mid = (lo + hi) / 2
                ok(mid) ? (lo = mid) : (hi = mid)
            end
            lo > 1e-10 || continue
            xa, xb = jof(d[a] + du * lo) - j[a], jof(d[b] - du * lo) - j[b]
            xa > 0 && -xb > 0 || continue
            d[a] += du * lo; d[b] -= du * lo; j[a] += xa; j[b] += xb
            dump[a] -= xa; gas[b] += xb
            dabs += xa * M.Δt; gsav -= xb * M.Δt
            for i in 1:k
                e[mod1(a + i, T)] += lo
            end
            room -= lo
            dump[a] > 1.0 && j[a] < jmax - 1.0 || break
        end
    end
    return dabs, gsav
end

"Surplus (or gas output) of all nodes that can reach node n at one step without raising an overload, nearest first (MW)."
function reach(amount, f, u, G, order, n, toward)          # toward = +1: surplus shipped to n; −1: gas at others replaced from n
    tot = 0.0
    for m in order[n]
        amount[m] > 1.0 || continue
        if m == n
            tot += amount[m]; continue
        end
        cn, cm = G.cols[n][1], G.cols[m][1]
        a, b = toward > 0 ? (cm, cn) : (cn, cm)                  # production end a ships to b
        t = amount[m]
        for e in eachindex(f)
            d = G.Df[e, a] - G.Df[e, b]
            abs(d) > 1e-9 || continue
            s = G.ls[e]
            t = min(t, d > 0 ? (max(s, f[e]) - f[e]) / d : (min(-s, f[e]) - f[e]) / d)
            t > 1e-6 || break
        end
        for k in eachindex(u)
            d = G.Du[k, a] - G.Du[k, b]
            d != 0 || continue
            t = min(t, d > 0 ? (max(1.0, u[k]) - u[k]) / d : (min(-1.0, u[k]) - u[k]) / d)
        end
        t > 1e-6 || continue
        for e in eachindex(f); f[e] += t * (G.Df[e, a] - G.Df[e, b]); end
        for k in eachindex(u); u[k] += t * (G.Du[k, a] - G.Du[k, b]); end
        tot += t
    end
    return tot
end

function measure(V, G, order, S, c)
    M = V.M; T = M.T; N = M.N
    r, parts = DV.cost_parts(M, S)
    Δt = M.Δt
    out = Dict{String,Any}()
    for k in (:op, :gen, :storage, :penalty)
        out[String(k)] = getfield(parts, k)[c] / 1e10
    end
    out["shed_TWh"] = parts.shed[c] / 1e6; out["dump_TWh"] = parts.dump[c] / 1e6
    dump = [max(-r[c, t, n], 0.0) for t in 1:T, n in 1:N]
    shed = [max(r[c, t, n], 0.0) for t in 1:T, n in 1:N]
    gas = [haskey(V.gas, n) ? gas_power(V, S, c, t, n) : 0.0 for t in 1:T, n in 1:N]
    out["gas_TWh"] = sum(gas) * Δt / 1e6
    month = [min(12, 1 + (t - 1) * 12 ÷ T) for t in 1:T]
    for (nm, X) in (("dump", dump), ("gas", gas))
        out["$(nm)_month"] = [sum(X[month .== m, :]) * Δt / 1e6 for m in 1:12]
        out["$(nm)_node"] = vec(sum(X; dims=1)) .* Δt ./ 1e6
        out["$(nm)_cells"] = X .* Δt ./ 1e6
    end
    # storage by carrier and unit
    h = T ÷ 2
    for cr in ("hydro", "PHS", "H2", "battery")
        qs = [q for q in eachindex(V.snode) if V.scar[q] == cr]
        isempty(qs) && continue
        E = [V.ks[c, q] * M.sh[q] / 1e6 for q in qs]
        ec = clamp.(S.e[c, :, qs], 0.0, 1.0)
        out["$(cr)_L"] = sum(E .* vec(mean(ec; dims=1)))
        out["$(cr)_K"] = sum(E .* vec(mean(ec[1:h, :]; dims=1) .- mean(ec[h+1:T, :]; dims=1)))
        out["$(cr)_Kunit"] = E .* vec(mean(ec[1:h, :]; dims=1) .- mean(ec[h+1:T, :]; dims=1))
        out["$(cr)_charged"] = sum(max(load_of(V, S, c, t, q), 0.0) for t in 1:T, q in qs) * Δt / 1e6
    end
    # same step
    out["same_bound"] = sum(min(sum(@view dump[t, :]), sum(@view gas[t, :])) for t in 1:T) * Δt / 1e6
    out["same_node"] = sum(min.(dump, gas)) * Δt / 1e6
    mv = 0.0
    for t in 1:T
        f = [G.lb[e] * (S.θ[c, t, G.bus0[e]] - S.θ[c, t, G.bus1[e]]) for e in eachindex(G.lb)]
        mv += greedy_step!(dump[t, :], gas[t, :], f, S.u[c, t, :], G, order)
    end
    out["same_dc"] = mv * Δt / 1e6
    # across steps at the unit's node (each unit on its own, against the node's dump and gas)
    for cr in ("hydro", "PHS", "H2", "battery")
        tot = 0.0
        for q in eachindex(V.snode)
            V.scar[q] == cr && V.ks[c, q] > 1.0 || continue
            n = V.snode[q]
            tot += greedy_unit(V, S, c, q, dump[:, n], gas[:, n])[1]
        end
        out["shift_$cr"] = tot / 1e6
    end
    # across steps through the network: the surplus and the gas of every node that can reach the unit's node
    fl = [[G.lb[e] * (S.θ[c, t, G.bus0[e]] - S.θ[c, t, G.bus1[e]]) for e in eachindex(G.lb)] for t in 1:T]
    for cr in ("hydro", "PHS")
        units = [q for q in eachindex(V.snode) if V.scar[q] == cr && V.ks[c, q] > 1.0 && length(G.cols[V.snode[q]]) == 1]
        tot = 0.0
        for q in units
            n = V.snode[q]
            dr = [reach(dump[t, :], copy(fl[t]), S.u[c, t, :], G, order, n, 1) for t in 1:T]
            gr = [reach(gas[t, :], copy(fl[t]), S.u[c, t, :], G, order, n, -1) for t in 1:T]
            tot += greedy_unit(V, S, c, q, dr, gr)[1]
        end
        out["netshift_$cr"] = tot / 1e6
    end
    return out
end

function main()
    V = upair_setup("ctrl")
    G = gpair_setup(V).G
    N = V.M.N
    order = [sortperm([length(G.cols[m]) == 1 && length(G.cols[n]) == 1 ? sum(abs2, G.Df[:, G.cols[n][1]] .- G.Df[:, G.cols[m][1]]) : Inf
                       for m in 1:N]) for n in 1:N]
    res = Dict{String,Vector{Any}}()
    for (label, names) in SETS
        res[label] = Any[]
        for nm in names
            S = deepcopy(V.S)
            read_opmix_snapshot!(joinpath(DIR, "$(nm)_state.h5"), S) === nothing &&
                error("no state for $nm")
            for c in 1:V.C
                push!(res[label], measure(V, G, order, S, c))
            end
        end
        println("measured ", label); flush(stdout)
    end
    eq = res["equilibrium"]
    labels = first.(SETS)
    M_(l, k) = mean(x[k] for x in res[l])
    sd(k) = std([x[k] for x in eq])
    println("\n# scalars (mean over chains; eq sd over 16 chains). op, gen, storage, penalty in 1e10 EUR, the rest TWh")
    @printf("%-16s %12s %9s %s\n", "quantity", "eq", "eq sd", join((@sprintf("%13s", l) for l in labels[2:end])))
    keys_ = ["op", "gen", "storage", "penalty", "dump_TWh", "shed_TWh", "gas_TWh", "same_bound", "same_dc", "same_node",
             "shift_hydro", "shift_PHS", "shift_H2", "shift_battery", "netshift_hydro", "netshift_PHS"]
    for cr in ("hydro", "PHS", "H2", "battery"), s in ("L", "K", "charged")
        haskey(eq[1], "$(cr)_$s") && push!(keys_, "$(cr)_$s")
    end
    for k in keys_
        haskey(eq[1], k) || continue
        @printf("%-16s %12.4f %9.4f %s\n", k, M_("equilibrium", k), sd(k), join((@sprintf("%13.4f", M_(l, k)) for l in labels[2:end])))
    end
    for q in ("dump", "gas")
        println("\n# $q by month, TWh: equilibrium, then the excess of each far set")
        @printf("%-13s %s\n", "eq", join((@sprintf("%7.2f", x) for x in M_("equilibrium", "$(q)_month"))))
        for l in labels[2:end]
            @printf("%-13s %s\n", l, join((@sprintf("%7.2f", x) for x in M_(l, "$(q)_month") .- M_("equilibrium", "$(q)_month"))))
        end
        println("# $q excess by node: share of the positive excess in the top 1 / 3 / 10 nodes and top nodes (TWh, eq TWh); sum of negative")
        for l in labels[2:end]
            d = M_(l, "$(q)_node") .- M_("equilibrium", "$(q)_node")
            p = sort(max.(d, 0.0); rev=true); s = sum(p)
            top = sortperm(d; rev=true)[1:5]
            @printf("%-13s +%.2f TWh, top1 %.2f top3 %.2f top10 %.2f; negative %.2f; nodes %s\n", l, s, p[1] / s, sum(p[1:3]) / s,
                    sum(p[1:10]) / s, sum(min.(d, 0.0)),
                    join((@sprintf("%d:%+.2f(%.2f)", n, d[n], M_("equilibrium", "$(q)_node")[n]) for n in top), " "))
        end
        println("# $q excess by (step, node) cell: share of the positive excess in the largest 1% / 10% of cells; share that falls on cells with eq $q = 0")
        for l in labels[2:end]
            e0 = M_("equilibrium", "$(q)_cells")
            d = vec(M_(l, "$(q)_cells") .- e0)
            p = sort(max.(d, 0.0); rev=true); s = sum(p); k = length(p)
            @printf("%-13s top1%% %.2f top10%% %.2f; on eq-zero cells %.2f\n", l, sum(p[1:k÷100]) / s, sum(p[1:k÷10]) / s,
                    sum(max(d[i], 0.0) for i in eachindex(d) if vec(e0)[i] < 1e-6; init=0.0) / s)
        end
    end
    for cr in ("hydro", "PHS", "H2", "battery")
        haskey(eq[1], "$(cr)_Kunit") || continue
        println("\n# $cr half-year contrast by unit: excess over equilibrium (TWh), largest five |excess|; Σ|excess|")
        for l in labels[2:end]
            d = M_(l, "$(cr)_Kunit") .- M_("equilibrium", "$(cr)_Kunit")
            qs = [q for q in eachindex(V.snode) if V.scar[q] == cr]
            top = sortperm(abs.(d); rev=true)[1:min(5, length(d))]
            @printf("%-13s Σ|d| %.3f, Σd %+.3f: %s\n", l, sum(abs, d), sum(d), join((@sprintf("q%d(n%d):%+.3f", qs[i], V.snode[qs[i]], d[i]) for i in top), " "))
        end
    end
end

main()
