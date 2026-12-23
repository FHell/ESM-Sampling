# Balance, pumped-hydro use and the node 29 bottleneck of the saved far states of the gpair arms against the equilibrated states
# (gpair_check.jl; docs/move_ladder.md §11). Static, nothing is sampled. Companion of tail_diagnose.jl.
#   nice -n 19 julia --project=device -t 4 device/scripts/tail_balance.jl [DIR] [PARTS]
# DIR: the directory with the <name>_state.h5 files (results/gpair); PARTS: comma list of balance, phs, node29 (all).
# Sets: eq (4 equilibrated runs), the far states of FG (~200 sweeps), FGK and FGKF (~100, ~200).
include(joinpath(@__DIR__, "gpair_check.jl"))
V = upair_setup("ctrl"); M = V.M; T = M.T
G = gpair_setup(V).G
load_of(S, c, t, q) = DV.soc_j(DV.soc_d(M.Δt, S.e[c, t, q], S.e[c, mod1(t + 1, T), q], M.sh[q], M.sqt[q]), V.ks[c, q], M.sηin[q], M.sηout[q])
const DIR = length(ARGS) >= 1 ? ARGS[1] : "results/gpair"
function states(names)
    out = []
    for nm in names
        S = deepcopy(V.S); read_opmix_snapshot!(joinpath(DIR, "$(nm)_state.h5"), S) === nothing && error(nm)
        push!(out, S)
    end
    out
end
sets = ["eq" => states(["ctrl_FG", "ctrl_FGR", "traj_FG", "traj_FGR"]), "FG200" => states(["far_FG_state_FG"]),
        "FGK100" => states(["far_FGK"]), "FGK200" => states(["far_FGK_state_FGK"]), "FGKF100" => states(["far_FGKF"]), "FGKF200" => states(["far_FGKF_state_FGKF"])]

const PARTS = length(ARGS) >= 2 ? split(ARGS[2], ",") : ["balance", "phs", "node29"]

function balance_part()
    carr = [V.P.E.gens[V.ix.gidx[g][1]].carrier for g in 1:size(M.G, 1)]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    kgc = V.kg
    res = Dict()
    for (l, ss) in sets
        acc = Dict{String,Float64}(); n_ = 0
        add(k, v) = (acc[k] = get(acc, k, 0.0) + v)
        for S in ss
            r = DV.cost_parts(M, S)[1]
            for c in 1:V.C
                n_ += 1
                dumpt = [sum(max.(-r[c, t, :], 0)) for t in 1:T]
                for g in eachindex(carr)
                    p = [M.gav[g] * kgc[c, g] * clamp(S.ω[c, t, g], 0, 1) for t in 1:T]
                    add("gen " * carr[g], sum(p) * M.Δt / 1e6)
                    carr[g] == "gas" || add("gen " * carr[g] * " at dump>0 at node", sum(p[t] for t in 1:T if r[c, t, gnode[g]] < 0; init=0.0) * M.Δt / 1e6)
                    add("over-box TWh " * carr[g], sum(abs(S.ω[c, t, g] - clamp(S.ω[c, t, g], 0, 1)) * M.gav[g] * kgc[c, g] for t in 1:T) * M.Δt / 1e6)
                end
                for q in eachindex(V.snode)
                    j = [load_of(S, c, t, q) for t in 1:T]
                    add("net load " * V.scar[q], sum(j) * M.Δt / 1e6)
                end
                add("dnet", sum(S.dnet[c, :, :]) * M.Δt / 1e6)
                add("dump-shed", -sum(r[c, :, :]) * M.Δt / 1e6)
            end
        end
        res[l] = Dict(k => v / n_ for (k, v) in acc)
    end
    println("balance, TWh: eq, then excess of FG200 FGK100 FGK200 FGKF100 FGKF200")
    for k in sort(collect(keys(res["eq"])))
        println(rpad(k, 40), join((@sprintf("%9.3f", v) for v in (res["eq"][k], (res[l][k] - res["eq"][k] for l in ("FG200", "FGK100", "FGK200", "FGKF100", "FGKF200"))...)), ""))
    end
    println("gas units' marginal cost and non-gas: ", unique([(carr[g], M.gmc[g]) for g in eachindex(carr)]) |> x -> sort(collect(Set((c, round(m; digits=0)) for (c, m) in x))))
end

function phs_part()
    qs = [q for q in eachindex(V.snode) if V.scar[q] == "PHS"]
    gas(S, c, t, n) = haskey(V.gas, n) ? M.gav[V.gas[n]] * V.kg[c, V.gas[n]] * clamp(S.ω[c, t, V.gas[n]], 0, 1) : 0.0
    res = Dict()
    for (l, ss) in sets
        ch = zeros(length(qs)); dumpn = zeros(length(qs)); gasn = zeros(length(qs)); n_ = 0
        bymonth = zeros(12); Kw = zeros(length(qs)); Lv = zeros(length(qs)); sat = zeros(length(qs))
        for S in ss
            r = DV.cost_parts(M, S)[1]
            for c in 1:V.C
                n_ += 1
                for (i, q) in enumerate(qs)
                    for t in 1:T
                        j = load_of(S, c, t, q)
                        ch[i] += max(j, 0) * M.Δt / 1e6
                        bymonth[min(12, 1 + (t - 1) * 12 ÷ T)] += max(j, 0) * M.Δt / 1e6
                        sat[i] += abs(j) > 0.9 * V.ks[c, q]
                    end
                    dumpn[i] += sum(max.(-r[c, :, V.snode[q]], 0)) * M.Δt / 1e6
                    gasn[i] += sum(gas(S, c, t, V.snode[q]) for t in 1:T) * M.Δt / 1e6
                    Lv[i] += mean(clamp.(S.e[c, :, q], 0, 1))
                end
            end
        end
        res[l] = (; ch=ch ./ n_, dumpn=dumpn ./ n_, gasn=gasn ./ n_, bymonth=bymonth ./ n_, L=Lv ./ n_, sat=sat ./ n_ ./ T)
    end
    println("PHS unit charged TWh: eq, then FG200 FGK100 FGK200 FGKF100 FGKF200 excess (units with |excess| > 0.05)")
    for (i, q) in enumerate(qs)
        d = [res[l].ch[i] - res["eq"].ch[i] for l in ("FG200", "FGK100", "FGK200", "FGKF100", "FGKF200")]
        maximum(abs.(d)) > 0.05 && println("q", q, " n", V.snode[q], " sh ", round(M.sh[q]; digits=1), " eq ", round(res["eq"].ch[i]; digits=3), " | ", join(round.(d; digits=3), " "))
    end
end

function node29_part()
    n = 29
    carr = [V.P.E.gens[V.ix.gidx[g][1]].carrier for g in 1:size(M.G, 1)]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    println("node 29: gens ", [(carr[g], round(M.gav[g] * V.kg[1, g])) for g in eachindex(carr) if gnode[g] == n],
        " storage ", [(V.scar[q], round(V.ks[1, q])) for q in eachindex(V.snode) if V.snode[q] == n])
    sys_ = V.P.E.sys
    lines = [e for e in eachindex(M.lb) if sys_.line_bus0[e] == n || sys_.line_bus1[e] == n]
    println("lines (other end, limit MW): ", [(sys_.line_bus0[e] == n ? sys_.line_bus1[e] : sys_.line_bus0[e], round(M.ls[e])) for e in lines])
    println("links: ", [(sys_.link_bus0[k], sys_.link_bus1[k], round(M.kcap[k])) for k in eachindex(M.kcap) if n in (sys_.link_bus0[k], sys_.link_bus1[k])])
    println("July (days 182-212) means over chains: residual(+shed) MW, demand-net MW, export MW, gas MW, line loading |f|/s, share of days each line at >0.99")
    for l in ("eq", "FG200", "FGKF200")
        ss = Dict(sets)[l]
        R = 0.0; E = 0.0; G_ = 0.0; D = 0.0; load = zeros(length(lines)); at = zeros(length(lines)); ex = zeros(length(lines)); k_ = 0
        for S in ss
            r = DV.cost_parts(M, S)[1]
            for c in 1:V.C, t in 182:212
                k_ += 1
                R += r[c, t, n]; D += S.dnet[c, t, n]
                G_ += sum(M.gav[g] * V.kg[c, g] * clamp(S.ω[c, t, g], 0, 1) for g in eachindex(carr) if gnode[g] == n && carr[g] == "gas")
                for (i, e) in enumerate(lines)
                    f = M.lb[e] * (S.θ[c, t, sys_.line_bus0[e]] - S.θ[c, t, sys_.line_bus1[e]])
                    out = sys_.line_bus0[e] == n ? f : -f
                    ex[i] += out; load[i] += abs(f) / M.ls[e]; at[i] += abs(f) > 0.99 * M.ls[e]
                end
            end
        end
        @printf("%-8s r %8.1f dnet %8.1f export %8.1f gas %6.1f | export by line %s | loading %s | at limit %s\n", l, R / k_, D / k_, sum(ex) / k_, G_ / k_,
            join(round.(Int, ex ./ k_), " "), join(round.(load ./ k_; digits=2), " "), join(round.(at ./ k_; digits=2), " "))
    end
end

"balance" in PARTS && balance_part()
"phs" in PARTS && phs_part()
"node29" in PARTS && node29_part()
