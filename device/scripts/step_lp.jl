# Is the sampled cost above the optimum within the time steps or across them? (docs/move_ladder.md, the slow cost at 76 nodes.)
#
#   nice -n 19 julia --project=device -t 4 device/scripts/step_lp.jl [OUTDIR]      (default results/diag76; a few minutes)
#
# For three sampled states (76 nodes at FG sweeps 562 and 2000, 40 nodes at its last snapshot), every chain and every time
# step: a linear program for that step alone, with all stored energies, the weather and the capacities held at the sampled
# values and everything else free (generators incl. gas, DC links, voltage angles hence Kirchhoff's voltage law, shed, dump,
# line overload), with the cost terms and prices of the sampler (`DV.cost_parts`). HiGHS simplex, one thread.
#
# Storage: the energies e are held. Charge, discharge and spill are functions of the energies in the sampler's model
# (cost_parts), so every storage unit has a fixed injection and fixed cost and penalty at each step; no storage variable.
#
# STEP COST (EUR): all terms of `cost_parts` that belong to the step: generator cost, shed, dump, line overload, the box
# walls of generators and links, storage cost and storage penalties (the last two are constants of the LP). Left out, as
# constants of weather and capacities: the renewables' running cost (`S.cren`) and capex. Sum over steps + cren = op
# (checked). The LP holds generators and links inside their boxes, which loses nothing: outside them the output does not
# change and only the wall price is added.
#
# OUTPUT OUTDIR/steps.h5. Arrays are written from Julia as (chain, step, item); h5py shows the reverse, (item, step, chain).
# Chains, steps, nodes, lines, links and units are counted from 1.
#   root attributes: the conventions (residual sign, units, price signs, status codes)
#   <state>/ (n76_s562, n76_s2000, n40_last): attributes file, sweep, N, T, dt_h, chains
#     network:  line_bus0, line_bus1, line_limit_MW, line_b, link_bus0, link_bus1, link_limit_MW
#     units:    unit_node, unit_carrier, unit_capacity_MW (chain, unit: capacity x availability),
#               unit_marginal_cost_EUR_MWh, unit_marginal_cost_old_vintage_EUR_MWh, unit_old_vintage_MW (no unit of these
#               problems has two vintages), storage_node, storage_carrier, storage_marginal_cost_EUR_MWh
#     prices:   c_shed, c_dump, c_line_over (EUR/MWh)
#     scalar per step (chain, step): sampled_cost_EUR, lp_cost_EUR, and the parts sampled_/lp_ {gen, shed, dump,
#               line_over, walls}_EUR; storage_EUR (the same in both), copper_cost_EUR (the step optimum without any
#               network, storage terms included: a lower bound of lp_cost_EUR; see copper_step)
#     per node (chain, step, node): sampled_gas_MWh, lp_gas_MWh, sampled_dump_MWh, lp_dump_MWh, sampled_shed_MWh,
#               lp_shed_MWh, storage_injection_MW (charge - discharge, held), lp_price_EUR_MWh
#     per unit (chain, step, unit): sampled_output_MW, lp_output_MW, lp_unit_status (-1 no capacity, 0 at lower limit,
#               1 strictly inside: price setting, 2 at upper limit)
#     per line: sampled_line_flow_MW, lp_line_flow_MW, sampled_line_slack_MW (limit - |flow|, negative: overload),
#               lp_line_price_EUR_MWh, lp_line_status (-1 at -limit, 0 inside, 1 at +limit, -2/2 overloaded)
#     per link: sampled_link_flow_MW, lp_link_flow_MW, sampled_link_slack_MW, lp_link_price_EUR_MWh, lp_link_status
# DEGENERACY: all gas units have one marginal cost, so which node burns gas (and where surplus is dumped) is in general not
# unique in the optimum: lp_cost and the system totals are meaningful, the per-node split of the optimum is one vertex.
include(joinpath(@__DIR__, "gpair_check.jl"))
using Printf, Statistics
const JP = ML.JuMP

const H31 = "/p/tmp/hellmann/esm/runs/H31"
const STATES = (("n76_s562", "campaigns/H31/configs/n76_t24.toml", "results/gcomb/start_H31FG76_late.h5"),
                ("n76_s2000", "campaigns/H31/configs/n76_t24.toml", "$H31/H31-n76_t24-4134016_6/snapshot.h5"),
                ("n40_last", "campaigns/H31/configs/n40_t24.toml", "$H31/H31-n40_t24-4134014_2/snapshot.h5"))
const PARTS = ("gen", "shed", "dump", "line_over", "walls")

"Fixed data of a problem: the arrays the step costs and LPs need (host arrays)."
function problem(V)
    M, S = V.M, V.S
    T, N, C = M.T, M.N, V.C
    G = DV.grid_templates(M, V.P.E.sys)
    bus0, bus1 = collect(G.bus0), collect(G.bus1)
    lbus0, lbus1 = collect(G.lbus0), collect(G.lbus1)
    Dl = zeros(length(M.lb), N)
    for e in eachindex(bus0); Dl[e, bus0[e]] = 1; Dl[e, bus1[e]] = -1; end
    unode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    ucar = [V.P.E.gens[V.ix.gidx[g][1]].carrier for g in eachindex(unode)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    scar = [V.P.E.stors[V.ix.sidx[q][1]].carrier for q in eachindex(snode)]
    kg = Matrix(V.kg); ks = Matrix(V.ks)
    all(M.guc .== 0) || error("committable units: not handled")
    maximum(M.lα) == 0 && all(M.η .== 1) || error("losses: not handled")
    all((M.gk0 .== 0) .| (M.gmc0 .== M.gmc)) || error("two vintages: not handled")
    (M.ψ.v0 == 0 && M.ψ.s0 == 0 && M.ψ.U == [1.0] && M.ψ.d == [1.0]) || error("soft line limits: not handled")
    Acap = [kg[c, g] * M.gav[g] for c in 1:C, g in eachindex(unode)]
    return (; M, T, N, C, bus0, bus1, lbus0, lbus1, lim = collect(M.ls), b = collect(M.lb), kcap = collect(M.kcap),
            mc = collect(M.gmc), unode, ucar, snode, scar, Acap, kg, ks, βv = V.P.βv)
end

"Storage of chain c at step t: (injection into the residual per node, cost + penalty)."
function storage_step(p, e, c, t)
    M = p.M; Δt, cv, κ0 = M.Δt, M.c_viol, M.κ0
    inj = zeros(p.N); cost = 0.0
    t1 = mod1(t + 1, p.T)
    for q in eachindex(p.snode)
        k = p.ks[c, q]
        y = e[c, t, q]; ec, ec1 = clamp(y, 0.0, 1.0), clamp(e[c, t1, q], 0.0, 1.0)
        h, ηin, ηout, qt = M.sh[q], M.sηin[q], M.sηout[q], M.sqt[q]
        d = h * (ec1 - ec) / Δt - qt
        pos = d >= 0
        pc = pos && ηin > 0 ? d / ηin : 0.0
        md = pos ? 0.0 : min(-d * ηout, 1.0)
        w = k + κ0
        cost += Δt * M.smc[q] * k * (pc + md) + cv * w * h * abs(y - ec) + cv * Δt * w * max(pc - 1, 0.0)
        !pos && qt <= 0 && (cost += cv * Δt * w * max(-d * ηout - 1, 0.0))
        pos && ηin <= 0 && (cost += cv * Δt * w * d)
        inj[p.snode[q]] += k * (pc - md)
    end
    return inj, cost
end

"The sampled step: components (EUR), residual, flows."
function sampled_step(p, θ, ω, u, dnet, inj, c, t)
    M = p.M; Δt, cv = M.Δt, M.c_viol
    r = dnet[c, t, :] .+ inj
    f = [p.b[e] * (θ[c, t, p.bus0[e]] - θ[c, t, p.bus1[e]]) for e in eachindex(p.b)]
    for e in eachindex(f); r[p.bus0[e]] += f[e]; r[p.bus1[e]] -= f[e]; end
    lf = [p.kcap[k] * clamp(u[c, t, k], -1.0, 1.0) for k in eachindex(p.kcap)]
    for k in eachindex(lf); r[p.lbus0[k]] += lf[k]; r[p.lbus1[k]] -= lf[k]; end
    out = [p.Acap[c, g] * clamp(ω[c, t, g], 0.0, 1.0) for g in eachindex(p.mc)]
    for g in eachindex(out); r[p.unode[g]] -= out[g]; end
    gen = Δt * sum(p.mc .* out)
    shed = Δt * M.c_shed * sum(max.(r, 0.0)); dump = Δt * M.c_dump * sum(max.(-r, 0.0))
    over = cv * Δt * sum(max.(abs.(f) .- p.lim, 0.0))
    walls = cv * Δt * (sum((p.kg[c, g] + M.κ0) * abs(ω[c, t, g] - clamp(ω[c, t, g], 0.0, 1.0)) for g in eachindex(p.mc)) +
                       sum(p.kcap[k] * abs(u[c, t, k] - clamp(u[c, t, k], -1.0, 1.0)) for k in eachindex(p.kcap); init=0.0))
    return (; parts = [gen, shed, dump, over, walls], r, f, lf, out)
end

"""
The step's optimum without a network (all nodes one bus), EUR without the storage terms: the net demand of the step is met
in merit order, a surplus is dumped. A lower bound of the LP; its changes come from the total storage injection of the step
alone, not from where it sits.
"""
function copper_step(p, dnet, inj, c, t)
    M = p.M
    D = sum(@view dnet[c, t, :]) + sum(inj)
    D <= 0 && return -D * M.Δt * M.c_dump
    cost = 0.0
    for g in sortperm(p.mc)
        x = min(D, p.Acap[c, g]); cost += x * p.mc[g]; D -= x
    end
    return M.Δt * (cost + M.c_shed * D)
end

"The LP of one step: everything but the storage injection `inj` free."
function step_lp(p, dnet, inj, c, t)
    M = p.M; Δt = M.Δt
    N, nL, nk, nu = p.N, length(p.b), length(p.kcap), length(p.mc)
    m = ML.lp_model(; solver="simplex")          # one thread (ESM_LP_THREADS = 1, set in step_lp_main)
    θ = JP.@variable(m, [1:N])
    x = JP.@variable(m, [g in 1:nu], lower_bound = 0.0, upper_bound = p.Acap[c, g])
    u = JP.@variable(m, [k in 1:nk], lower_bound = -p.kcap[k], upper_bound = p.kcap[k])
    ov = JP.@variable(m, [1:nL], lower_bound = 0.0)
    shed = JP.@variable(m, [1:N], lower_bound = 0.0)
    dump = JP.@variable(m, [1:N], lower_bound = 0.0)
    bal = [JP.AffExpr(0.0) for _ in 1:N]
    up = Vector{Any}(undef, nL); lo = Vector{Any}(undef, nL); fx = Vector{Any}(undef, nL)
    for e in 1:nL
        fx[e] = JP.@expression(m, p.b[e] * (θ[p.bus0[e]] - θ[p.bus1[e]]))
        up[e] = JP.@constraint(m, fx[e] - ov[e] <= p.lim[e])
        lo[e] = JP.@constraint(m, -fx[e] - ov[e] <= p.lim[e])
        JP.add_to_expression!(bal[p.bus0[e]], fx[e]); JP.add_to_expression!(bal[p.bus1[e]], -1.0, fx[e])
    end
    for k in 1:nk
        JP.add_to_expression!(bal[p.lbus0[k]], u[k]); JP.add_to_expression!(bal[p.lbus1[k]], -1.0, u[k])
    end
    for g in 1:nu
        JP.add_to_expression!(bal[p.unode[g]], -1.0, x[g])
    end
    balc = JP.@constraint(m, [n in 1:N], bal[n] - shed[n] + dump[n] == -(dnet[c, t, n] + inj[n]))
    JP.@objective(m, Min, Δt * (sum(p.mc[g] * x[g] for g in 1:nu) + M.c_shed * sum(shed) + M.c_dump * sum(dump) + M.c_viol * sum(ov)))
    JP.optimize!(m)
    if JP.termination_status(m) != ML.JuMP.MOI.OPTIMAL      # a rare numerical failure of the simplex after presolve
        println("step $t chain $c: $(JP.termination_status(m)), solving again with the interior-point method")
        JP.set_attribute(m, "presolve", "off")
        JP.set_attribute(m, "solver", "ipm"); JP.set_attribute(m, "run_crossover", "on")
        JP.optimize!(m)
    end
    JP.termination_status(m) == ML.JuMP.MOI.OPTIMAL || error("step $t chain $c: $(JP.termination_status(m))")
    θv = JP.value.(θ); xv = JP.value.(x); uv = JP.value.(u)
    lprice = [(JP.dual(lo[e]) - JP.dual(up[e])) / Δt for e in 1:nL]
    kprice = [-JP.reduced_cost(u[k]) / Δt for k in 1:nk]
    price = [-JP.dual(balc[n]) / Δt for n in 1:N]
    return (; θ = θv, x = clamp.(xv, 0.0, p.Acap[c, :]), u = clamp.(uv, -p.kcap, p.kcap), obj = JP.objective_value(m), lprice, kprice, price)
end

status(x, lo, hi, tol) = x <= lo + tol ? 0 : x >= hi - tol ? 2 : 1
function flow_status(f, s)
    tol = 1e-6 * max(s, 1.0)
    return abs(f) > s + tol ? (f > 0 ? 2 : -2) : abs(f) >= s - tol ? (f > 0 ? 1 : -1) : 0
end

function diagnose(V, snap)
    p = problem(V)
    M, T, N, C = p.M, p.T, p.N, p.C
    S = deepcopy(V.S)
    cnt = read_opmix_snapshot!(snap, S)
    cnt === nothing && error("no state $snap")
    θ, ω, u, e, dnet = Array(S.θ), Array(S.ω), Array(S.u), Array(S.e), Array(S.dnet)
    nL, nk, nu = length(p.b), length(p.kcap), length(p.mc)
    D = Dict{String,Any}()
    scal(n) = D[n] = zeros(C, T)
    arr(n, m, T_=Float64) = D[n] = zeros(T_, C, T, m)
    scal("sampled_cost_EUR"); scal("lp_cost_EUR"); scal("storage_EUR"); scal("copper_cost_EUR"); foreach(n -> (scal("sampled_$(n)_EUR"); scal("lp_$(n)_EUR")), PARTS)
    for s in ("sampled", "lp")
        arr("$(s)_gas_MWh", N); arr("$(s)_dump_MWh", N); arr("$(s)_shed_MWh", N); arr("$(s)_output_MW", nu)
        arr("$(s)_line_flow_MW", nL); arr("$(s)_link_flow_MW", nk)
    end
    arr("storage_injection_MW", N); arr("lp_price_EUR_MWh", N); arr("lp_unit_status", nu, Int8)
    arr("sampled_line_slack_MW", nL); arr("sampled_link_slack_MW", nk); arr("lp_line_price_EUR_MWh", nL); arr("lp_link_price_EUR_MWh", nk)
    arr("lp_line_status", nL, Int8); arr("lp_link_status", nk, Int8)
    gas = findall(==("gas"), p.ucar)
    Sl = deepcopy(S)                                   # the LP solutions put back into a state
    θl, ωl, ul = copy(θ), copy(ω), copy(u)
    worst_back = 0.0; worst_res = 0.0
    r_all = DV.cost_parts(M, S)[1]
    for c in 1:C, t in 1:T
        inj, stc = storage_step(p, e, c, t)
        a = sampled_step(p, θ, ω, u, dnet, inj, c, t)
        worst_res = max(worst_res, maximum(abs.(a.r .- r_all[c, t, :])))
        L = step_lp(p, dnet, inj, c, t)
        θl[c, t, :] .= L.θ
        for g in 1:nu; ωl[c, t, g] = p.Acap[c, g] > 0 ? L.x[g] / p.Acap[c, g] : 0.5; end
        for k in 1:nk; ul[c, t, k] = L.u[k] / p.kcap[k]; end
        b = sampled_step(p, θl, ωl, ul, dnet, inj, c, t)
        D["storage_EUR"][c, t] = stc
        D["copper_cost_EUR"][c, t] = copper_step(p, dnet, inj, c, t) + stc
        D["sampled_cost_EUR"][c, t] = sum(a.parts) + stc
        D["lp_cost_EUR"][c, t] = L.obj + stc
        worst_back = max(worst_back, abs(sum(b.parts) - L.obj))
        for (j, n) in enumerate(PARTS)
            D["sampled_$(n)_EUR"][c, t] = a.parts[j]; D["lp_$(n)_EUR"][c, t] = b.parts[j]
        end
        for (s, q) in (("sampled", a), ("lp", b))
            for g in gas; D["$(s)_gas_MWh"][c, t, p.unode[g]] += M.Δt * q.out[g]; end
            D["$(s)_dump_MWh"][c, t, :] .= M.Δt .* max.(-q.r, 0.0); D["$(s)_shed_MWh"][c, t, :] .= M.Δt .* max.(q.r, 0.0)
            D["$(s)_output_MW"][c, t, :] .= q.out; D["$(s)_line_flow_MW"][c, t, :] .= q.f; D["$(s)_link_flow_MW"][c, t, :] .= q.lf
        end
        D["storage_injection_MW"][c, t, :] .= inj; D["lp_price_EUR_MWh"][c, t, :] .= L.price
        D["lp_unit_status"][c, t, :] .= [p.Acap[c, g] <= 1e-6 ? -1 : status(L.x[g], 0.0, p.Acap[c, g], 1e-6 * p.Acap[c, g]) for g in 1:nu]
        D["sampled_line_slack_MW"][c, t, :] .= p.lim .- abs.(a.f); D["sampled_link_slack_MW"][c, t, :] .= p.kcap .- abs.(a.lf)
        D["lp_line_price_EUR_MWh"][c, t, :] .= L.lprice; D["lp_link_price_EUR_MWh"][c, t, :] .= L.kprice
        D["lp_line_status"][c, t, :] .= flow_status.(b.f, p.lim); D["lp_link_status"][c, t, :] .= flow_status.(b.lf, p.kcap)
    end
    # checks against cost_parts, on whole states
    Sl.θ .= θl; Sl.ω .= ωl; Sl.u .= ul
    op(X) = DV.cost_parts(M, X)[2].op
    cren = Array(S.cren)
    d_s = maximum(abs.(vec(sum(D["sampled_cost_EUR"]; dims=2)) .+ cren .- op(S)))
    d_l = maximum(abs.(vec(sum(D["lp_cost_EUR"]; dims=2)) .+ cren .- op(Sl)))
    low = minimum(D["sampled_cost_EUR"] .- D["lp_cost_EUR"])
    checks = (; residual_MW = worst_res, sampled_vs_cost_parts_EUR = d_s, lp_vs_cost_parts_EUR = d_l, step_lp_back_EUR = worst_back,
              min_excess_EUR = low, op = op(S))
    comp = collect(1:N)                                # AC components (angles free up to one constant each)
    for _ in 1:N, (a, b) in zip(p.bus0, p.bus1)
        comp[a] = comp[b] = min(comp[a], comp[b])
    end
    ncomp = length(unique(comp))
    free = [(N - ncomp) + nk + count(>(1e-6), p.Acap[c, :]) for c in 1:C]
    sweep = Int(get(cnt, "sweeps", -1))
    return (; p, D, checks, free, ncomp, sweep, cren)
end

function write_state(f, name, snap, R)
    p = R.p; g = ML.HDF5.create_group(f, name)
    for (k, v) in ("file" => snap, "sweep" => R.sweep, "N" => p.N, "T" => p.T, "dt_h" => p.M.Δt, "chains" => p.C)
        ML.HDF5.attributes(g)[k] = v
    end
    for (k, v) in ("line_bus0" => p.bus0, "line_bus1" => p.bus1, "line_limit_MW" => p.lim, "line_b" => p.b, "link_bus0" => p.lbus0,
                   "link_bus1" => p.lbus1, "link_limit_MW" => p.kcap, "unit_node" => p.unode, "unit_carrier" => String.(p.ucar),
                   "unit_capacity_MW" => p.Acap, "unit_marginal_cost_EUR_MWh" => p.mc, "unit_marginal_cost_old_vintage_EUR_MWh" => collect(p.M.gmc0),
                   "unit_old_vintage_MW" => collect(p.M.gk0), "storage_node" => p.snode, "storage_carrier" => String.(p.scar),
                   "storage_marginal_cost_EUR_MWh" => collect(p.M.smc), "c_shed" => p.M.c_shed, "c_dump" => p.M.c_dump, "c_line_over" => p.M.c_viol)
        g[k] = v
    end
    for k in sort(collect(keys(R.D)))
        v = R.D[k]
        if ndims(v) == 3
            g[k, chunk=(size(v, 1), size(v, 2), 1), deflate=4] = v
        else
            g[k] = v
        end
    end
end

# ---------------------------------------------------------------- report

top_share(x, k) = sum(sort(x; rev=true)[1:k]) / sum(x)
fm(v) = join((@sprintf("%9.1f", x) for x in v), " ")

function report_state(name, R)
    p, D, k = R.p, R.D, R.checks
    println("\n== $name (sweep $(R.sweep); N = $(p.N), T = $(p.T), AC components $(R.ncomp))")
    @printf("checks: residual vs cost_parts %.2e MW; sum of sampled step costs + cren - op %.2e EUR; LP state: sum - op %.2e EUR; worst step, LP solution re-evaluated - LP objective %.2e EUR; min (sampled - LP) over %d step-chains %.3e EUR (op about %.3g EUR)\n",
            k.residual_MW, k.sampled_vs_cost_parts_EUR, k.lp_vs_cost_parts_EUR, k.step_lp_back_EUR, p.C * p.T, k.min_excess_EUR, maximum(k.op))
    tot(n) = vec(sum(D[n]; dims=2))
    tw(n) = vec(sum(D[n]; dims=(2, 3))) ./ 1e6
    println("per chain (columns) over all steps:")
    println("  sampled cost, MEUR  ", fm(tot("sampled_cost_EUR") ./ 1e6))
    println("  LP optimum,   MEUR  ", fm(tot("lp_cost_EUR") ./ 1e6))
    println("  excess,       MEUR  ", fm((tot("sampled_cost_EUR") .- tot("lp_cost_EUR")) ./ 1e6))
    for n in PARTS
        println("    excess in $(rpad(n, 10))  ", fm((tot("sampled_$(n)_EUR") .- tot("lp_$(n)_EUR")) ./ 1e6))
    end
    println("  storage terms (held) ", fm(tot("storage_EUR") ./ 1e6))
    println("  no-network bound,MEUR", fm(tot("copper_cost_EUR") ./ 1e6))
    println("  op (cost_parts), MEUR", fm(k.op ./ 1e6))
    @printf("  min (LP - no-network bound) over steps: %.3e EUR\n", minimum(D["lp_cost_EUR"] .- D["copper_cost_EUR"]))
    for n in ("gas", "dump", "shed")
        println("  $(rpad(n, 5)) sampled, TWh   ", join((@sprintf("%9.3f", x) for x in tw("sampled_$(n)_MWh")), " "))
        println("  $(rpad(n, 5)) LP,      TWh   ", join((@sprintf("%9.3f", x) for x in tw("lp_$(n)_MWh")), " "))
    end
    β = p.βv isa Number ? fill(p.βv, p.C) : collect(p.βv)
    th = [R.free[c] * p.T / β[c] / 1e6 for c in 1:p.C]
    @printf("thermal value: 1/beta_v = %.0f EUR, free coordinates per step %s (angles %d, links %d, units with capacity), d*T/beta_v = %s MEUR; excess / that = %s\n",
            1 / β[1], join(R.free, " "), p.N - R.ncomp, length(p.kcap), join((@sprintf("%.0f", x) for x in th), " "),
            join((@sprintf("%.2f", (tot("sampled_cost_EUR")[c] - tot("lp_cost_EUR")[c]) / 1e6 / th[c]) for c in 1:p.C), " "))
    X = D["sampled_cost_EUR"] .- D["lp_cost_EUR"]
    println("share of the excess carried by the top steps (ranked per chain):")
    for n in (3, 20, 60)
        println("  top $(lpad(n, 2))  ", join((@sprintf("%9.3f", top_share(X[c, :], n)) for c in 1:p.C), " "), @sprintf("   (equal steps: %.3f)", n / p.T))
    end
    where_report(R)
end

"Gas and dump at the same time, and whether limits lie between them."
function where_report(R; thr=1000.0)                   # thr: MWh per step (1 GWh)
    p, D = R.p, R.D
    X = D["sampled_cost_EUR"] .- D["lp_cost_EUR"]
    rows = zeros(p.C, 10)
    for c in 1:p.C
        for t in 1:p.T
            g, d = D["sampled_gas_MWh"][c, t, :], D["sampled_dump_MWh"][c, t, :]
            G, Dm = sum(g), sum(d)
            (G > thr && Dm > thr) || continue
            rows[c, 1] += 1
            rows[c, 2] += min(G, Dm) / 1e6
            rows[c, 3] += X[c, t] / 1e6
            sum(D["lp_gas_MWh"][c, t, :]) > thr && sum(D["lp_dump_MWh"][c, t, :]) > thr && (rows[c, 4] += 1)
            # directed graph of what can still be pushed: from the dump nodes, is a gas node reachable?
            adj = [Int[] for _ in 1:p.N]
            for e in eachindex(p.b)
                f = D["sampled_line_flow_MW"][c, t, e]; a, b = p.bus0[e], p.bus1[e]
                p.lim[e] - f > 1.0 && push!(adj[a], b); p.lim[e] + f > 1.0 && push!(adj[b], a)
            end
            for k in eachindex(p.kcap)
                f = D["sampled_link_flow_MW"][c, t, k]; a, b = p.lbus0[k], p.lbus1[k]
                p.kcap[k] - f > 1.0 && push!(adj[a], b); p.kcap[k] + f > 1.0 && push!(adj[b], a)
            end
            gasn = Set(findall(>(1.0), g))
            for n in findall(>(1.0), d)
                seen = falses(p.N); seen[n] = true; st = [n]; hit = n in gasn
                while !isempty(st) && !hit
                    a = pop!(st)
                    for b in adj[a]
                        seen[b] && continue
                        seen[b] = true; push!(st, b); b in gasn && (hit = true)
                    end
                end
                rows[c, 5] += d[n] / 1e6
                hit && (rows[c, 6] += d[n] / 1e6)
                (n in gasn) && (rows[c, 7] += min(d[n], g[n]) / 1e6)
            end
            rows[c, 8] += max(sum(g) - sum(D["lp_gas_MWh"][c, t, :]), 0) / 1e6
            rows[c, 9] += max(sum(d) - sum(D["lp_dump_MWh"][c, t, :]), 0) / 1e6
            rows[c, 10] += count(!=(0), D["lp_line_status"][c, t, :]) + count(!=(0), D["lp_link_status"][c, t, :])
        end
    end
    println("steps with sampled gas and dump both above 1 GWh (per chain):")
    for (j, n) in enumerate(("number of steps", "min(gas, dump) in them, TWh", "excess in them, MEUR", "steps where the LP optimum has both too",
                             "sampled dump in them, TWh", "... of it with an unsaturated path to a gas node, TWh", "gas and dump at the same node, TWh",
                             "gas the LP removes in them, TWh", "dump the LP removes in them, TWh", "LP lines+links at a limit, mean per step"))
        v = rows[:, j]; j == 10 && (v = v ./ max.(rows[:, 1], 1))
        println("  $(rpad(n, 56))", join((@sprintf("%9.3f", x) for x in v), " "))
    end
end

"The two 76-node states: fall of cost = fall of the excess (within steps) + fall of the optimum (across steps)."
function report_fall(A, B)
    C, T = A.p.C, A.p.T
    X(R) = R.D["sampled_cost_EUR"] .- R.D["lp_cost_EUR"]
    s(M) = vec(sum(M; dims=2)) ./ 1e6
    println("\n== 76 nodes, sweep $(A.sweep) -> $(B.sweep): fall (positive = lower at the later sweep), per chain and mean")
    line(n, v) = println("  $(rpad(n, 26))", fm(v), @sprintf("   mean %9.1f", mean(v)))
    line("sampled cost, MEUR", s(A.D["sampled_cost_EUR"] .- B.D["sampled_cost_EUR"]))
    line("LP optimum (across)", s(A.D["lp_cost_EUR"] .- B.D["lp_cost_EUR"]))
    line("excess (within)", s(X(A) .- X(B)))
    line("across: no-network part", s(A.D["copper_cost_EUR"] .- B.D["copper_cost_EUR"]))
    line("across: network part", s((A.D["lp_cost_EUR"] .- A.D["copper_cost_EUR"]) .- (B.D["lp_cost_EUR"] .- B.D["copper_cost_EUR"])))
    for n in PARTS
        line("  excess in $n", s((A.D["sampled_$(n)_EUR"] .- A.D["lp_$(n)_EUR"]) .- (B.D["sampled_$(n)_EUR"] .- B.D["lp_$(n)_EUR"])))
    end
    line("  storage terms (in LP)", s(A.D["storage_EUR"] .- B.D["storage_EUR"]))
    for n in ("gas", "dump"), (lab, key) in (("sampled", "sampled"), ("LP (across)", "lp"))
        v = vec(sum(A.D["$(key)_$(n)_MWh"] .- B.D["$(key)_$(n)_MWh"]; dims=(2, 3))) ./ 1e6
        println("  $(rpad("$n $lab, TWh", 26))", join((@sprintf("%9.3f", x) for x in v), " "), @sprintf("   mean %9.3f", mean(v)))
    end
    println("share of the net fall of the excess carried by the top steps (ranked by their fall, per chain); of the chain mean in the last column:")
    F = X(A) .- X(B); Fm = vec(mean(F; dims=1))
    FL = A.D["lp_cost_EUR"] .- B.D["lp_cost_EUR"]
    for n in (3, 20, 60)
        println("  excess, top $(lpad(n, 2))     ", join((@sprintf("%9.3f", top_share(F[c, :], n)) for c in 1:C), " "), @sprintf("   mean %9.3f", top_share(Fm, n)))
    end
    for n in (3, 20, 60)
        println("  LP optimum, top $(lpad(n, 2)) ", join((@sprintf("%9.3f", top_share(FL[c, :], n)) for c in 1:C), " "), @sprintf("   mean %9.3f", top_share(vec(mean(FL; dims=1)), n)))
    end
    println("steps with a rise of the excess, per chain: ", join((count(<(0), F[c, :]) for c in 1:C), " "), " of $T")
    # ranking tables of the chain mean
    for (R, lab) in ((A, "s$(A.sweep)"), (B, "s$(B.sweep)"))
        x = vec(mean(X(R); dims=1)); o = sortperm(x; rev=true)
        println("largest mean excess at $lab, step:MEUR  ", join(("$(t):$(round(x[t] / 1e6; digits=1))" for t in o[1:10]), "  "),
                "   (median step $(round(median(x) / 1e6; digits=2)))")
    end
    o = sortperm(Fm; rev=true)
    println("largest mean fall of the excess, step:MEUR  ", join(("$(t):$(round(Fm[t] / 1e6; digits=1))" for t in o[1:10]), "  "))
    xa, xb = vec(mean(X(A); dims=1)), vec(mean(X(B); dims=1))
    println("correlation over steps of the mean excess at the two sweeps: ", round(cor(xa, xb); digits=3))
end

function step_lp_main(args)
    ENV["ESM_LP_THREADS"] = "1"
    outdir = isempty(args) ? "results/diag76" : args[1]
    mkpath(outdir)
    res = Dict{String,Any}(); Vs = Dict{String,Any}()
    ML.HDF5.h5open(joinpath(outdir, "steps.h5"), "w") do f
        a = ML.HDF5.attributes(f)
        a["residual_sign"] = "residual r = demand - supply per node (load - renewables + line and link exports + storage charge - discharge - generation); shed = positive part of r, dump = negative part of r (stored as positive numbers)"
        a["units"] = "MW, MWh per step of dt_h hours, EUR per step; prices EUR/MWh"
        a["flows"] = "line flow b*(theta0 - theta1), positive = from bus0 to bus1; link flow positive = from bus0 to bus1 (lossless)"
        a["prices"] = "lp_price: marginal cost of demand at the node; lp_line_price, lp_link_price: saving per MW of further limit and hour, positive when binding in the direction bus0->bus1, negative the other way"
        a["status"] = "lp_unit_status -1 no capacity, 0 lower limit, 1 strictly inside (price setting), 2 upper limit; lp_line_status, lp_link_status -1/1 at -/+ limit, 0 inside, -2/2 overloaded"
        a["held"] = "stored energies, weather, capacities at the sampled values; one LP per chain and step; arrays (chain, step, item) in Julia, reversed in h5py; all indices from 1"
        for (name, cfgfile, snap) in STATES
            if !haskey(Vs, cfgfile)
                cfg = ML.load_config(cfgfile)
                cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache")
                Vs[cfgfile] = upair_setup("far"; cfg)
            end
            t0 = time()
            R = diagnose(Vs[cfgfile], snap)
            res[name] = R
            write_state(f, name, abspath(snap), R)
            report_state(name, R)
            @printf("(%.0f s)\n", time() - t0)
            flush(stdout)
        end
    end
    report_fall(res["n76_s562"], res["n76_s2000"])
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    step_lp_main(ARGS)
end
