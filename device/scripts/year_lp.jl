# What holds the across-step part of the slow cost at 76 nodes? (docs/move_ladder.md §14; follows device/scripts/step_lp.jl.)
#
#   ESM_YEAR_PART=floor,swap,bands,upair,boxes nice -n 19 julia --project=device -t 4 device/scripts/year_lp.jl [OUTDIR]
#
# Same states as step_lp.jl (76 nodes at FG sweeps 562 and 2000, 40 nodes at sweep 3000). Parts:
#   floor  one LP for the whole year per problem: network, dispatch and the stores free, fixed weather and capacities, the
#          sampler's storage model (energy box, cyclic; charge d/ηin, discharge min(−d ηout, 1), spill only beyond the
#          discharge limit; overcharge, rising hydro and over-discharge without inflow priced at c_viol (k + κ0)). The
#          sampler's storage injection is convex in the energy change d but the cost is not (surplus costs c_dump, so burning
#          energy pays): the LP lets a store charge and discharge at once and spill below its limit, so it is a LOWER BOUND.
#          UPPER value: the charge/discharge direction of every unit and step is fixed from the bound's solution (then the
#          LP is exact), and the step programs are solved again at its energies (the value `cost_parts` gives).
#   swap   the energies of one carrier (or unit) from sweep 2000 put into the 562 state (and the reverse), step programs
#          solved again: how much of the fall of the optimum each explains.
#   bands  the change of the storage injection per node, band-limited in time (periods over 90 d, 30–90 d, 7–30 d, under
#          7 d), added to the 562 injections; step programs solved again (storage cost terms kept at 562).
#   upair  one-unit pairs in time at the sweep-562 state and at 40 nodes: the kernel's draws replayed with its own
#          functions, with what limits each line.
#   boxes  share of unit-steps with the energy at its box.
include(joinpath(@__DIR__, "step_lp.jl"))
using Random

const PERIOD_BANDS = (("over 90 d", 0, 4), ("30 to 90 d", 5, 12), ("7 to 30 d", 13, 52), ("under 7 d", 53, 182))

function load_state(V, snap)
    S = deepcopy(V.S)
    cnt = read_opmix_snapshot!(snap, S)
    cnt === nothing && error("no state $snap")
    return (; S, θ = Array(S.θ), ω = Array(S.ω), u = Array(S.u), e = Array(S.e), dnet = Array(S.dnet), sweep = Int(cnt["sweeps"]))
end

"(inj (C,T,N), storage cost (C,T)) of the energies e."
function storage_all(p, e)
    inj = zeros(p.C, p.T, p.N); cost = zeros(p.C, p.T)
    for c in 1:p.C, t in 1:p.T
        x, s = storage_step(p, e, c, t)
        inj[c, t, :] .= x; cost[c, t] = s
    end
    return inj, cost
end

"(C): the year's optimum with the storage injections `inj` held, storage terms `cost` included (EUR, without cren)."
held_opt(p, dnet, inj, cost) = [sum(step_lp(p, dnet, inj[c, t, :], c, t).obj + cost[c, t] for t in 1:p.T) for c in 1:p.C]
held_opt(p, dnet, e) = held_opt(p, dnet, storage_all(p, e)...)

# ---------------------------------------------------------------- floor

"The state of energies e (T, U) with the step programs' dispatch (chain 1), evaluated by `cost_parts`: op - cren (EUR)."
function put_back(V, p, X, e)
    S = deepcopy(X.S)
    E = spread(p, e)
    inj, _ = storage_all(p, E)
    θ, ω, u = copy(X.θ), copy(X.ω), copy(X.u)
    for t in 1:p.T
        L = step_lp(p, X.dnet, inj[1, t, :], 1, t)
        θ[1, t, :] .= L.θ
        for g in eachindex(p.mc); ω[1, t, g] = p.Acap[1, g] > 0 ? L.x[g] / p.Acap[1, g] : 0.5; end
        for k in eachindex(p.kcap); u[1, t, k] = L.u[k] / p.kcap[k]; end
    end
    S.θ .= θ; S.ω .= ω; S.u .= u; S.e .= E
    return DV.cost_parts(V.M, S)[2].op[1] - Array(S.cren)[1]
end

"""
The year LP of chain 1's weather and capacities (all chains have the same). `mode` (T, U): +1 charge, −1 discharge,
−2 discharge at the limit with spill; `nothing`: the relaxation. Returns the objective (EUR, without cren), e (T, U)
and the amounts by which the relaxation leaves the sampler's model.
"""
function year_lp(p, dnet; mode=nothing, threads=4, limit=800.0)
    M = p.M; Δt, cv, κ0 = M.Δt, M.c_viol, M.κ0
    N, T, nL, nk, nu, U = p.N, p.T, length(p.b), length(p.kcap), length(p.mc), length(p.snode)
    ENV["ESM_LP_THREADS"] = string(threads)
    m = ML.lp_model(; solver="ipm", crossover=false, silent=false, time_limit=limit)
    ENV["ESM_LP_THREADS"] = "1"
    units = [q for q in 1:U if p.ks[1, q] > 1e-6]
    θ = JP.@variable(m, [1:N, 1:T])
    x = JP.@variable(m, [g in 1:nu, 1:T], lower_bound = 0.0, upper_bound = p.Acap[1, g])
    u = JP.@variable(m, [k in 1:nk, 1:T], lower_bound = -p.kcap[k], upper_bound = p.kcap[k])
    ov = JP.@variable(m, [1:nL, 1:T], lower_bound = 0.0)
    shed = JP.@variable(m, [1:N, 1:T], lower_bound = 0.0)
    dump = JP.@variable(m, [1:N, 1:T], lower_bound = 0.0)
    y = JP.@variable(m, [units, 1:T], lower_bound = 0.0, upper_bound = 1.0)      # state of charge
    pc = JP.@variable(m, [units, 1:T], lower_bound = 0.0)
    md = JP.@variable(m, [units, 1:T], lower_bound = 0.0, upper_bound = 1.0)
    sp = JP.@variable(m, [units, 1:T], lower_bound = 0.0)                         # d below the discharge limit
    over = JP.@variable(m, [units, 1:T], lower_bound = 0.0)                       # priced: pc > 1, or rising hydro
    bal = [JP.AffExpr(0.0) for _ in 1:N, _ in 1:T]
    obj = JP.AffExpr(0.0)
    for t in 1:T
        for e in 1:nL
            f = p.b[e] * (θ[p.bus0[e], t] - θ[p.bus1[e], t])
            JP.@constraint(m, f - ov[e, t] <= p.lim[e]); JP.@constraint(m, -f - ov[e, t] <= p.lim[e])
            JP.add_to_expression!(bal[p.bus0[e], t], f); JP.add_to_expression!(bal[p.bus1[e], t], -1.0, f)
            JP.add_to_expression!(obj, Δt * cv, ov[e, t])
        end
        for k in 1:nk
            JP.add_to_expression!(bal[p.lbus0[k], t], u[k, t]); JP.add_to_expression!(bal[p.lbus1[k], t], -1.0, u[k, t])
        end
        for g in 1:nu
            JP.add_to_expression!(bal[p.unode[g], t], -1.0, x[g, t]); JP.add_to_expression!(obj, Δt * p.mc[g], x[g, t])
        end
        for n in 1:N
            JP.add_to_expression!(obj, Δt * M.c_shed, shed[n, t]); JP.add_to_expression!(obj, Δt * M.c_dump, dump[n, t])
        end
        t1 = mod1(t + 1, T)
        for q in units
            k = p.ks[1, q]; w = k + κ0
            h, ηin, ηout, qt = M.sh[q], M.sηin[q], M.sηout[q], M.sqt[q]
            d = h * (y[q, t1] - y[q, t]) / Δt - qt
            if ηin > 0
                JP.@constraint(m, d == ηin * pc[q, t] - md[q, t] / ηout - sp[q, t])
                JP.@constraint(m, pc[q, t] <= 1 + over[q, t])
                JP.add_to_expression!(obj, cv * Δt * w, over[q, t])
                JP.add_to_expression!(bal[p.snode[q], t], k, pc[q, t])
            else
                JP.@constraint(m, d == over[q, t] - md[q, t] / ηout - sp[q, t])
                JP.add_to_expression!(obj, cv * Δt * w, over[q, t])
                JP.fix(pc[q, t], 0.0; force=true)
            end
            qt <= 0 && JP.add_to_expression!(obj, cv * Δt * w * ηout, sp[q, t])
            JP.add_to_expression!(bal[p.snode[q], t], -k, md[q, t])
            JP.add_to_expression!(obj, Δt * M.smc[q] * k, pc[q, t]); JP.add_to_expression!(obj, Δt * M.smc[q] * k, md[q, t])
            if mode !== nothing
                if mode[t, q] == 1
                    JP.fix(md[q, t], 0.0; force=true); JP.fix(sp[q, t], 0.0; force=true)
                else
                    ηin > 0 && JP.fix(pc[q, t], 0.0; force=true)
                    JP.fix(over[q, t], 0.0; force=true)
                    mode[t, q] == -2 ? JP.fix(md[q, t], 1.0; force=true) : JP.fix(sp[q, t], 0.0; force=true)
                end
            end
        end
    end
    JP.@constraint(m, [n in 1:N, t in 1:T], bal[n, t] - shed[n, t] + dump[n, t] == -dnet[1, t, n])
    JP.@objective(m, Min, obj)
    t0 = time()
    JP.optimize!(m)
    st = JP.termination_status(m)
    println("year LP: $(JP.num_variables(m)) variables, $(st), $(round(time() - t0; digits=1)) s")
    st in (ML.JuMP.MOI.OPTIMAL, ML.JuMP.MOI.ALMOST_OPTIMAL, ML.JuMP.MOI.LOCALLY_SOLVED) || return nothing
    e = zeros(T, U)
    both, spill_below, sim = 0.0, 0.0, 0
    for q in units
        for t in 1:T
            e[t, q] = clamp(JP.value(y[q, t]), 0.0, 1.0)
            a, b = JP.value(pc[q, t]), JP.value(md[q, t])
            k = p.ks[1, q]
            a > 1e-4 && b > 1e-4 && (both += k * min(a, b) * Δt; sim += 1)
            M.sqt[q] > 0 && b < 1 - 1e-4 && (spill_below += k * JP.value(sp[q, t]) * M.sηout[q] * Δt)
        end
    end
    return (; obj = JP.objective_value(m), e, both, sim, spill_below)
end

"The sampler's mode of every unit and step of the energies e (T, U)."
function modes(p, e)
    M = p.M
    out = zeros(Int, p.T, length(p.snode))
    for t in 1:p.T, q in eachindex(p.snode)
        d = M.sh[q] * (e[mod1(t + 1, p.T), q] - e[t, q]) / M.Δt - M.sqt[q]
        out[t, q] = d >= -1e-7 ? 1 : (M.sqt[q] > 0 && -d * M.sηout[q] > 1 + 1e-6) ? -2 : -1
    end
    return out
end

"(C, T, U) from one (T, U) set of energies."
spread(p, e) = permutedims(repeat(e, 1, 1, p.C), (3, 1, 2))

function floor_part(V, p, X, label)
    dnet = X.dnet
    println("\n== floor, $label (N = $(p.N)); MEUR, without the renewables' running cost and capex, as in step_lp")
    R = year_lp(p, dnet)
    R === nothing && return nothing
    U1 = held_opt(p, dnet, spread(p, R.e))[1]
    @printf("lower bound (relaxation)            %10.1f\n", R.obj / 1e6)
    @printf("the sampler's cost of its energies  %10.1f   (charge and discharge at once in %d unit-steps, %.3f TWh; spill below the limit %.3f TWh)\n",
            U1 / 1e6, R.sim, R.both / 1e6, R.spill_below / 1e6)
    R2 = year_lp(p, dnet; mode=modes(p, R.e))
    U2, e = U1, R.e
    if R2 !== nothing
        v = held_opt(p, dnet, spread(p, R2.e))[1]
        @printf("directions fixed: LP value          %10.1f, the sampler's cost of its energies %10.1f (difference %.3g EUR)\n", R2.obj / 1e6, v / 1e6, v - R2.obj)
        v < U2 && ((U2, e) = (v, R2.e))
    end
    pb = put_back(V, p, X, e)
    @printf("the energies and step dispatch put back into cost_parts: %.1f (minus the value above: %.3g EUR)\n", pb / 1e6, pb - U2)
    @printf("FLOOR between %.1f and %.1f (gap %.1f)\n", R.obj / 1e6, U2 / 1e6, (U2 - R.obj) / 1e6)
    return (; lower = R.obj, upper = U2, e, erelax = R.e)
end

# ---------------------------------------------------------------- swap, bands

carriers(p) = sort(unique(p.scar))
energy_TWh(p, q) = p.ks[1, q] * p.M.sh[q] / 1e6

function change_tables(p, A, B)
    Δ = B.e .- A.e
    println("\n== change of the stored energy from sweep $(A.sweep) to $(B.sweep) (mean over chains)")
    println("carrier   units  capacity TWh | mean stored TWh, before -> after | rms change of the carrier's total e(t), TWh")
    for cr in carriers(p)
        qs = [q for q in eachindex(p.scar) if p.scar[q] == cr && energy_TWh(p, q) > 1e-6]
        tot(e) = [sum(energy_TWh(p, q) * clamp(e[c, t, q], 0, 1) for q in qs) for c in 1:p.C, t in 1:p.T]
        a, b = tot(A.e), tot(B.e)
        @printf("%-9s %5d %12.2f | %10.2f -> %8.2f | %8.3f\n", cr, length(qs), sum(q -> energy_TWh(p, q), qs), mean(a), mean(b), sqrt(mean(abs2, b .- a)))
    end
    rms = [energy_TWh(p, q) * sqrt(mean(abs2, @view Δ[:, :, q])) for q in eachindex(p.snode)]
    o = sortperm(rms; rev=true)[1:12]
    println("largest units: carrier node capacity TWh, rms change TWh, mean change TWh")
    for q in o
        @printf("  %-8s %3d  %8.3f  %8.3f  %+8.3f\n", p.scar[q], p.snode[q], energy_TWh(p, q), rms[q], energy_TWh(p, q) * mean(@view Δ[:, :, q]))
    end
    return o
end

function swap_part(p, A, B, top, moved)
    base_a = held_opt(p, A.dnet, A.e); base_b = held_opt(p, B.dnet, B.e)
    total = mean(base_a .- base_b) / 1e6
    println("\n== which stores: fall of the optimum (MEUR, mean of chains) when only their energies change; total $(round(total; digits=1))")
    println("forward: theirs from $(B.sweep) into the $(A.sweep) state; backward: theirs from $(A.sweep) into the $(B.sweep) state (sign flipped to a fall)")
    function one(label, qs)
        ea = copy(A.e); ea[:, :, qs] .= B.e[:, :, qs]
        eb = copy(B.e); eb[:, :, qs] .= A.e[:, :, qs]
        fw = (base_a .- held_opt(p, A.dnet, ea)) ./ 1e6
        bw = (held_opt(p, B.dnet, eb) .- base_b) ./ 1e6
        @printf("  %-34s forward %8.1f  (chains %s)   backward %8.1f\n", label, mean(fw), join((@sprintf("%.0f", v) for v in fw), " "), mean(bw))
        return mean(fw), mean(bw)
    end
    parts = [one(cr, findall(==(cr), p.scar)) for cr in carriers(p)]
    @printf("  %-34s forward %8.1f   backward %8.1f\n", "left over (total - sum of carriers)", total - sum(first, parts), total - sum(last, parts))
    for cr in carriers(p)                       # split by whether :upair moves the unit
        qs = findall(==(cr), p.scar)
        a, b = intersect(qs, moved), setdiff(qs, moved)
        isempty(a) || isempty(b) || (one("$cr, $(length(a)) units in :upair", a); one("$cr, $(length(b)) units not in :upair", b))
    end
    one("all units in :upair", moved); one("all units not in :upair", setdiff(eachindex(p.snode), moved))
    one("the 12 units with the largest change", top)
    one("all other units", setdiff(eachindex(p.snode), top))
    for q in top[1:6]
        one("unit: $(p.scar[q]) at node $(p.snode[q])", [q])
    end
end

"The part of x (T) with cyclic frequencies k1 … k2 per year."
function band(x, k1, k2)
    T = length(x); y = zeros(T)
    for k in k1:min(k2, T ÷ 2)
        cs = [cospi(2k * (t - 1) / T) for t in 1:T]; sn = [sinpi(2k * (t - 1) / T) for t in 1:T]
        w = (k == 0 || 2k == T) ? 1 / T : 2 / T
        y .+= w .* (sum(x .* cs) .* cs .+ sum(x .* sn) .* sn)
    end
    return y
end

function bands_part(p, A, B)
    ia, ca = storage_all(p, A.e); ib, _ = storage_all(p, B.e)
    base = held_opt(p, A.dnet, ia, ca)
    Δ = ib .- ia
    filt(k1, k2) = (out = similar(Δ); for c in 1:p.C, n in 1:p.N; out[c, :, n] .= band(Δ[c, :, n], k1, k2); end; out)
    println("\n== distance in time: band of the change of the storage injection (per node) added to the sweep-$(A.sweep) state")
    println("fall of the optimum, MEUR (mean of chains; storage cost terms held at $(A.sweep)); rms of the band of the total exchange in GW")
    ev(X) = (base .- held_opt(p, A.dnet, ia .+ X, ca)) ./ 1e6
    rmsT(X) = sqrt(mean(abs2, sum(X; dims=3))) / 1e3
    function line(label, X)
        v = ev(X)
        @printf("  %-22s %8.1f  (chains %s)   rms %7.2f\n", label, mean(v), join((@sprintf("%.0f", x) for x in v), " "), rmsT(X))
        return mean(v)
    end
    full = line("all of the change", Δ)
    Xs = [filt(k1, k2) for (_, k1, k2) in PERIOD_BANDS]
    maximum(abs.(sum(Xs) .- Δ)) < 1e-6 * maximum(abs.(Δ)) || error("bands do not add up to the change")
    single = [line(PERIOD_BANDS[j][1] * " alone", Xs[j]) for j in eachindex(Xs)]
    @printf("  %-22s %8.1f\n", "left over", full - sum(single))
    println("  cumulative, slowest first:")
    for j in 2:length(Xs)
        line("... up to $(PERIOD_BANDS[j][1])", sum(Xs[1:j]))
    end
end

# ---------------------------------------------------------------- upair

const LIMITS = ("gas at zero", "gas at capacity", "energy box", "charge limit", "discharge limit", "spill (discharge limit, inflow)",
                "no exchange (d = 0: charge/discharge switch, hydro at rest)", "none")

"The type of every breakpoint of a line: (t, type) for the two steps (indices into LIMITS)."
function line_marks(pp, l)
    out = Tuple{Float64,Int}[]
    ec, ec1 = DV.clamp01(l.ea), DV.clamp01(l.eb1)
    d = zeros(8)
    for (cg, rb, step) in ((l.cga, l.rba, 1), (l.cgb, l.rbb, 2))
        DV.upair_dkinks!(d, pp, cg, rb)
        for (i, x) in enumerate(d)
            t = step == 1 ? (x + pp.qt) * pp.Δt / pp.h + ec - l.ea1 : ec1 - l.eb - (x + pp.qt) * pp.Δt / pp.h
            type = i == 1 ? 7 : i == 2 ? (pp.qt > 0 ? 6 : 5) : i == 3 ? 4 : i in (4, 7) ? 1 : i in (5, 8) ? 2 : 1
            push!(out, (t, type))
        end
    end
    return out
end

"""
The two ends of the part of the line within `drop`/β of its minimum, and for each end what stops it: the energy box if the
end is the region's, else the breakpoint between the minimum and that end where the outward slope rises most.
"""
function line_ends(pp, l, W, β; drop=3.0)
    n = DV.upair_breaks!(W.ts, W.d, pp, l)
    ts = W.ts[1:n]; F = [DV.upair_F(pp, l, t) for t in ts]
    i0 = argmin(F); lim = F[i0] + drop / β
    marks = line_marks(pp, l)
    res = Tuple{Float64,Int}[]
    for dir in (-1, 1)
        i = i0
        while 1 <= i + dir <= n && F[i+dir] <= lim
            i += dir
        end
        if !(1 <= i + dir <= n)
            push!(res, (ts[i], 3)); continue
        end
        tend = ts[i] + (ts[i+dir] - ts[i]) * (lim - F[i]) / (F[i+dir] - F[i])
        best, at = -Inf, i
        for j in i0:dir:i
            1 <= j + dir <= n || continue
            after = abs(ts[j+dir] - ts[j]) > 1e-14 ? (F[j+dir] - F[j]) / abs(ts[j+dir] - ts[j]) : -Inf
            before = j == i0 ? 0.0 : abs(ts[j] - ts[j-dir]) > 1e-14 ? (F[j] - F[j-dir]) / abs(ts[j] - ts[j-dir]) : 0.0
            after - before > best && ((best, at) = (after - before, j))
        end
        k = findfirst(m -> abs(m[1] - ts[at]) < 1e-9, marks)
        push!(res, (tend, k === nothing ? 8 : marks[k][2]))
    end
    return res
end

"""
The draws of `upair_sweep!` (same generators, same order) on a copy of the state, with what limits each line. Checked
against the kernel: the same final energies.
"""
function upair_part(V, p, A, label; sweeps=3, top=Int[], seed=11)
    T, C, N = p.T, p.C, p.N
    M = V.M
    units = V.units
    e, ω = copy(A.e), copy(A.ω)
    inj, _ = storage_all(p, e)
    r = DV.cost_parts(M, A.S)[1]
    ek, ωk, rk = copy(e), copy(ω), copy(r)
    β = p.βv isa Number ? fill(p.βv, C) : collect(p.βv)
    rec = Vector{NTuple{8,Float64}}()      # unit, held, |t|E MWh, separation d, ΔF, width MWh, limit left, limit right
    for sw in 1:sweeps
        mk() = [MersenneTwister(UInt32[seed, sw, n]) for n in 1:N]
        DV.upair_sweep!(ek, ωk, rk, M, V.ks, V.kg, units, V.P.βv, mk(); ndraw=T)
        rngs = mk()
        for n in unique(u.n for u in units)
            rng = rngs[n]
            mine = [i for i in eachindex(units) if units[i].n == n]
            ps = [DV.upair_params(M, V.ks, V.kg, units[i].q, units[i].g, units[i].n) for i in mine]
            W = DV.UpairWork()
            for k in Random.shuffle!(rng, repeat(1:length(mine), T))
                i = mine[k]; u = units[i]
                es, ys, rs_ = view(e, :, :, u.q), view(ω, :, :, u.g), view(r, :, :, u.n)
                for c in 1:C
                    a = rand(rng, 1:T); b = mod1(a + rand(rng, 1:T-1), T)
                    pp = ps[k][c]; E = pp.ks * pp.h
                    l = DV.upair_line(pp, es, ys, rs_, c, a, b)
                    ends = l.inbox && l.hi > l.lo ? line_ends(pp, l, W, β[c]) : [(0.0, 3), (0.0, 3)]
                    t, ΔF, inbox = DV.upair_move!(es, ys, rs_, pp, c, a, b, β[c], rand(rng), W)
                    sep = mod(b - a, T); sep = min(sep, T - sep)
                    push!(rec, (i, Float64(!inbox), abs(t) * E, sep, ΔF, (ends[2][1] - ends[1][1]) * E, ends[1][2], ends[2][2]))
                end
            end
        end
    end
    dev = maximum(abs.(e .- ek))
    dev < 1e-9 || error("replay differs from the kernel by $dev")
    println("\n== :upair, $label: $(length(units)) units ($(join(("$(count(u -> p.scar[u.q] == cr, units)) $cr" for cr in unique(p.scar[u.q] for u in units)), ", "))), ",
            "$(length(rec)) draws ($sweeps sweeps of T per unit, $C chains); replay equals the kernel (max difference $dev)")
    function summary(name, rows)
        isempty(rows) && return nothing
        n = length(rows)
        sh(f) = count(f, rows) / n
        widths = [x[6] / 1e3 for x in rows]
        @printf("  %-28s draws %7d | held (box guard) %.3f | moved < 1 GWh %.3f, < 10 GWh %.3f, >= 100 GWh %.3f | line width GWh: median %.1f, q90 %.0f\n",
                name, n, sh(x -> x[2] == 1), sh(x -> x[3] < 1e3), sh(x -> x[3] < 1e4), sh(x -> x[3] >= 1e5), median(widths), quantile(widths, 0.9))
        for thr in (1e3, 1e4, 1e5)
            a = [x[4] for x in rows if x[3] >= thr]
            isempty(a) || @printf("      moves >= %4.0f GWh: share %.4f, mean separation %.1f d (median %.0f)\n", thr / 1e3, length(a) / n, mean(a), median(a))
        end
        dF = [x[5] for x in rows]
        @printf("      cost change per draw %+.0f EUR (se %.0f); per sweep and chain %+.2f MEUR\n", mean(dF), std(dF) / sqrt(n), sum(dF) / sweeps / C / 1e6)
        ends = vcat([Int(x[7]) for x in rows if x[2] == 0], [Int(x[8]) for x in rows if x[2] == 0])
        println("      what stops the line (share of line ends): ", join(("$(LIMITS[j]) $(round(count(==(j), ends) / length(ends); digits=3))" for j in eachindex(LIMITS) if count(==(j), ends) > 0), ", "))
    end
    summary("all units", rec)
    for cr in unique(p.scar[u.q] for u in units)
        summary(cr, filter(x -> p.scar[units[Int(x[1])].q] == cr, rec))
    end
    topu = [i for i in eachindex(units) if units[i].q in top]
    isempty(topu) || summary("units with the largest change", filter(x -> Int(x[1]) in topu, rec))
    isempty(top) || println("  of the 12 units with the largest change, :upair moves $(length(topu)): ", join(("$(p.scar[units[i].q]) $(units[i].n)" for i in topu), ", "))
end

# ---------------------------------------------------------------- boxes

function boxes_part(p, states)
    println("\n== share of unit-steps with the energy at its box (all chains; units with capacity, each unit counted alike)")
    for (label, e) in states
        println("  $label")
        for cr in carriers(p)
            qs = [q for q in eachindex(p.scar) if p.scar[q] == cr && energy_TWh(p, q) > 1e-6]
            x = e[:, :, qs]
            sh(f) = count(f, x) / length(x)
            @printf("    %-8s lower: within 0.1%% %.3f, within 1%% %.3f | upper: within 0.1%% %.3f, within 1%% %.3f\n", cr,
                    sh(<=(1e-3)), sh(<=(1e-2)), sh(>=(1 - 1e-3)), sh(>=(1 - 1e-2)))
        end
    end
end

function year_main(args)
    outdir = isempty(args) ? "results/diag76" : args[1]
    ENV["ESM_LP_THREADS"] = "1"
    parts = split(get(ENV, "ESM_YEAR_PART", "floor,swap,bands,upair,boxes"), ",")
    Vs = Dict{String,Any}(); P = Dict{String,Any}(); St = Dict{String,Any}()
    for (name, cfgfile, snap) in STATES
        if !haskey(Vs, cfgfile)
            cfg = ML.load_config(cfgfile)
            cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache")
            Vs[cfgfile] = upair_setup("far"; cfg)
        end
        V = Vs[cfgfile]
        P[name] = (V, problem(V)); St[name] = load_state(V, snap)
    end
    V76, p76 = P["n76_s562"]; A, B = St["n76_s562"], St["n76_s2000"]
    V40, p40 = P["n40_last"]; D = St["n40_last"]
    floors = Dict{String,Any}()
    if "floor" in parts
        for (label, V, p, X, names) in (("40 nodes", V40, p40, D, ["n40_last"]), ("76 nodes", V76, p76, A, ["n76_s562", "n76_s2000"]))
            F = floor_part(V, p, X, label)
            flush(stdout)
            F === nothing && continue
            floors[label] = F
            nstore = count(q -> p.ks[1, q] > 1e-6, eachindex(p.snode))
            th = nstore * p.T / (p.βv isa Number ? p.βv : p.βv[1]) / 1e6
            for nm in names
                h = held_opt(p, St[nm].dnet, St[nm].e)
                @printf("  %-10s optimum with its stores held, MEUR %s | above the floor %s to %s (mean)\n", nm,
                        join((@sprintf("%.1f", v / 1e6) for v in h), " "), @sprintf("%.0f", (mean(h) - F.upper) / 1e6), @sprintf("%.0f", (mean(h) - F.lower) / 1e6))
                @printf("  %-10s storage coordinates %d x %d, thermal value d/beta = %.0f MEUR; (held - floor)/that = %.2f to %.2f\n", "",
                        nstore, p.T, th, (mean(h) - F.upper) / 1e6 / th, (mean(h) - F.lower) / 1e6 / th)
            end
        end
        ML.HDF5.h5open(joinpath(outdir, "year_floor.h5"), "w") do f
            for (label, F) in floors
                g = ML.HDF5.create_group(f, replace(label, " " => "_"))
                g["lower_EUR"] = F.lower; g["upper_EUR"] = F.upper
                g["e_upper"] = F.e; g["e_relaxed"] = F.erelax      # Julia (step, unit); state of charge as a fraction
            end
        end
    end
    top = change_top(p76, A, B)
    if "swap" in parts
        change_tables(p76, A, B)
        swap_part(p76, A, B, top, [u.q for u in V76.units])
        flush(stdout)
    end
    "bands" in parts && (bands_part(p76, A, B); flush(stdout))
    if "upair" in parts
        upair_part(V76, p76, A, "76 nodes, sweep $(A.sweep)"; top)
        upair_part(V40, p40, D, "40 nodes, sweep $(D.sweep)")
        flush(stdout)
    end
    if "boxes" in parts
        states = Any[("76 nodes, sweep $(A.sweep)", A.e), ("76 nodes, sweep $(B.sweep)", B.e)]
        haskey(floors, "76 nodes") && push!(states, ("76 nodes, year LP (upper)", reshape(floors["76 nodes"].e, 1, p76.T, :)))
        boxes_part(p76, states)
        states = Any[("40 nodes, sweep $(D.sweep)", D.e)]
        haskey(floors, "40 nodes") && push!(states, ("40 nodes, year LP (upper)", reshape(floors["40 nodes"].e, 1, p40.T, :)))
        boxes_part(p40, states)
    end
end

"The 12 units with the largest rms change of stored energy."
function change_top(p, A, B)
    rms = [energy_TWh(p, q) * sqrt(mean(abs2, B.e[:, :, q] .- A.e[:, :, q])) for q in eachindex(p.snode)]
    return sortperm(rms; rev=true)[1:12]
end

if abspath(PROGRAM_FILE) == @__FILE__
    year_main(ARGS)
end
