# E40 (docs/valley.md): predictors for moves along the cost-flat valley of the dispatch (the seasonal storage
# pattern). Plain arrays on host device states; nothing here is a kernel.
#
#  * `unit_ranges`: the conditional range of one storage unit's whole-year state of charge given everything else,
#    as LPs over e_t ∈ [0, 1] with the release within [0, rating] and the output change absorbed by a set of
#    closing dispatchable units within their output and headroom (`closure`: the unit's own limits only, the gas
#    unit of its node, the gas of its country, all gas): ranges of the mean stored energy (level) and of the
#    half-year contrast, GWh.
#  * `ehmm_unit!`: the trajectory move as a predictor: one exact embedded-HMM update (Neal, Beal and Roweis 2003)
#    of one storage unit's states of charge with the gas unit of its node following (the UNIT rule: the node's
#    balance unchanged), on lattice pools around the current trajectory (pool of instant t: e_t + h (j − J_t),
#    j = 1…K, J_t uniform, the cut instant τ held), forward filtering and backward sampling of the step
#    potentials β[soc_c + gen_c] (the device's term values, `DV.soc_c`, `DV.gen_c`). The update is exact for the
#    conditional of the unit's states of charge given the follower invariants c_t = y_t − j_t(e)/κ_g and the rest.
#
#   include("device/scripts/valley_predict.jl")   # in a session with opmix_lib.jl loaded (ML, DV)
isdefined(Main, :DV) || include(joinpath(@__DIR__, "opmix_lib.jl"))
using Random, Statistics, Printf

const VJM = ML.JuMP

"""
    unit_ranges(M, S, q, c; Ecap, ks, closure_units, kgc) -> Dict

LP ranges (GWh) of the level L = E mean(e) and of the half-year contrast K = E (mean_H1 e − mean_H2 e) of storage
unit q in chain c of host state S, all other units fixed except `closure_units` (dispatchable device indices; empty:
own limits only), which absorb the output change within their output (down) and headroom (up) at every step. The
release ρ_t = qt − h (e_{t+1} − e_t)/Δt stays within [min(0, ρ⁰_t), max(1, ηout ρ⁰_t)/ηout] (the current value when
it is already outside). Also returns the current L0, K0.
"""
function unit_ranges(M, S, q, c; Ecap, ks, closure_units=nothing, kgc)
    T, Δt = M.T, M.Δt
    h, qt, ηo = M.sh[q], M.sqt[q], M.sηout[q]
    e0 = S.e[c, :, q]
    ρ0 = [qt - h * (e0[mod1(t + 1, T)] - e0[t]) / Δt for t in 1:T]
    dn, up = fill(Inf, T), fill(Inf, T)
    if closure_units !== nothing
        dn .= 0.0; up .= 0.0
        for g in closure_units, t in 1:T
            cap = M.gav[g] * kgc[c, g]; y = clamp(S.ω[c, t, g], 0, 1)
            dn[t] += cap * y; up[t] += cap * (1 - y)
        end
    end
    res = Dict{Symbol,Float64}()
    for (nm, obj, sense) in ((:Lmax, :L, VJM.MAX_SENSE), (:Lmin, :L, VJM.MIN_SENSE), (:Kmax, :K, VJM.MAX_SENSE), (:Kmin, :K, VJM.MIN_SENSE))
        m = VJM.Model(ML.HiGHS.Optimizer); VJM.set_silent(m)
        VJM.@variable(m, 0 <= e[1:T] <= 1)
        VJM.@expression(m, ρ[t=1:T], qt - h * (e[mod1(t + 1, T)] - e[t]) / Δt)
        VJM.@constraint(m, [t=1:T], ρ[t] >= min(0.0, ρ0[t]))
        VJM.@constraint(m, [t=1:T], ηo * ρ[t] <= max(1.0, ηo * ρ0[t]))
        for t in 1:T
            Δ = ηo * ks * (ρ[t] - ρ0[t])
            isfinite(dn[t]) && VJM.@constraint(m, Δ <= dn[t])
            isfinite(up[t]) && VJM.@constraint(m, -Δ <= up[t])
        end
        f = obj === :L ? Ecap * sum(e) / T : Ecap * (sum(e[1:T÷2]) / (T ÷ 2) - sum(e[T÷2+1:T]) / (T - T ÷ 2))
        VJM.@objective(m, sense, f)
        VJM.optimize!(m)
        res[nm] = VJM.termination_status(m) == VJM.OPTIMAL ? VJM.objective_value(m) / 1e3 : NaN
    end
    res[:L0] = Ecap * mean(e0) / 1e3
    res[:K0] = Ecap * (mean(e0[1:T÷2]) - mean(e0[T÷2+1:T])) / 1e3
    return res
end

"Parameters of one storage unit q and its node's gas unit g in chain c (host arrays), for the step potentials."
function ehmm_params(M, q, g, c, ks, kgc)
    return (; Δt=M.Δt, cv=M.c_viol, h=M.sh[q], ηin=M.sηin[q], ηout=M.sηout[q], qt=M.sqt[q], smc=M.smc[q],
            ks=ks[c, q], ws=ks[c, q] + M.κ0, κg=M.gav[g] * kgc[c, g], wg=kgc[c, g] + M.κ0, mc=M.gmc[g])
end

"Step potential (EUR, without β) of storage SoC a → b with the gas follower at its invariant cg (y = cg + j(a,b)/κ_g)."
@inline function ehmm_phi(p, a, b, cg)
    d = DV.soc_d(p.Δt, a, b, p.h, p.qt)
    j = DV.soc_j(d, p.ks, p.ηin, p.ηout)
    y = cg + j / p.κg
    return DV.soc_c(p.Δt, p.cv, a, b, p.ks, p.ws, p.h, p.ηin, p.ηout, p.qt, p.smc) + DV.gen_c(p.Δt, p.cv, y, p.κg, p.wg, p.mc, 0.0, 0.0, 0.0, 0.0)
end

"""
    ehmm_unit!(e, y, p, β, rng; K, hstep, τ) -> (; moved, logZ)

One embedded-HMM update of the states of charge e (T, one unit, modified in place) and its node's gas utilization
y (T, modified in place: y_t = c_t + j_t(e)/κ_g with the invariants c_t of the current state). Pools: instant t ≠ τ
gets e_t + hstep (j − J_t), j = 1…K, J_t uniform on 1…K; instant τ only e_τ. Forward filtering in log space,
backward sampling; exact for the conditional of e given the invariants and everything else (the pool
generation is symmetric: every member of the product of pools generates the same pools with the same
probability). Cost: T K² step potentials.
"""
function ehmm_unit!(e, y, p, β, rng; K::Int=32, hstep::Float64, τ::Int=1)
    T = length(e)
    dvec(a, b) = DV.soc_j(DV.soc_d(p.Δt, a, b, p.h, p.qt), p.ks, p.ηin, p.ηout)
    cinv = [y[t] - dvec(e[t], e[mod1(t + 1, T)]) / p.κg for t in 1:T]
    ord = [mod1(τ + i, T) for i in 0:T-1]                      # instants in order from the cut τ
    pool = Vector{Vector{Float64}}(undef, T)
    J = zeros(Int, T)
    for t in 1:T
        if t == τ
            pool[t] = [e[t]]; J[t] = 1
        else
            J[t] = rand(rng, 1:K)
            pool[t] = [e[t] + hstep * (j - J[t]) for j in 1:K]
        end
    end
    # forward: α over the instants ord[1] = τ, …, ord[T]; then the step back to τ closes the cycle
    α = Vector{Vector{Float64}}(undef, T)
    α[1] = [0.0]
    for i in 2:T
        t0, t1 = ord[i-1], ord[i]
        A, B = pool[t0], pool[t1]
        α[i] = [begin
                    v = α[i-1] .- β .* [ehmm_phi(p, a, b, cinv[t0]) for a in A]
                    mx = maximum(v); mx + log(sum(exp.(v .- mx)))
                end for b in B]
    end
    tl = ord[T]
    vend = α[T] .- β .* [ehmm_phi(p, a, e[τ], cinv[tl]) for a in pool[tl]]
    mx = maximum(vend); logZ = mx + log(sum(exp.(vend .- mx)))
    # backward sampling
    pick = zeros(Int, T)
    w = exp.(vend .- mx); pick[T] = sample_index(rng, w)
    for i in T-1:-1:2
        t0, t1 = ord[i], ord[i+1]
        b = pool[t1][pick[i+1]]
        v = α[i] .- β .* [ehmm_phi(p, a, b, cinv[t0]) for a in pool[t0]]
        m_ = maximum(v); pick[i] = sample_index(rng, exp.(v .- m_))
    end
    pick[1] = 1
    enew = [pool[ord[i]][pick[i]] for i in 1:T]
    moved = 0
    for i in 1:T
        t = ord[i]
        moved += pick[i] != J[t] && t != τ
        e[t] = enew[i]
    end
    for t in 1:T
        y[t] = cinv[t] + dvec(e[t], e[mod1(t + 1, T)]) / p.κg
    end
    return (; moved, logZ)
end

"Index drawn with probability ∝ w."
function sample_index(rng, w)
    u = rand(rng) * sum(w); s = 0.0
    for i in eachindex(w)
        s += w[i]; s >= u && return i
    end
    return length(w)
end

"Total step potential (EUR) of a unit's trajectory e with the follower y (for checks: the conditional's log density up to a constant)."
function ehmm_total(e, y, p)
    T = length(e)
    dvec(a, b) = DV.soc_j(DV.soc_d(p.Δt, a, b, p.h, p.qt), p.ks, p.ηin, p.ηout)
    return sum(ehmm_phi(p, e[t], e[mod1(t + 1, T)], y[t] - dvec(e[t], e[mod1(t + 1, T)]) / p.κg) for t in 1:T)
end
