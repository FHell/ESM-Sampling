# Trajectory move for storage (E40, docs/valley.md): one exact embedded-HMM update (Neal, Beal and Roweis 2003) of a
# storage unit's whole cycle of states of charge, with the dispatchable unit of its node following (the UNIT rule: the
# node's injection unchanged while the follower stays inside its box). Array form on host node arrays (C chains
# vectorized), the ground truth for a device version.
#
# Site: storage column q, follower column g at the same node n, cut instant τ (held), lattice step hE (MWh).
# Pools: instant t ≠ τ gets e_t + h (k − J_t), k = 1…K, h = hE / (k_s h_s) (state-of-charge units), J_t = 1 + ⌊u K⌋
# from a uniform u; instant τ only e_τ. Every member x' of the product of pools generates the same pools with the
# same probability K^{−(T−1)} (J'_t = the index of x'_t), so drawing a path from the product with probability
# ∝ π(path) leaves π invariant (the pools are an auxiliary variable with a symmetric conditional).
#
# π restricted to the move: the follower keeps its invariant c_t = y_t − j_t(e)/κ_g (j_t the storage load of step t,
# κ_g the follower's capacity in MW), so the conditional of e given c and everything else is ∝ ∏_t exp(−β φ_t(e_t, e_{t+1}))
# with φ_t the device's term values that depend on (e_t, e_{t+1}, y_t): `soc_c` of step t, `gen_c` of the follower at
# step t, and the node's balance `bal_val` (the residual moves only where the follower's output saturates). The map
# (e, y) → (e, c) has unit Jacobian. Forward filtering (log space) from τ around the cycle, backward sampling.
# Cost per site and chain: T K² step potentials.

"""
A site of the trajectory move: storage column, follower column (a dispatchable without fleet commitment at the
same node), node, cut instant, lattice step hE (MWh; a number, or a (C,) vector per chain).
"""
struct EhmmSite{H}
    q::Int
    g::Int
    n::Int
    τ::Int
    hE::H
end

"""
Parameters of a site for all chains: (C,) vectors of the capacities, the follower's vintage split and the lattice
step in state-of-charge units, scalars of the unit and the follower (the `gen_c` arguments of `cost_parts`).
"""
function ehmm_site_params(M, ks, kg, s::EhmmSite)
    ksq = ks[:, s.q]; kgg = kg[:, s.g]
    oldfirst = M.gmc0[s.g] <= M.gmc[s.g]
    qv = min.(M.gk0[s.g], kgg)
    plo = M.gav[s.g] .* (oldfirst ? qv : kgg .- qv)
    hv = Float64((M.gk0[s.g] > 0) & (M.gmc0[s.g] != M.gmc[s.g]))
    return (; Δt=M.Δt, cv=M.c_viol, cshed=M.c_shed, cdump=M.c_dump, h=M.sh[s.q], ηin=M.sηin[s.q], ηout=M.sηout[s.q], qt=M.sqt[s.q],
            smc=M.smc[s.q], mc=M.gmc[s.g], clo=oldfirst ? M.gmc0[s.g] : M.gmc[s.g], chi=oldfirst ? M.gmc[s.g] : M.gmc0[s.g], hv=hv,
            plo=plo, ks=ksq, ws=ksq .+ M.κ0, κg=M.gav[s.g] .* kgg, wg=kgg .+ M.κ0, hstep=s.hE ./ (ksq .* M.sh[s.q]))
end

"Storage load j (MW, charging positive) of SoC a → b: the device's `soc_j` of `soc_d`."
@inline ehmm_j(p, ks, a, b) = soc_j(soc_d(p.Δt, a, b, p.h, p.qt), ks, p.ηin, p.ηout)

"""
Step potential (EUR) of SoC a → b at a step whose follower invariant is cg and whose residual without this unit's
load and the follower's output is rb (all chain-wise broadcastable).
"""
@inline ehmm_phi(p, ks, ws, κg, wg, plo, a, b, cg, rb) =
    traj_phi(p.Δt, p.cv, p.cshed, p.cdump, p.h, p.ηin, p.ηout, p.qt, p.smc, ks, ws, κg, wg, p.mc, p.clo, p.chi, plo, p.hv, a, b, cg, rb)

"""
The step potential, elementwise (EUR): `soc_c` of the storage step a → b, `gen_c` of the follower at its utilization
y = cg + j/κg, `bal_val` of the node's residual rb + j − κg clamp(y) (j the storage load of the step).
"""
@inline function traj_phi(Δt, cv, cshed, cdump, h, ηin, ηout, qt, smc, ks, ws, κg, wg, mc, clo, chi, plo, hv, a, b, cg, rb)
    d = soc_d(Δt, a, b, h, qt)
    j = soc_j(d, ks, ηin, ηout)
    y = cg + j / κg
    r = rb + j - κg * clamp01(y)
    return soc_c(Δt, cv, a, b, ks, ws, h, ηin, ηout, qt, smc) + gen_c(Δt, cv, y, κg, wg, mc, clo, chi, plo, hv) +
           bal_val(Δt, cshed, cdump, r)
end

"Instants in cycle order from the cut: ord[i] = mod1(τ + i − 1, T)."
ehmm_order(T, τ) = [mod1(τ + i - 1, T) for i in 1:T]

"""
    ehmm_prepare(e, y, r, p, τ, uJ; K) -> NamedTuple

The pools and invariants of a site for all chains: e (C,T) states of charge of the unit, y (C,T) follower utilizations,
r (C,T) the node's residual; uJ (C,T) uniforms for the pool positions. Returns pool (C,T,K), J (C,T), the invariants
cg (C,T), the residual base rb (C,T) and the order.
"""
function ehmm_prepare(e, y, r, p, τ, uJ; K::Int)
    C, T = size(e)
    nx(t) = mod1(t + 1, T)
    j0 = [ehmm_j(p, p.ks[c], e[c, t], e[c, nx(t)]) for c in 1:C, t in 1:T]
    κ = reshape(p.κg, C, 1)
    cg = y .- j0 ./ κ
    rb = r .- j0 .+ κ .* clamp.(y, 0.0, 1.0)
    J = clamp.(1 .+ floor.(Int, uJ .* K), 1, K)
    J[:, τ] .= 1
    hs = reshape(p.hstep, C, 1, 1)
    pool = reshape(e, C, T, 1) .+ hs .* (reshape(1:K, 1, 1, K) .- reshape(J, C, T, 1))
    pool[:, τ, :] .= e[:, τ]                                  # only entry 1 is valid at τ
    return (; pool, J, cg, rb, ord=ehmm_order(T, τ), K, τ)
end

"Step potentials (C, K_from, K_to) of step t (from instant t to t+1) between the pools."
function ehmm_step_phi(p, pr, t)
    C, T, K = size(pr.pool)
    t1 = mod1(t + 1, T)
    a = reshape(pr.pool[:, t, :], C, K, 1)
    b = reshape(pr.pool[:, t1, :], C, 1, K)
    sh(x) = reshape(x, C, 1, 1)
    return ehmm_phi.(Ref(p), sh(p.ks), sh(p.ws), sh(p.κg), sh(p.wg), sh(p.plo), a, b, sh(pr.cg[:, t]), sh(pr.rb[:, t]))
end

"Log-sum-exp over dimension 2 of (C, K, K'), → (C, K')."
function lse2(x)
    m = maximum(x; dims=2)
    m = ifelse.(isfinite.(m), m, 0.0)
    return dropdims(m .+ log.(sum(exp.(x .- m); dims=2)); dims=2)
end

"""
    ehmm_forward(p, pr, β) -> (α (C,T,K) log forward messages in cycle order, ϕ the step potentials (T of (C,K,K)), logZ (C,))

α[:, i, k]: log of the summed weight of the paths from the cut to pool entry k of instant ord[i]; entry 1 at the cut.
"""
function ehmm_forward(p, pr, β)
    C, T, K = size(pr.pool)
    ord = pr.ord
    α = fill(-Inf, C, T, K)
    α[:, 1, 1] .= 0.0
    ϕ = Vector{Array{Float64,3}}(undef, T)
    for i in 2:T
        t0 = ord[i-1]
        ϕ[t0] = ehmm_step_phi(p, pr, t0)
        α[:, i, :] .= lse2(reshape(α[:, i-1, :], C, K, 1) .- β .* ϕ[t0])
    end
    tl = ord[T]
    ϕ[tl] = ehmm_step_phi(p, pr, tl)
    logZ = lse2(reshape(α[:, T, :], C, K, 1) .- β .* ϕ[tl])[:, 1]   # back to entry 1 of the cut
    return α, ϕ, logZ
end

"Index of each row of w (C, K, nonnegative) drawn by the inverse CDF with the uniforms u (C,)."
function ehmm_pick(w, u)
    C, K = size(w)
    cs = cumsum(w; dims=2)
    tot = cs[:, K]
    return [min(K, 1 + count(<(u[c] * tot[c]), view(cs, c, :))) for c in 1:C]
end

"Backward conditional weights (C, K) of the entries of instant ord[i] given the entry `next` (C,) of instant ord[i+1] (or the cut)."
function ehmm_back_weights(α, ϕ, pr, β, i, next)
    C, T, K = size(pr.pool)
    t0 = pr.ord[i]
    lw = [α[c, i, k] - β * ϕ[t0][c, k, next[c]] for c in 1:C, k in 1:K]
    m = maximum(lw; dims=2)
    return exp.(lw .- m)
end

"""
    ehmm_backward(α, ϕ, pr, β, uB) -> pick (C, T) pool indices in instant order

Backward sampling with the uniforms uB (C, T): the last instant before the cut given the cut, then each earlier one.
"""
function ehmm_backward(α, ϕ, pr, β, uB)
    C, T, K = size(pr.pool)
    ord = pr.ord
    pick = ones(Int, C, T)
    next = ones(Int, C)                                       # the cut's entry
    for i in T:-1:2
        w = ehmm_back_weights(α, ϕ, pr, β, i, next)
        k = ehmm_pick(w, uB[:, ord[i]])
        pick[:, ord[i]] .= k
        next = k
    end
    pick[:, ord[1]] .= 1
    return pick
end

"""
    ehmm_apply!(e, ω, r, M, ks, kg, s::EhmmSite, β, uJ, uB; K) -> NamedTuple

One trajectory move at site s for every chain, on host node arrays e (C,T,U_s), ω (C,T,U_g), r (C,T,N) (the residual
cache, kept consistent), with clamped capacities ks (C,U_s), kg (C,U_g) and uniforms uJ, uB (C,T). Returns the change of
the operation cost per chain (EUR, from the step potentials), the log normaliser and the moved instants per chain.
"""
function ehmm_apply!(e, ω, r, M, ks, kg, s::EhmmSite, β, uJ, uB; K::Int=32)
    p = ehmm_site_params(M, ks, kg, s)
    ec = e[:, :, s.q]; yc = ω[:, :, s.g]; rc = r[:, :, s.n]
    C, T = size(ec)
    pr = ehmm_prepare(ec, yc, rc, p, s.τ, uJ; K=K)
    α, ϕ, logZ = ehmm_forward(p, pr, β)
    pick = ehmm_backward(α, ϕ, pr, β, uB)
    nx(t) = mod1(t + 1, T)
    old = [sum(ϕ[t][c, pr.J[c, t], pr.J[c, nx(t)]] for t in 1:T) for c in 1:C]
    new = [sum(ϕ[t][c, pick[c, t], pick[c, nx(t)]] for t in 1:T) for c in 1:C]
    enew = [pr.pool[c, t, pick[c, t]] for c in 1:C, t in 1:T]
    jn = [ehmm_j(p, p.ks[c], enew[c, t], enew[c, nx(t)]) for c in 1:C, t in 1:T]
    κ = reshape(p.κg, C, 1)
    ynew = pr.cg .+ jn ./ κ
    e[:, :, s.q] .= enew
    ω[:, :, s.g] .= ynew
    r[:, :, s.n] .= pr.rb .+ jn .- κ .* clamp.(ynew, 0.0, 1.0)
    moved = vec(sum(pick .!= pr.J; dims=2))
    return (; dcost=new .- old, logZ, moved, pick, J=pr.J, pool=pr.pool)
end
