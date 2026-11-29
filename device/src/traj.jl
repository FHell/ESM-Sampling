# The trajectory move as a device family `:traj` (docs/system/moves/storage.md, "Trajectory move"; docs/valley.md, E40).
# The array-form ground truth is `ehmm_apply!` (ehmm.jl); this file is the same draw written for the device loop:
# B sites per round (long storage units at distinct nodes), C chains batched, the instants a traced loop (`@trace for`:
# no unrolling of T steps), the cut instant and the lattice step drawn from the round's uniforms on the device (a
# static site table: no host redraw).
#
# Site (static): storage unit s with at least `slong_hours` hours of storage, its follower g = the node's dispatchable
# without fleet commitment of the highest marginal cost (`traj_follower`), node n; the instants' columns of s, g, n in
# the flat state (`ce`, `cw`, `cr`, natural order 1…T); the ladder `hl` of lattice steps as fractions of the rated
# energy per step min(k_s, κ_g) Δt (per chain, from the chain parameters: a parameter of the target, not of the
# state); the pool index grid `kk` = 1…K.
# Uniforms per site and chain: u[1] the cut τ = 1 + ⌊u T⌋ and u[2] the ladder entry (both read from chain 1: one cut
# and one step per site), u[3 … T+2] the pool positions J_t of the instants, u[T+3 … 2T+2] the backward draws
# (`traj_udim`). The rounds' uniforms of the other families are unchanged (`udims`).
#
# Cost per site and chain: T K² step potentials (the forward pass) + T K (the backward pass); a round holds one
# unit per node, a sweep the long storage units in O(1) rounds: O(T N K²) per sweep and chain.

"The pool size K of the trajectory family and its ladder of lattice steps (fractions of min(k_s, κ_g) Δt): plan defaults."
const TRAJ_K = Ref(64)
const TRAJ_STEPS = Ref((1 / 32, 1 / 8, 1 / 2))

"Uniforms per site and chain of a :traj round at T instants: cut, ladder entry, pool positions, backward draws."
traj_udim(T) = 2 + 2T

"Uniform dimensions of a round of family f (C, B, 3) for the line families; :traj its own (`traj_udim`)."
udims(::Val, C, B, tab) = Val((C, B, 3))
udims(::Val{:traj}, C, B, tab) = Val((C, B, traj_udim(size(tab.ce, 2))))
"""
`obarrier(xs...)`: the arrays unchanged; traced, through one `stablehlo.optimization_barrier` (the compiler may not move a
computation on its results out of the loop that made them, nor batch it over the loop's iterations).
"""
obarrier(xs...) = xs
obarrier(xs::Reactant.TracedRArray...) = Reactant.Ops.optimization_barrier(xs...)

"Uniforms per site and chain of a round of family f with device table `tab` (the third of `udims`): for given uniforms."
udim(f::Symbol, tab) = f === :traj ? traj_udim(size(tab.ce, 2)) : 3

"""
The follower of storage unit s's node for the trajectory move: the dispatchable without fleet commitment with the
highest marginal cost (the flexible unit of the node; gas in the PyPSA-Eur models), 0 when there is none.
"""
function traj_follower(tp::Topo, M::DeviceModel, s)
    best, bmc = 0, -Inf
    for g in tp.nodegens[tp.snode[s]]
        (M.guc[g] > 0 || M.ghi[g] <= 0) && continue
        if M.gmc[g] > bmc
            best, bmc = g, M.gmc[g]
        end
    end
    return best
end

"Rounds of the trajectory family: the j-th long storage unit with a follower at every node, one site (s, g) per unit."
function traj_rounds(tp::Topo, M::DeviceModel)
    T = tp.T
    T >= 4 || return Vector{Vector{Tuple}}()
    units = [[(s, traj_follower(tp, M, s)) for s in tp.nodestor[n] if M.sh[s] >= tp.ctx.slong_hours] for n in 1:tp.N]
    units = [filter(x -> x[2] > 0, u) for u in units]
    return [Tuple[units[n][j] for n in 1:tp.N if length(units[n]) >= j] for j in 1:maximum(length.(units); init=0)]
end

function traj_cols(tp::Topo, site)
    T = tp.T
    s, g = site
    n = tp.snode[s]
    return (s=s, g=g, n=n, ce=[colτ(T, τ, s) for τ in 1:T], cw=[colτ(T, τ, g) for τ in 1:T], cr=[colτ(T, τ, n) for τ in 1:T],
            hl=collect(Float64, tp.ctx.traj_steps), kk=collect(1.0:tp.ctx.traj_k))
end

family_rounds(::Val{:traj}, tp::Topo, M::DeviceModel, cls, rng) = traj_rounds(tp, M)
site_cols(::Val{:traj}, tp::Topo, site, D::Int) = traj_cols(tp, site)
FOOT[:traj] = [(:ce, :e, true), (:cw, :ω, true), (:cr, :r, true)]

"Float array → Int64 array (indices computed on the device from uniforms)."
toint(x::AbstractArray) = Int64.(x)
toint(x::Reactant.TracedRArray) = Reactant.Ops.convert(Reactant.TracedRArray{Int64,ndims(x)}, Reactant.TracedUtils.materialize_traced_array(x))

"Log-sum-exp over dimension 3 of (C, B, K, K'), → (C, B, K')."
function lse3(x)
    m = maximum(x; dims=3)
    m = ifelse.(m .> -Inf, m, 0.0)
    return rs(m .+ log.(sum(exp.(x .- m); dims=3)), size(x, 1), size(x, 2), size(x, 4))
end

"""
    do_round(Val(:traj), st, cp, sp, k, tab, r, u) -> (st, moved, (root, nothing, nothing))

One round of trajectory moves (B sites, C chains) with the uniforms u (C, B, 2T + 2). The draw equals `ehmm_apply!` of
every site with the same cut, step and uniforms (to round-off). No guard can hold a site (no root count, no slope-jump
cap, no hard bounds): the root mask is false. `moved` (C, B, 1): the instants whose pool entry changed.
"""
function do_round(::Val{:traj}, st::FlatState, cp, sp, k::Consts, tab, r, u)
    C = size(st.e, 1)
    ce, cw, cr = tab.ce[:, :, r], tab.cw[:, :, r], tab.cr[:, :, r]
    B, T = size(ce)
    K = size(tab.kk, 2)
    nL = size(tab.hl, 2)
    on = rs(tab.on[:, r], 1, B)                                         # (1, B)
    s, g = tab.s[:, r], tab.g[:, r]
    z = 0.0 .* rs(on, 1, B) .+ 0.0 .* st.e[:, 1:1]                       # (C, B) zeros of the state's type
    # per-site parameters (C, B) and scalars per site (1, B)
    v(x) = rs(x, 1, B)
    ks, ws = g3(cp.ks, s)[:, :, 1] .+ z, g3(cp.ws, s)[:, :, 1] .+ z
    κg, wg, plo = g3(cp.κg, g)[:, :, 1] .+ z, g3(cp.wg, g)[:, :, 1] .+ z, g3(cp.plo, g)[:, :, 1] .+ z
    h, ηin, ηout, qt, smc = v(sp.sh[s]), v(sp.sηin[s]), v(sp.sηout[s]), v(sp.sqt[s]), v(sp.smc[s])
    mc, clo, chi, hv = v(sp.gmc[g]), v(sp.clo[g]), v(sp.chi[g]), v(sp.hv[g])
    # the cut and the ladder entry per site (chain 1's uniforms), the lattice step per chain (state-of-charge units)
    τ0 = floor.(rs(u[1, :, 1], 1, B) .* T)                               # 0 … T−1: the cut is instant τ0 + 1
    le = floor.(rs(u[1, :, 2], 1, B) .* nL)                              # ladder entry 0 … nL−1
    frac = sum(tab.hl[:, :, r] .* (rs(0.0:nL-1, 1, nL) .== rs(le, B, 1)); dims=2)        # (B, 1)
    hE = rs(frac, 1, B) .* min.(ks, κg) .* k.Δt                          # MWh (C, B)
    hs = hE ./ (ks .* h)
    # rotation: rotated instant i = 1 … T is natural instant mod(τ0 + i − 1, T) + 1
    sr = rs(τ0, B, 1) .+ rs(0.0:T-1, 1, T)
    rot = ifelse.(sr .>= T, sr .- T, sr)                                 # (B, T) natural instant − 1
    ri = toint(rot)
    gat(X, c1) = rs(X[:, rs(rs(c1[:, 1], B, 1) .+ ri, B * T)], C, B, T)    # columns of the instants in rotated order
    er, yr, rr = gat(st.e, ce), gat(st.ω, cw), gat(st.r, cr)
    sh3(x) = rs(x, size(x, 1), size(x, 2), 1)
    nxt(X) = cat(X[:, :, 2:T], X[:, :, 1:1]; dims=3)                    # the next instant in rotated order (cyclic)
    jfun(a, b) = soc_j.(soc_d.(k.Δt, a, b, sh3(h), sh3(qt)), sh3(ks), sh3(ηin), sh3(ηout))
    j0 = jfun(er, nxt(er))
    cg = yr .- j0 ./ sh3(κg)
    rb = rr .- j0 .+ sh3(κg) .* clamp.(yr, 0.0, 1.0)
    # pools (C, B, T, K): e + h (k − J); the cut (rotated instant 1) only entry 1
    uJ = rs(u[:, :, 3:T+2], C, B * T)[:, rs(rs(1:B, B, 1) .+ B .* ri, B * T)]   # (C, B·T): u of the natural instants, rotated
    J = clamp.(1.0 .+ floor.(rs(uJ, C, B, T) .* K), 1.0, Float64(K))
    kk = rs(tab.kk[1, :, r], 1, 1, 1, K)
    f1 = zeros(1, 1, T); f1[1, 1, 1] = 1.0                              # the cut (host constant: a Float mask)
    Jr = J .* (1.0 .- f1) .+ f1                                          # the cut: entry 1 (its other entries are masked by −Inf)
    # memory-lean: the pools are not stored; the pool of rotated instant i is er_i + h (k − J_i), made where it is used. The step
    # potentials of an instant are made inside the loops from pools tied to the carried messages by an optimization barrier, so the
    # compiler cannot hoist or batch them out of the loop into one (T, C, B, K, K) array (H23 line 3: 114 GiB at 40 × 6 h, K = 256).
    poolat(i) = rs(er[:, :, i], size(er, 1), size(er, 2), 1) .+ rs(hs, size(hs, 1), size(hs, 2), 1) .*
                (rs(kk, 1, 1, size(kk, 4)) .- rs(Jr[:, :, i], size(Jr, 1), size(Jr, 2), 1))     # (C, B, K)
    p4(x) = rs(x, size(x, 1), size(x, 2), 1, 1)
    ϕ(a, b, cgi, rbi) = traj_phi.(k.Δt, k.cv, k.cshed, k.cdump, p4(h), p4(ηin), p4(ηout), p4(qt), p4(smc), p4(ks), p4(ws), p4(κg),
                                  p4(wg), p4(mc), p4(clo), p4(chi), p4(plo), p4(hv), a, b, p4(cgi), p4(rbi))
    # forward filtering: A[:, :, i, :] the log weight of the paths from the cut to entry k of rotated instant i (C·B·T·K: the only
    # array with T and K; per instant C·B·K² step potentials)
    A = 0.0 .* rs(er, C, B, T, 1) .* kk .- Inf                          # (traced: no C·B·T·K host constant in the program)
    A[:, :, 1, :] = ifelse.(rs(kk .== 1.0, 1, 1, K), 0.0, -Inf) .+ 0.0 .* rs(er[:, :, 1], C, B, 1)
    β = k.β
    pa = poolat(1)                                                       # the carried pool of the previous instant
    @trace for i in 2:T
        n1, n2, n4 = size(A, 1), size(A, 2), size(A, 4)                  # (sizes read inside the traced loop body)
        # every per-instant input passes an optimization barrier with the carried messages: without it the compiler moves the
        # potentials, or only the broadcasts of the instant's columns to K × K, out of the loop and batches them over all
        # instants (C·B·K²·(T−1); test_traj.jl checks the largest array of the optimised program)
        pa_, pb, Ap, cgi, rbi = obarrier(pa, poolat(i), A[:, :, i-1, :], cg[:, :, i-1], rb[:, :, i-1])
        a = rs(pa_, n1, n2, n4, 1)
        b = rs(pb, n1, n2, 1, n4)
        lw = rs(Ap, n1, n2, n4, 1) .- β .* ϕ(a, b, cgi, rbi)
        A[:, :, i, :] = lse3(lw)
        pa = pb
    end
    # backward sampling from the last instant before the cut; inverse CDF on the prefix sums
    uB = rs(u[:, :, T+3:2T+2], C, B * T)[:, rs(rs(1:B, B, 1) .+ B .* ri, B * T)]
    uB = rs(uB, C, B, T)
    newr = er .+ 0.0
    pick = J .+ 0.0
    bval = er[:, :, 1]
    @trace for jj in 1:T-1
        n1, n2, n3, n4 = size(A, 1), size(A, 2), size(A, 3), size(A, 4)
        i = n3 + 1 - jj
        pi_, bv, Ai, cgi, rbi = obarrier(poolat(i), bval, A[:, :, i, :], cg[:, :, i], rb[:, :, i])
        a = rs(pi_, n1, n2, n4, 1)
        bb = rs(bv, n1, n2, 1, 1)
        lw = rs(Ai, n1, n2, n4) .- β .* rs(ϕ(a, bb, cgi, rbi), n1, n2, n4)
        m = maximum(lw; dims=3)
        w = exp.(lw .- m)
        cs = permutedims(cumsum1(permutedims(w, (3, 1, 2))), (2, 3, 1))   # prefix sums over the entries (`cumsum1`)
        tot = cs[:, :, n4:n4]
        kf = min.(1.0 .+ rs(sum(ifelse.(cs .< rs(uB[:, :, i], n1, n2, 1) .* tot, 1.0, 0.0); dims=3), n1, n2), Float64(n4))
        val = rs(sum(pi_ .* (rs(kk, 1, 1, n4) .== rs(kf, n1, n2, 1)); dims=3), n1, n2)
        newr[:, :, i] = val
        pick[:, :, i] = kf
        bval = val
    end
    # commit: the unit's states of charge, the follower at its invariant, the node's residual; masked by `on`
    jn = jfun(newr, nxt(newr))
    yn = cg .+ jn ./ sh3(κg)
    rn = rb .+ jn .- sh3(κg) .* clamp.(yn, 0.0, 1.0)
    m3 = rs(on, 1, B, 1)
    cols(c1) = rs(rs(c1[:, 1], B, 1) .+ ri, B * T)
    e2 = scadd(st.e, cols(ce), rs((newr .- er) .* m3, C, B * T))
    ω2 = scadd(st.ω, cols(cw), rs((yn .- yr) .* m3, C, B * T))
    r2 = scadd(st.r, cols(cr), rs((rn .- rr) .* m3, C, B * T))
    moved = sum(ifelse.(pick .!= Jr, 1.0, 0.0) .* m3; dims=3)
    return FlatState(st.θ, ω2, st.uc, e2, st.u, r2), moved, (rs(0.0 .* moved, C, B, 1) .> 1.0, nothing, nothing)
end
