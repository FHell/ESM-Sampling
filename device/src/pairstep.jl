# Capacity pair-exchange step of the replica sampler (docs/system/sampler.md §11.2, item 5b): after
# the per-unit Langevin step and before the dispatch following, the units of every investable k
# field are paired by a random perfect matching (an odd one out stays), and every pair (a, b) moves
# along its exchange direction at fixed total. With u_i = k_i + κ_s, S = u_a + u_b (held), φ = u_a/S,
# θ = logit φ = log u_a − log u_b, the target in θ at fixed S is ρ(k(θ)) φ(1 − φ) (the Jacobian of
# (k_a, k_b) → (S, φ) is S, a constant), and
#     d log/dθ = φ(1 − φ) S (g_a − g_b) + (1 − 2φ),   g = −β_k ∂K + r s̄_k (the g of the Langevin step),
#     θ' = θ + clamp(η_p d log/dθ, ±c_p) + √(2η_p) ξ,    c_p = `langevin_pair_clip`·√(2η_p),
# reflected at the floors of both units (k ≥ κ_min) and, with `langevin_box`, at their upper bounds
# when the step crosses them from inside (the convention of `lgv_w` in w), once each; a step longer
# than the interval is then held at the bound it passed (floors always, a box bound when the pair
# started inside it); then u_a' = S σ(θ'),
# u_b' = S σ(−θ'). A unit with η_w = 0 (frozen field) is not moved. Cost per field and step: O(n log n)
# for the two sorts of the matching (n units), O(n) for the update.
#
# The matching on the device: per unit class (dispatchable, storage, renewable) the units are
# sorted by key = (slot of their k field) + u, u ~ U(0, 1) per chain and unit, so that every field's
# units form a contiguous block in a uniformly random order; positions 2m − 1 and 2m of a block are a
# pair (static). The update runs on the sorted rows (static column gathers for the partner), a
# second sort by the unit index returns it to the unit order. The pair's normal ξ is the one at the
# sorted position of its first unit (the normals are drawn per sorted position).

"""
Static plan of the pair step for one unit class (U units, or 1 for an empty class): `slot` the
block of every unit (its k field's slot 0, 1, …; the last slot for units of no paired field, which
sort after the blocks), and per sorted position `pp` its partner's position (itself when
unpaired), `isa` whether it is the pair's first unit, `paired`, and `rep` a unit of its field
(the static column of the field's κ_s and η_w).
"""
struct PairPlan
    slot::Vector{Int}
    pp::Vector{Int}
    isa::Vector{Bool}
    paired::Vector{Bool}
    rep::Vector{Int}
    blocks::Vector{Tuple{Int,Int,Int}}       # (k field, first sorted position − 1, units) per block (tests, host)
end

"Pair plan of one unit class from the k field of every unit (`kf`; 0: not investable), U = max(length, 1)."
function pair_plan(kf::Vector{Int})
    U = max(length(kf), 1)
    fields = unique(f for f in kf if f > 0)
    nb = length(fields)
    slot = fill(nb, U)
    for (q, f) in enumerate(kf)
        f > 0 && (slot[q] = findfirst(==(f), fields) - 1)
    end
    pp, isa, paired, rep = collect(1:U), falses(U), falses(U), ones(Int, U)
    blocks = Tuple{Int,Int,Int}[]
    off = 0
    for (b, f) in enumerate(fields)
        us = findall(==(f), kf)
        n = length(us)
        push!(blocks, (f, off, n))
        for j in off+1:off+n
            rep[j] = us[1]
        end
        for m in 1:n÷2
            a, c = off + 2m - 1, off + 2m
            pp[a], pp[c] = c, a
            isa[a] = true
            paired[a] = paired[c] = true
        end
        off += n
    end
    return PairPlan(slot, pp, Vector{Bool}(isa), Vector{Bool}(paired), rep, blocks)
end

"""
    pair_plans(P, ix) -> (g, s, r)

The pair plans of the dispatchable, storage and renewable unit classes (`ix.gidx`, `ix.sidx`,
`ren_units` order). The units of a field must be its nodes (one unit per node index).
"""
function pair_plans(P::ML.Problem, ix::DeviceIndex)
    E = P.E
    gk = [E.gens[g].kf for (g, i) in ix.gidx]
    sk = [E.stors[s].kf for (s, i) in ix.sidx]
    rk = [E.gens[g].kf for (g, i) in ren_units(P)]
    for (kf, idx) in ((gk, ix.gidx), (sk, ix.sidx), (rk, ren_units(P)))
        for f in unique(f for f in kf if f > 0)
            nodes = [idx[q][2] for q in eachindex(kf) if kf[q] == f]
            sort(nodes) == collect(1:length(E.kspecs[f].lo)) || error("pair_plans: the units of k field $f are not its nodes")
        end
    end
    return (g=pair_plan(gk), s=pair_plan(sk), r=pair_plan(rk))
end

"Rows of X (B, U) sorted along dimension 2 by `key`, with the payloads: (key, payloads…) sorted (stable)."
function sort_rows(key, xs...)
    p = sortperm(key; dims=2)
    return (key[p], map(x -> x[p], xs)...)
end
function sort_rows(key::Reactant.TracedRArray, xs::Reactant.TracedRArray...)
    return Reactant.Ops.sort(key, xs...; comparator=(a, b, _...) -> isless(a, b), dimension=2, is_stable=true)
end

"Logarithm of max(x, tiny) (no domain error on the masked lanes of the plain-array form)."
safelog(x) = log.(max.(x, 1e-30))

"θ-drift d log/dθ = φ(1 − φ) S (g_a − g_b) + (1 − 2φ) of the pair (u_a, u_b) = k + κ_s, S = u_a + u_b, φ = u_a/S."
pair_drift(uA, uB, gA, gB) = (S = uA .+ uB; (uA .* uB ./ S) .* (gA .- gB) .+ (uB .- uA) ./ S)

"""
    pair_core(kA, kB, gA, gB, hA, hB, ξ, κ; ηp, clip_sd, κmin, box) -> (uA', uB', S, nclip, ok)

The pair update in θ = log u_a − log u_b at fixed S = u_a + u_b, elementwise (module comment):
returns the new u_a' = S σ(θ'), u_b' = S σ(−θ'), the total, whether the drift was clipped, and
`ok`: the pair can move (S > 2(κ_min + κ_s): room above both floors).
"""
function pair_core(kA, kB, gA, gB, hA, hB, ξ, κ; ηp, clip_sd, κmin, box::Bool)
    uA, uB = kA .+ κ, kB .+ κ
    S = uA .+ uB
    θ = safelog(uA) .- safelog(uB)
    d = pair_drift(uA, uB, gA, gB)
    cl = clip_sd * sqrt(2 * ηp)
    dθ = ηp .* d
    nclip = abs.(dθ) .> cl
    θ1 = θ .+ clamp.(dθ, -cl, cl) .+ sqrt(2 * ηp) .* ξ
    f = κmin .+ κ                                                   # floor of u
    tlo = safelog(f) .- safelog(S .- f)                             # u_a ≥ f
    thi = safelog(S .- f) .- safelog(f)                             # u_b ≥ f
    θ1 = ifelse.(θ1 .< tlo, 2 .* tlo .- θ1, θ1)
    θ1 = ifelse.(θ1 .> thi, 2 .* thi .- θ1, θ1)
    if box
        uAm, uBm = max.(hA, κmin + 1.0) .+ κ, max.(hB, κmin + 1.0) .+ κ  # u_a ≤ uAm, u_b ≤ uBm
        bhi = ifelse.(S .> uAm, safelog(uAm) .- safelog(S .- uAm), Inf)
        blo = ifelse.(S .> uBm, safelog(S .- uBm) .- safelog(uBm), -Inf)
        θ1 = ifelse.((θ1 .> bhi) .& (θ .<= bhi), max.(2 .* bhi .- θ1, tlo), θ1)
        θ1 = ifelse.((θ1 .< blo) .& (θ .>= blo), min.(2 .* blo .- θ1, thi), θ1)
        θ1 = ifelse.(θ .<= bhi, min.(θ1, bhi), θ1)                    # a step longer than the interval: held at the bound
        θ1 = ifelse.(θ .>= blo, max.(θ1, blo), θ1)
    end
    θ1 = clamp.(θ1, tlo, thi)
    ok = S .> 2 .* f
    return S ./ (1 .+ exp.(-θ1)), S ./ (1 .+ exp.(θ1)), S, nclip, ok
end

"""
    pair_step(k, g, hi, κu, η, u, ξ, pl; ηp, clip_sd, κmin, box) -> (k′, nclip)

The pair-exchange step of one unit class: k, g (B, U) the capacities after the Langevin step and the
step's gradient g = −β_k∂K + r s̄_k, hi (U,) the upper bounds, κu (U,) κ_s per unit, η (1 or B, U) the
Langevin steps (η_w = 0: frozen), u (B, U) uniforms of the matching (per unit), ξ (B, U) normals (per
sorted position), `pl` the class's `PairPlan`. Returns the new capacities and the number of
clipped pair drifts per row (B,).
"""
function pair_step(k, g, hi, κu, η, u, ξ, pl::PairPlan; ηp, clip_sd, κmin, box::Bool)
    B, U = size(k)
    any(pl.paired) || return k, vec(sum(0.0 .* k; dims=2))
    key = reshape(pl.slot, 1, :) .+ u
    idx = 0.0 .* k .+ reshape(Float64.(1:U), 1, :)
    hb = 0.0 .* k .+ reshape(hi, 1, :)
    _, ks, gs, hs, is = sort_rows(key, k, g, hb, idx)
    κ = reshape(κu[pl.rep], 1, :)
    ηs = η[:, pl.rep]
    A = reshape(pl.isa, 1, :)
    pp = pl.pp
    kp, gp, hp, ξp = ks[:, pp], gs[:, pp], hs[:, pp], ξ[:, pp]
    kA, kB = ifelse.(A, ks, kp), ifelse.(A, kp, ks)
    gA, gB = ifelse.(A, gs, gp), ifelse.(A, gp, gs)
    hA, hB = ifelse.(A, hs, hp), ifelse.(A, hp, hs)
    ξA = ifelse.(A, ξ, ξp)
    uA1, uB1, _, ncl, ok = pair_core(kA, kB, gA, gB, hA, hB, ξA, κ; ηp, clip_sd, κmin, box)
    mv = reshape(pl.paired, 1, :) .& (ηs .> 0) .& ok
    kn = ifelse.(mv, ifelse.(A, uA1 .- κ, uB1 .- κ), ks)
    nclip = vec(sum(ifelse.(mv .& A .& ncl, 1.0, 0.0); dims=2))
    _, kback = sort_rows(is, kn)
    return kback, nclip
end
