# Long-range storage moves (CPU `prep_slong!`, `storage_long_sweep!`, docs/system/moves/storage.md):
# `slong` raises the state of charge of one unit at the cyclic instants a+1 … a+L (energy from step a
# to step b = a+L), compensated at the two end steps at the unit's node (share-preserving with the
# nominal requirement `soc_qadj`, or the learned rule); `slevel` raises every instant (L = T, no
# compensation).
#
#   :slong   plateaus, share-preserving (models without requirement tracking)
#   :slongL  plateaus, linear
#   :slevel  the level move (any model: no compensation)
#
# First-exit region (docs/system/moves/storage.md, "Device: the first-exit region"). Every raised
# instant moves by the same t, so a step with both instants raised changes neither its power nor its
# cost while every raised instant stays in its box [0, 1]: for t in R = [−min_j e_j, 1 − max_j e_j]
# over the raised instants j. The line draw is restricted to R (hard bounds of the line, `linelim`),
# and a site with a raised instant outside the box stays at t = 0 (the box guard). R is a property of
# the line (R at s(t′) is R − t′), so the restricted draw keeps the line target invariant. A plateau
# site then holds only its two end steps: their SoC terms (step a with its end instant raised, step b
# with its start instant raised), the node's balance slot at each, the node's G compensation columns
# (slots 1, 2) with their commitment terms; and the two ends of R, from two masked reductions (min and
# max of e over the raised instants: elementwise reads, no terms, no slope-jump entries). The raised
# instants (every step's start instant, in the order a, b, then the other steps from a+1 on, with the
# 0/1 profile `wa`) are read for the reductions and written by the commit (one scatter-add). A level
# site holds the instants of every step and no term: inside R its potential is flat, the draw uniform
# on R. The device draws L uniformly on 2 … T−1 (the CPU on 1 … T−1: L = 1 is the `tsoc` move), a
# uniformly on 1 … T, per unit and sweep one level move and `slong_moves` plateaus (the plan's
# `tp.ctx`, the CPU's `storage_long_moves`), one storage slot per node and round, for the units with at
# least `slong_hours` hours of storage (`storage_long_hours`; κ_s ≥ κ_min per chain).

"Defaults of a plan's `slong_hours` and `slong_moves` (`plan`; the drivers pass the configuration's `storage_long_hours`, `storage_long_moves`)."
const SLONG_HOURS = Ref(24.0)
const SLONG_MOVES = Ref(32)

"The long-range storage units of every node (at least `tp.ctx.slong_hours` hours of storage)."
slong_units(tp::Topo, M::DeviceModel) = [[s for s in tp.nodestor[n] if M.sh[s] >= tp.ctx.slong_hours] for n in 1:tp.N]

function slong_rounds(fam::Symbol, tp::Topo, M::DeviceModel, rng)
    (fam == :slong && tracking(M)) && error(":slong needs a model without line losses and lossy links (use :slongL)")
    T = tp.T
    T >= 4 || return Vector{Vector{Tuple}}()
    units = slong_units(tp, M)
    Sm = maximum(length.(units); init=0)
    rounds = Vector{Vector{Tuple}}()
    for j in 1:Sm, _ in 1:tp.ctx.slong_moves
        sites = Tuple[]
        for n in 1:tp.N
            length(units[n]) >= j || continue
            push!(sites, (units[n][j], rand(rng, 1:T), rand(rng, 2:T-1)))
        end
        push!(rounds, sites)
    end
    return rounds
end

"Level rounds: the j-th long-range unit of every node, one site (s, 1, T) per unit (the start a plays no role at L = T)."
function slevel_rounds(tp::Topo, M::DeviceModel)
    T = tp.T
    T >= 4 || return Vector{Vector{Tuple}}()
    units = slong_units(tp, M)
    return [Tuple[(units[n][j], 1, T) for n in 1:tp.N if length(units[n]) >= j] for j in 1:maximum(length.(units); init=0)]
end

"Relative step order of a site: a, b, then the other steps from a+1 on (cyclic); b = a+1 for the level move."
function slong_steps(T, a, L)
    b = L == T ? mod1(a + 1, T) : mod1(a + L, T)
    return vcat(a, b, [mod1(a + j, T) for j in 1:T-1 if mod1(a + j, T) != b])
end

function slong_cols(tp::Topo, site)
    T = tp.T
    s, a, L = site
    n = tp.snode[s]
    G = gmax(tp)
    steps = slong_steps(T, a, L)
    raised(τ) = L == T || mod(τ - a - 1, T) < L                # instant τ ∈ {a+1, …, a+L}
    gq, gcm, gc, gc1 = gencols(tp, n, steps[1], G)
    _, gcmb, gcb, gc1b = gencols(tp, n, steps[2], G)
    ends = steps[1:2]
    return (s=s, ce0=[colτ(T, τ, s) for τ in steps], ce1=[colτ(T, τ + 1, s) for τ in ends],
            wa=[Float64(raised(τ)) for τ in steps], wb=[Float64(raised(mod1(τ + 1, T))) for τ in ends],
            cr=[colτ(T, τ, n) for τ in ends], gq=vcat(gq, gq), gcm=vcat(gcm, gcmb), gc=vcat(gc, gcb), gc1=vcat(gc1, gc1b),
            cc=[colτ(T, steps[1], n), colτ(T, steps[2], n)])
end

"Columns of a level site (s, a, T): the instants of every step 1 … T."
function slevel_cols(tp::Topo, site)
    T = tp.T
    s = site[1]
    return (s=s, ce0=[colτ(T, τ, s) for τ in 1:T])
end

"""
    plateau_lim(z, ok, parts) -> (lo, hi, box)

Hard bounds of a plateau line (`linelim`): the component of t = 0 of the set where every raised
instant is inside its box, for `parts` = (E, m, w) per unit: E (C, B, 1, n) the unit's instants of
the site, m (1|C, B, 1, n) > 0 where an instant is raised, w (C|1, B, 1, 1) > 0 its weight (the
instants move by +w t) or < 0 (by −|w| t). Two masked reductions per unit (min and max of e over the
raised instants), elementwise. `ok` (C, B, 1): the real sites with a moving direction; elsewhere the
bounds are [0, 0] (t = 0). A real site with a raised instant outside the box has [0, 0] and `box` set.
"""
function plateau_lim(z, ok, parts)
    lo, hi = z .- Inf, z .+ Inf
    for (E, m, w) in parts
        sel = m .> 0.0
        mn = rs(minimum(ifelse.(sel, E, Inf); dims=4), size(z)...)
        mx = rs(maximum(ifelse.(sel, E, -Inf); dims=4), size(z)...)
        wp = rs(w .+ 0.0 .* c4(z), size(z)...)
        aw = ifelse.(wp .!= 0.0, absd.(wp), 1.0)
        pos = wp .> 0.0
        # e + w t ∈ [0, 1] for every raised e: w > 0: t ∈ [−mn, 1 − mx]/w; w < 0: t ∈ [mx − 1, mn]/|w|
        l = ifelse.(pos, .-mn ./ aw, (mx .- 1.0) ./ aw)
        h = ifelse.(pos, (1.0 .- mx) ./ aw, mn ./ aw)
        lo, hi = max.(lo, l), min.(hi, h)
    end
    inbox = (lo .<= 0.0) .& (hi .>= 0.0)
    use = ok .& inbox
    return (lo=ifelse.(use, lo, 0.0), hi=ifelse.(use, hi, 0.0), box=ok .& .!inbox)
end

for (f, lin) in ((:slong, false), (:slongL, true))
    @eval begin
        family_rounds(::Val{$(QuoteNode(f))}, tp::Topo, M::DeviceModel, cls, rng) = slong_rounds($(QuoteNode(f)), tp, M, rng)
        site_cols(::Val{$(QuoteNode(f))}, tp::Topo, site, D::Int) = slong_cols(tp, site)
        device_extra(::Val{$(QuoteNode(f))}, ht, tp) = (gon=Float64.(ht.gq .> 0),)
        build(::Val{$(QuoteNode(f))}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) =
            build_slong(st, cp, sp, tab, r, k, Val($lin), $(QuoteNode(f)))
        commit_tb(::Val{$(QuoteNode(f))}, st, tab, r, t, dr, aux, tb) = commit_slong(st, tab, r, t, dr, aux, tb)
    end
    FOOT[f] = [(:ce0, :e, true), (:cr, :r, true), (:gc, :ω, true), (:gc, :uc, true), (:gcm, :ω, false), (:gcm, :uc, false),
               (:gc1, :uc, false)]
end

family_rounds(::Val{:slevel}, tp::Topo, M::DeviceModel, cls, rng) = slevel_rounds(tp, M)
site_cols(::Val{:slevel}, tp::Topo, site, D::Int) = slevel_cols(tp, site)
build(::Val{:slevel}, st::FlatState, cp::ChainParams, sp::StaticParams, tab, r, k::Consts) = build_slevel(st, cp, sp, tab, r, k)
commit_tb(::Val{:slevel}, st, tab, r, t, dr, aux, tb) = commit_slevel(st, tab, r, t, dr, aux, tb)
FOOT[:slevel] = [(:ce0, :e, true)]

function build_slong(st, cp, sp, tab, r, k, ::Val{lin}, fam::Symbol) where {lin}
    on = m3(tab.on[:, r])
    s = tab.s[:, r]
    κs = g3(cp.ks, s) .* s3(sp.sh, s) ./ k.Δt
    okm = (on .> 0.0) .& (κs .>= k.κmin)
    z = 0.0 .* κs
    z4 = c4(z)
    m4 = c4(ifelse.(okm, 1.0, 0.0))
    wa = M4(tab.wa[:, :, r]) .* m4                               # every raised instant (the start instant of its step)
    E = G4(st.e, tab.ce0[:, :, r])
    lim = plateau_lim(z, okm, ((E, wa, 1.0),))
    wb = M4(tab.wb[:, :, r]) .* m4
    rep(x) = c4(x) .+ zeros(1, 1, 1, 2)
    # the SoC terms of the two end steps (a: its end instant raised; b: its start instant raised)
    soc = ssoc(z4, 2; e0=E[:, :, :, 1:2], ae=wa[:, :, :, 1:2], e10=G4(st.e, tab.ce1[:, :, r]), ae1=wb,
               k=rep(g3(cp.ks, s)), w=rep(g3(cp.ws, s)), h=rep(s3(sp.sh, s)), ηin=rep(s3(sp.sηin, s)), ηout=rep(s3(sp.sηout, s)),
               qt=rep(s3(sp.sqt, s)), mc=rep(s3(sp.smc, s)), slot=[1, 2])
    r0 = G4(st.r, tab.cr[:, :, r])
    comp = c4(okm)
    κs4 = c4(κs)
    dg = ifelse.(comp, cat(κs4, .-κs4; dims=4), 0.0)          # +κs at step a, −κs at step b
    q = tab.gq[:, :, r]
    G = size(q, 2) ÷ 2
    gc, gcm, gc1 = tab.gc[:, :, r], tab.gcm[:, :, r], tab.gc1[:, :, r]
    gon = M4(tab.gon[:, :, r]) .> 0.0
    κ = G4(cp.κg, q)
    sl = slotmap(G, 2)
    if !lin
        ω = G4(st.ω, gc)
        v = gon .& (absd.(κ) .>= k.κmin)
        d = prorata4(κ, ω, v, r0, dg, 2; qadj=soc_qadj4(k.Δt, soc.k, soc.h, soc.ηin, soc.ηout, soc.qt, soc.e0, soc.e10))
        kk = skinks(z4; Q=d.Q, g=ifelse.(d.act, dg, 0.0), P=d.P, e=d.e, nm=d.nm, on=ifelse.(d.act, 1.0, 0.0))
        x = ifelse.(d.act[:, :, :, sl] .& v, ω ./ ifelse.(d.act[:, :, :, sl], d.P[:, :, :, sl], 1.0), 0.0)
        gen = gen4(st, cp, sp, z4, q, gc, sl; ak=x, kid=sl)
    else
        β = βof4(cp, sp, q, G4(cp.cls, tab.cc[:, :, r])[:, :, :, sl])
        dgc = dg[:, :, :, sl]
        v = gon .& (absd.(κ) .>= k.κmin) .& (β .!= 0.0) .& (dgc .!= 0.0)
        x = ifelse.(v, β .* dgc ./ ifelse.(v, κ, 1.0), 0.0)
        kk = nothing
        gen = gen4(st, cp, sp, z4, q, gc, sl; a=x)
    end
    uj = [j for j in 1:2G if ucon(tab, j)]
    uc, ucq = nothing, nothing
    if !isempty(uj)
        ucq = ucflags(sp, q, uj, gon)
        xu = x[:, :, :, uj]; ku = sl[uj]
        # the commitment follows at the end steps: terms of the end step (y, u moving) and of the step before (u1 moving)
        sets = [(cy=gc[:, uj], y=xu, ky=ku, cu=gc[:, uj], u=xu .* ucq, ku=ku, cu1=gc1[:, uj], u1=nothing, ku1=nothing),
                (cy=gcm[:, uj], y=nothing, ky=nothing, cu=gcm[:, uj], u=nothing, ku=nothing, cu1=gc[:, uj], u1=xu .* ucq, ku1=ku)]
        uc = uc4s(st, cp, sp, z4, q[:, uj], ucq, sets, !lin)
    end
    tb = TermBatchS(z; gen=gen, uc=uc, soc=soc, kk=kk, r0=r0, lim=lim)
    return tb, (wa, x, ucq, uj, G, lin, m4)
end

function commit_slong(st, tab, r, t, dr, aux, tb)
    wa, x, ucq, uj, G, lin, m4 = aux
    e = scadd4(st.e, tab.ce0[:, :, r], wa .* c4(t))             # every raised instant once (the start instant of its step)
    gc = tab.gc[:, :, r]
    Δ = unitΔ(x, tb, t, slotmap(G, 2), !lin)
    ω = scadd4(st.ω, gc, Δ)
    uc = ucq === nothing ? st.uc : scadd4(st.uc, gc[:, uj], Δ[:, :, :, uj] .* ucq)
    rr = scadd4(st.r, tab.cr[:, :, r], msk(dr4(dr), m4 .+ 0.0 .* c4(t)))   # the balance slots of the two end steps
    return FlatState(st.θ, ω, uc, e, st.u, rr)
end

"""
Term batch of a level site: no term. Every instant is raised, so inside the first-exit region R (the
hard bounds of the line, `plateau_lim`) no step changes its power or its cost: the potential is flat
and the draw uniform on R. A unit with κ_s < κ_min (or a padded site) has R = [0, 0] (t = 0).
"""
function build_slevel(st, cp, sp, tab, r, k)
    on = m3(tab.on[:, r])
    s = tab.s[:, r]
    κs = g3(cp.ks, s) .* s3(sp.sh, s) ./ k.Δt
    okm = (on .> 0.0) .& (κs .>= k.κmin)
    z = 0.0 .* κs
    m4 = c4(ifelse.(okm, 1.0, 0.0))
    E = G4(st.e, tab.ce0[:, :, r])
    lim = plateau_lim(z, okm, ((E, m4, 1.0),))
    tb = TermBatchS(z; lim=lim)
    return tb, (m4,)
end

function commit_slevel(st, tab, r, t, dr, aux, tb)
    m4, = aux
    T = size(tab.ce0, 2)
    e = scadd4(st.e, tab.ce0[:, :, r], (m4 .+ zeros(1, 1, 1, T)) .* c4(t))   # every instant once (the start instant of its step)
    return FlatState(st.θ, st.ω, st.uc, e, st.u, st.r)
end
