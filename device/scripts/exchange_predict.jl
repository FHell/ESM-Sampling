# Phase 1b of E36 (docs/st_hierarchy.md §10): what confines the two-slot exchanges, and the cost-neutral
# exchange closed by ONE named unit per slot (the UNIT rule). Diagnostics on plain arrays from a device
# state with chains 1…C/2 of start A; reuses stx_predict.jl (line profiles, the split of the potential by
# term, the draws). Nothing here is a kernel: the time exchange is `:slongL` with the learned coefficients
# set to select one carrier's unit at the node (β = 1, or ηout of the storage class, for that carrier, 0 for
# the others: the UNIT rule, a fixed direction), the space exchange `:xpair` (a unit at each of two nodes, the
# global re-routing of the flows) with sites chosen here.
include(joinpath(@__DIR__, "stx_predict.jl"))

const WALL_TERMS = (:dispatch_box, :soc_box, :soc_power, :shed, :line)
const COST_TERMS = (:dispatch, :storage, :dump, :jacobian)

"""
Per site and chain of one round: on each side of t = 0 the chord to the first physical wall (the first point
where the wall terms together rise 1 nat, or the hard bound of the line) and the half-width the cost terms
alone give (the first point where they rise 5 nats above their running minimum from 0), both in units of t;
the wall's name. Returns NamedTuple of (C, B) arrays: wlo, whi, clo, chi, wname_lo, wname_hi.
"""
function chord_split(f, tab, st, cp, sp, k)
    tb, _ = DV.build(Val(f), st, cp, sp, tab, 1, k)
    pe, _, _ = line_profile(f, tb, k)
    C, B, n = size(pe)
    spl = split_potential(tb, k, pe)
    W = sum(getfield(spl, nm) for nm in WALL_TERMS)
    Cc = sum(getfield(spl, nm) for nm in COST_TERMS)
    lim = DV.linelim(tb)
    out = (wlo=fill(Inf, C, B), whi=fill(Inf, C, B), clo=fill(Inf, C, B), chi=fill(Inf, C, B),
           nlo=fill(:none, C, B), nhi=fill(:none, C, B))
    for c in 1:C, b in 1:B
        p = pe[c, b, :]
        i0 = argmin(abs.(p))
        for (side, rng_) in ((:hi, i0+1:n), (:lo, i0-1:-1:1))
            wv, cmin = W[c, b, i0], Cc[c, b, i0]
            wd, cd, nm = Inf, Inf, :none
            j = i0                                                # the potential is linear between the points:
            cross(a, bb, ya, yb, thr) = abs(p[a]) + (thr - ya) / (yb - ya) * (abs(p[bb]) - abs(p[a]))
            for i in rng_
                if wd == Inf && W[c, b, i] - wv > 1.0
                    wd = cross(j, i, W[c, b, j] - wv, W[c, b, i] - wv, 1.0)
                    rises = [getfield(spl, x)[c, b, i] - getfield(spl, x)[c, b, i0] for x in WALL_TERMS]
                    nm = WALL_TERMS[argmax(rises)]
                end
                if cd == Inf && Cc[c, b, i] - cmin > 5.0
                    cd = cross(j, i, Cc[c, b, j] - cmin, Cc[c, b, i] - cmin, 5.0)
                end
                cmin = min(cmin, Cc[c, b, i])
                j = i
            end
            if lim !== nothing                                    # a hard bound of the line is a wall
                bd = side == :hi ? lim.hi[c, b, 1] : -lim.lo[c, b, 1]
                isfinite(bd) && bd < wd && (wd = bd; nm = :bound)
            end
            if side == :hi
                out.whi[c, b], out.chi[c, b], out.nhi[c, b] = wd, cd, nm
            else
                out.wlo[c, b], out.clo[c, b], out.nlo[c, b] = wd, cd, nm
            end
        end
    end
    return out
end

"The gas units of the model (device generator indices) and an indicator vector."
gas_units(P, ix) = [q for q in eachindex(ix.gidx) if P.E.gens[ix.gidx[q][1]].carrier == "gas"]

"""
Static parameters whose LINEAR rule is the UNIT rule of carrier `carrier`: β = `scale` (per unit) for its
units, 0 for the others (a node with one unit of the carrier: that unit takes the whole requirement change).
"""
function unit_rule_params(sp, P, ix; carrier="gas", scale=1.0)
    sp2 = deepcopy(sp)
    for q in eachindex(ix.gidx)
        on = P.E.gens[ix.gidx[q][1]].carrier == carrier
        sp2.β1[q] = on ? scale : 0.0
        sp2.β2[q] = on ? scale : 0.0
    end
    return sp2
end

"Sites of the time exchange: (unit, a, L) for every unit of `units`, `nper` random starts a per dyadic separation L."
function time_sites(units, T, rng; Ls=nothing, nper=2)
    Ls = Ls === nothing ? [2^j for j in 1:floor(Int, log2(T ÷ 2))] ∪ [T ÷ 2] : Ls
    return [(u, rand(rng, 1:T), L) for L in sort(collect(Ls)) for u in units for _ in 1:nper]
end

"Rows of one family's sites (one unit per node per round), with the decomposition, the draws and the gap."
function exchange_rows(f, tp, sites_, st, cp, sp, k, gap_of; ndraw=8, seed=1, label="", node_of)
    C = size(st.θ, 1); hA = C ÷ 2
    rounds = Vector{Vector{Tuple}}()
    for x in sites_
        r = findfirst(rr -> all(y -> isempty(intersect(node_of(y), node_of(x))), rr), rounds)
        r === nothing ? push!(rounds, Tuple[x]) : push!(rounds[r], x)
    end
    rows = Any[]
    for rd in rounds
        tab = predict_table(f, tp, [rd])
        d = round_diag(f, tab, st, cp, sp, k; ndraw=ndraw, seed=seed + length(rows))
        cs = chord_split(f, tab, st, cp, sp, k)
        for (b, x) in enumerate(rd)
            esc, sep, tg = gap_of(x)
            for ch in 1:C
                dr = d.draws[ch, b, :]
                push!(rows, (label=label, sep=sep, chain=ch, escale=esc, energy=mean(abs, dr) * esc, signed=mean(dr) * esc, null=count(==(0.0), dr) / ndraw,
                             wlo=cs.wlo[ch, b] * esc, whi=cs.whi[ch, b] * esc, clo=cs.clo[ch, b] * esc, chi=cs.chi[ch, b] * esc,
                             nlo=cs.nlo[ch, b], nhi=cs.nhi[ch, b], csd=d.csd[ch, b] * esc,
                             draw_over_gap=mean(abs, dr) / max(abs(tg), 1e-300), toward=closing(dr, ch <= hA, tg)))
            end
        end
    end
    return rows
end

"Medians per (label, separation): energy per draw (and the mean signed draw), the wall chord and the cost half-width (both sides pooled), the one-sided fraction (one side's wall
below 2% of the other's), null fraction, draw/gap, drift, walls."
function exchange_summary(rows)
    out = Any[]
    med(x) = (y = filter(isfinite, x); isempty(y) ? NaN : median(y))
    for key in unique((r.label, r.sep) for r in rows)
        rr = [r for r in rows if (r.label, r.sep) == key]
        walls = vcat([r.nlo for r in rr], [r.nhi for r in rr])
        wt = join(["$(w):$(round(Int, 100 * count(==(w), walls) / length(walls)))%" for w in unique(walls)], " ")
        ch = vcat([r.wlo for r in rr], [r.whi for r in rr]); cw = vcat([r.clo for r in rr], [r.chi for r in rr])
        push!(out, (label=key[1], sep=key[2], n=length(rr), energy=med([r.energy for r in rr]), signed=mean(r.signed for r in rr), sd=med([r.csd for r in rr]),
                    chord=med(ch), chord_q25=(y = filter(isfinite, ch); isempty(y) ? NaN : quantile(y, 0.25)),
                    costwidth=med(cw), cost_limits=mean(cw[i] < ch[i] for i in eachindex(ch)),
                    one_sided=mean(min(r.wlo, r.whi) < 0.02 * max(r.wlo, r.whi) for r in rr),
                    null=mean(r.null for r in rr), draw_over_gap=med([r.draw_over_gap for r in rr]),
                    toward=(v = filter(isfinite, [r.toward for r in rr]); isempty(v) ? NaN : mean(v)), walls=wt))
    end
    return out
end

"""
Sites of the space exchange for `:xpair`: `n` random (gas node a, partner node b) pairs from `pairs` at random
days; the unit up at a is `unit_at[a]`, the unit down at b `unit_b(b)`; the flows by the global re-routing
template of `LM` (`ML.LocalModel`).
"""
function space_sites(LM, ML, Nn, T, pairs, unit_at, unit_b, rng; n=64)
    ss = Tuple[]
    for _ in 1:n
        a, b = pairs[rand(rng, eachindex(pairs))]
        x = zeros(Nn); ML.reroute!(x, LM.GS, a, b)
        sl = vcat(a, b, [i for i in LM.GS.nodes[LM.comp[a]] if i != a && i != b])
        push!(ss, (rand(rng, 1:T), (sl, [abs(x[i]) < 1e-15 ? 0.0 : x[i] for i in sl], zeros(length(sl)), (unit_at[a], unit_b(b)))))
    end
    return ss
end

"""
Slot-slack ceiling of a two-slot storage exchange from a state alone (st_hierarchy.md §10.2): per side of
random sites (unit u of `units`, start a, separation L) the smallest of the release slack at the two slots
(release ρ = qt − h Δe/Δt of the rating: down to 0, up to 1/ηout), the SoC room over the plateau and, with
`gas` (node → gas unit), the gas unit's output and headroom at the node. Returns Dict L → (hydro, with gas)
vectors in MWh. `e` (C, T, S) state of charge, `ks` and `kg` (C, ·) capacities, `ω` (C, T, G) outputs.
"""
function slot_ceiling(M, e, ks, kg, ω, units, snode, gas; Ls=[2, 4, 8, 16, 32, 64, 128, 182], nsite=200, rng=MersenneTwister(25))
    C, T = size(e, 1), size(e, 2)
    res = Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}()
    for L in Ls
        h_, g_ = Float64[], Float64[]
        for _ in 1:nsite, c in 1:C
            u = units[rand(rng, eachindex(units))]; a = rand(rng, 1:T)
            t1, t2 = a, mod1(a + L, T)
            rel(t) = M.sqt[u] - M.sh[u] * (e[c, mod1(t + 1, T), u] - e[c, t, u]) / M.Δt
            En, W = ks[c, u] * M.sh[u], ks[c, u] * M.Δt
            plate = [mod1(a + j, T) for j in 1:L]
            dn(t) = max(rel(t), 0) * W
            up(t) = max(1 / M.sηout[u] - rel(t), 0) * W
            hp = min(dn(t1), up(t2), minimum(1 - e[c, i, u] for i in plate) * En)
            hm = min(up(t1), dn(t2), minimum(e[c, i, u] for i in plate) * En)
            push!(h_, hp, hm)
            q = get(gas, snode[u], 0)
            if q > 0
                cap = M.gav[q] * kg[c, q]
                out(t) = cap * clamp(ω[c, t, q], 0, 1)
                f = M.Δt / M.sηout[u]
                push!(g_, min(hp, (cap - out(t1)) * f, out(t2) * f), min(hm, out(t1) * f, (cap - out(t2)) * f))
            end
        end
        res[L] = (h_, g_)
    end
    return res
end
