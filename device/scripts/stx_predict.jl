# Deterministic predictor of the space-time hierarchy (docs/st_hierarchy.md §7; ledger E36): single line
# draws of the `:stx` sites, and of the present `:slong` and `:sblkg…` sites for comparison, from real
# states of the operation-mixing instrument, on plain arrays. Per kind and level pair (time depth of
# the window × space level of the cell) and per storage class:
#   * the energy moved per draw (MWh: |t| × the site's energy per unit t), the null draws (t = 0: guards,
#     Jacobian rejections, improper lines), the line's conditional mean and sd;
#   * what stops the line: the potential βΔC(t) from its minimum to the first point 5 nats above it on
#     each side, split by term (dispatch running cost and box, storage, line overload, shed, dump) and
#     the Jacobian; the term with the largest rise is the wall of that side;
#   * the gap between the two starts along the site's direction (stored energy per unit and instant for
#     storage sites, nodal export per node and step for flow sites): t_gap = ⟨gap, d⟩/⟨d, d⟩, against
#     the drawn |t|.
#
#   nice -n 19 julia --project=device -t 4 device/scripts/stx_predict.jl <config.toml> <snapshot.h5 | start> <out_dir>
#
# Environment: NSITE sites per (kind, class, level pair) (default 6), NDRAW draws per site and chain
# (default 16), SEED. The config and capacities are those of the instrument (opmix_problem, heuristic);
# `start` takes the two starts of make_starts!, a path the node arrays of an opmix snapshot (chains
# 1…C/2 from start A). Writes <out_dir>/stx_predict.csv (one row per site and chain) and
# <out_dir>/stx_predict_summary.csv (per kind, class, level pair). Nothing here is a kernel.
using ESMSampling, ESMDevice, Random, Statistics, LinearAlgebra, Printf
include(joinpath(@__DIR__, "opmix_lib.jl"))

"Device table of the sites (rounds) of family f in the slope-jump form without a cap (every entry kept)."
predict_table(f, tp, rounds) = DV.device_table(f, DV.host_table(f, tp, rounds), tp; meta=merge(DV.default_meta(f, tp), (jump=true, cap=0)))

"""
The potential βΔC(t) of every site of the term batch tb at its slope-jump points (extended by the rays):
(points (C, B, n), values (C, B, n), guard (C, B)).
"""
function line_profile(f, tb, k)
    K = DV.nroots(Val(f))
    pts, jmp, s0, over, nz0, s0abs = DV.jump_parts(tb, k; K=K)
    q, J, cnt, J0abs = DV.jump_points(pts, jmp, nz0, 0)
    pe, c = DV.jump_values(q, J, s0, k.β, s0abs, J0abs)
    return pe, c, over[:, :, 1]
end

"""
βΔC(t) split by term at the points t (C, B, m): dispatch running cost (`dispatch`) and box penalty
(`dispatch_box`: a follower beyond 0 or its capacity), storage running cost (`storage`), SoC box
(`soc_box`: an instant beyond 0 or 1), storage power walls (`soc_power`: charging or discharging beyond
the rating, a reservoir storing more than its inflow), line overload (`line`), shed and dump (the balance
slots by the sign of the residual), and the log Jacobian (`jacobian`); NamedTuple of (C, B, m).
"""
function split_potential(tb, k, t)
    S = tb.st
    C, B, m = size(t)
    Δt, cv, β = k.Δt, k.cv, k.β
    red(x) = β .* dropdims(sum(x; dims=4); dims=4)
    t4 = reshape(t, C, B, m, 1)
    z4 = 0.0 .* t4
    kk = S.kk
    φz = kk === nothing ? z4 : cat(max.(kk.Q .+ kk.g .* t4, 0.0) .- max.(kk.Q, 0.0), z4; dims=4)
    zero3() = zeros(C, B, m)
    grun, gbox, srun, sbox, spow, lin = zero3(), zero3(), zero3(), zero3(), zero3(), zero3()
    if S.gen !== nothing
        g = S.gen
        y = DV.argval(g.y0, g.a, g.ak, g.kid, t4, φz)
        run(yv) = (yc = clamp.(yv, 0.0, 1.0); p = g.κ .* yc; Δt .* ifelse.(g.hv .> 0.0, g.clo .* min.(p, g.plo) .+ g.chi .* max.(p .- g.plo, 0.0), g.mc .* p))
        box(yv) = cv * Δt .* g.w .* abs.(yv .- clamp.(yv, 0.0, 1.0))
        grun .= red(run(y) .- run(g.y0 .+ z4)); gbox .= red(box(y) .- box(g.y0 .+ z4))
    end
    if S.soc !== nothing
        so = S.soc
        ye = so.e0 .+ (so.ae === nothing ? z4 : so.ae .* t4)
        ye1 = so.e10 .+ (so.ae1 === nothing ? z4 : so.ae1 .* t4)
        function parts(e, e1)
            d = DV.soc_d.(Δt, e, e1, so.h, so.qt)
            pos = d .>= 0.0
            pc, mcv = DV.soc_pc.(d, so.ηin), DV.soc_mc.(d, so.ηout)
            r_ = Δt .* so.mc .* so.k .* (pc .+ mcv)
            b_ = cv .* so.w .* so.h .* abs.(e .- clamp.(e, 0.0, 1.0))
            p_ = cv * Δt .* so.w .* max.(pc .- 1.0, 0.0) .+ ifelse.(.!pos .& (so.qt .<= 0.0), cv * Δt .* so.w .* max.(.-d .* so.ηout .- 1.0, 0.0), 0.0) .+
                 ifelse.(pos .& (so.ηin .<= 0.0), cv * Δt .* so.w .* d, 0.0)
            return r_, b_, p_
        end
        r1, b1, p1 = parts(ye, ye1)
        r0, b0, p0 = parts(so.e0 .+ z4, so.e10 .+ z4)
        srun .= red(r1 .- r0); sbox .= red(b1 .- b0); spow .= red(p1 .- p0)
    end
    if S.line !== nothing
        lin .= DV.eval_terms(DV.TermBatchS(S.z; line=S.line), k, t; sec=false)[1]
    end
    _, _, inj = DV.eval_terms(tb, k, t; sec=false)
    shed, dump = zero3(), zero3()
    if inj !== nothing
        r0 = S.r0
        r1 = r0 .+ inj
        sh(r) = Δt .* k.cshed .* max.(r, 0.0)
        du(r) = Δt .* k.cdump .* max.(.-r, 0.0)
        shed .= red(sh(r1) .- sh(r0))
        dump .= red(du(r1) .- du(r0))
    end
    jac = zero3()
    for j in 1:m
        jac[:, :, j] .= .-DV.logjac(tb, t[:, :, j:j])[:, :, 1]
    end
    return (dispatch=grun, dispatch_box=gbox, storage=srun, soc_box=sbox, soc_power=spow, line=lin, shed=shed, dump=dump, jacobian=jac)
end

const WALL_NATS = 5.0
const TERMS = (:dispatch, :dispatch_box, :storage, :soc_box, :soc_power, :line, :shed, :dump, :jacobian)

"""
Diagnostics of the lines of one round (device table tab of family f): per site and chain the minimum of
the potential, the two walls (first points WALL_NATS above the minimum, linear interpolation), the term
with the largest rise to each wall, the conditional mean and sd of t (with the Jacobian), and NDRAW draws
(slope-jump form, Jacobian step) with the null fraction.
"""
function round_diag(f, tab, st, cp, sp, k; ndraw::Int=16, seed::Int=1)
    vf = Val(f)
    tb, _ = DV.build(vf, st, cp, sp, tab, 1, k)
    pe, c, over = line_profile(f, tb, k)
    C, B, n = size(pe)
    # potential with the Jacobian on a refined grid of the points (the Jacobian is smooth between kinks)
    out = Any[]
    rng = MersenneTwister(seed)
    draws = zeros(C, B, ndraw)
    for j in 1:ndraw
        u = rand(rng, C, B, 3)
        t, _, _, _ = DV.sample_jump(tb, k, u[:, :, 1:1], u[:, :, 2:2]; K=DV.nroots(vf), cap=0)
        t = DV.jac_accept(tb, t, u[:, :, 3:3])
        draws[:, :, j] .= t[:, :, 1]
    end
    tlo, tmin, thi = zeros(C, B), zeros(C, B), zeros(C, B)
    cm, csd = zeros(C, B), zeros(C, B)
    for b in 1:B, ch in 1:C
        p, v = pe[ch, b, :], c[ch, b, :]
        i0 = argmin(v)
        tmin[ch, b] = p[i0]
        vmin = v[i0]
        il = findlast(i -> i < i0 && v[i] >= vmin + WALL_NATS, 1:n)
        ih = findfirst(i -> i > i0 && v[i] >= vmin + WALL_NATS, 1:n)
        itp(i, j) = (a = v[i] - vmin - WALL_NATS; bb = v[j] - vmin - WALL_NATS; p[i] + (p[j] - p[i]) * a / (a - bb))
        tlo[ch, b] = il === nothing ? -Inf : itp(il, il + 1)
        thi[ch, b] = ih === nothing ? Inf : itp(ih - 1, ih)
        # conditional mean and sd of t over the piecewise-linear potential (without the Jacobian)
        w = 0.0; m1 = 0.0; m2 = 0.0
        for i in 1:n-1
            L = p[i+1] - p[i]
            L > 0 || continue
            g = (v[i+1] - v[i]) / L
            # ∫ e^{−(v_i − vmin) − g s} ds, ∫ s …, ∫ s² … over [0, L], by Simpson on 16 subintervals (diagnostic only)
            ns = 16
            for q in 0:ns
                s = L * q / ns
                wq = (q == 0 || q == ns) ? 1 : (isodd(q) ? 4 : 2)
                e = exp(-(v[i] - vmin) - g * s) * wq * L / (3ns)
                x = p[i] + s
                w += e; m1 += e * x; m2 += e * x^2
            end
        end
        cm[ch, b] = m1 / w
        csd[ch, b] = sqrt(max(m2 / w - (m1 / w)^2, 0.0))
    end
    # the split of the potential at the minimum and the two walls (finite ones)
    tt = cat(reshape(tmin, C, B, 1), reshape(ifelse.(isfinite.(tlo), tlo, tmin), C, B, 1),
             reshape(ifelse.(isfinite.(thi), thi, tmin), C, B, 1); dims=3)
    sp_ = split_potential(tb, k, tt)
    wall(j) = [begin
                   rises = [getfield(sp_, nm)[ch, b, j] - getfield(sp_, nm)[ch, b, 1] for nm in TERMS]
                   (isfinite(j == 2 ? tlo[ch, b] : thi[ch, b]) ? TERMS[argmax(rises)] : :none, rises)
               end for ch in 1:C, b in 1:B]
    return (draws=draws, over=over, tlo=tlo, tmin=tmin, thi=thi, cmean=cm, csd=csd, wlo=wall(2), whi=wall(3))
end

"Stored energy (MWh) per chain, step, storage unit (C, T, Us), and the nodal export (MW) per chain, step, node (C, T, N)."
function observables(M, S)
    ks = DV.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    E = S.e .* reshape(ks .* reshape(M.sh, 1, :), size(ks, 1), 1, :)
    f = DV.tmul(S.θ, M.Dl) .* DV.rowv(M.lb)
    X = DV.tmulT(f, M.Dl)
    return E, X
end

"""
Direction of an `:stx` site in the observables: stored energy (MWh per unit t) of its storage units at
the instants of its slots (dictionary (unit, instant) → value) and nodal export (MW per unit t) per
(node, step) (from the angle slopes: ψ on P, the leak on the ring).
"""
function stx_direction(M, tp, s::DV.StxSite, ks1)
    dE = Dict{Tuple{Int,Int},Float64}()
    dX = Dict{Tuple{Int,Int},Float64}()
    for j in 1:DV.nslots(s)
        u = s.unit[j]
        u > 0 && s.kind !== :X && s.ae[j] != 0 && (dE[(u, s.step[j])] = s.ae[j] * ks1[u] * M.sh[u])
        for (e, d) in zip(s.lines[j], s.ldf[j])
            dX[(s.node[j], s.step[j])] = get(dX, (s.node[j], s.step[j]), 0.0) + d
        end
    end
    return dE, dX
end

"""
Mean displacement of the draws dr toward the other start, as a fraction of the gap t_gap (A − B along the
site's direction): a chain of start A closes the gap by moving −t_gap, one of start B by +t_gap.
"""
closing(dr, isA::Bool, tgap) = (isfinite(tgap) && tgap != 0) ? mean(dr) * (isA ? -1 : 1) / abs(tgap) * sign(tgap) : NaN

"Projection of the gap (A − B, (T, ·) arrays) on a direction dictionary: (t_gap, ⟨d, d⟩)."
function project(gap, d::Dict)
    isempty(d) && return (NaN, 0.0)
    num = sum(v * gap[τ, x] for ((x, τ), v) in d)
    den = sum(v^2 for v in values(d))
    return num / den, den
end

function run_predict(cfgpath, statearg, outdir; nsite::Int=parse(Int, get(ENV, "NSITE", "6")),
                     ndraw::Int=parse(Int, get(ENV, "NDRAW", "16")), seed::Int=parse(Int, get(ENV, "SEED", "1")))
    cfg = ML.load_config(cfgpath)
    pr = opmix_problem(cfg, "heuristic")
    P, s0 = pr.P, pr.s0
    L = ML.nlevels(P) - 1
    C = cfg.nchains
    M, ix = DV.pack(P, L)
    S = DV.to_device(P, M, ix, [s0 for _ in 1:C])
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    statearg == "start" || read_opmix_snapshot!(statearg, S)
    return predict(P, M, ix, S, outdir; nsite=nsite, ndraw=ndraw, seed=seed, hlong=cfg.storage_long_hours)
end

"""
    predict(P, M, ix, S, outdir; nsite, ndraw, seed, hlong, kinds, comparison) -> (rows, summary)

The predictor on the device state S (chains 1…C/2 start A, the rest start B).
"""
function predict(P, M, ix, S, outdir; nsite::Int=6, ndraw::Int=16, seed::Int=1, hlong=24.0, kinds=(:S, :F, :SF),
                 comparison::Bool=true, maxslots::Int=typemax(Int))
    mkpath(outdir)
    C = size(S.θ, 1)
    hA = C ÷ 2
    E = P.E
    kg1 = DV.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1][1, :]
    ks1 = DV.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1][1, :]
    sites = DV.stx_sites(P, M, ix, kg1, ks1; kinds=kinds, hlong=hlong)
    k = DV.consts(M, P.βv)
    sp = DV.static_params(M)
    cp = DV.chain_params(M, S)
    st = DV.flat_state(M, S)
    tp = DV.topo(M; ctx=DV.sched_ctx(; sources=(stx=sites,)))
    Eo, Xo = observables(M, S)
    gapE = dropdims(mean(Eo[1:hA, :, :]; dims=1) .- mean(Eo[hA+1:C, :, :]; dims=1); dims=1)     # (T, Us)
    gapX = dropdims(mean(Xo[1:hA, :, :]; dims=1) .- mean(Xo[hA+1:C, :, :]; dims=1); dims=1)     # (T, N)
    cname(si) = si == 0 ? "-" : E.stors[si].carrier
    rng = MersenneTwister(seed)
    rows = Any[]
    groups = Dict{Tuple{Symbol,Int,Int,Int,Int},Vector{Int}}()
    for (i, s) in enumerate(sites)
        DV.nslots(s) <= maxslots || continue
        push!(get!(groups, (s.kind, s.cls, s.ta, s.sb, s.chart), Int[]), i)
    end
    for key in sort(collect(keys(groups)))
        ids = groups[key]
        pick = ids[sort(randperm(rng, length(ids))[1:min(nsite, length(ids))])]
        for f in unique(DV.stxsym(sites[i]) for i in pick)
            fids = [i for i in pick if DV.stxsym(sites[i]) == f]
            rounds = DV.stx_pack(sites, fids, M.N, M.T)
            for rd in rounds
                tab = predict_table(f, tp, [rd])
                d = round_diag(f, tab, st, cp, sp, k; ndraw=ndraw, seed=seed + length(rows))
                tbX = DV.stxinfo(f).slack ? DV.build(Val(f), st, cp, sp, tab, 1, k)[1] : nothing
                for (b, site) in enumerate(rd)
                    s = sites[site[1]]
                    dE, dX = stx_direction(M, tp, s, ks1)
                    tgE, _ = project(gapE, dE)
                    tgX, _ = project(gapX, dX)
                    for ch in 1:C
                        if tbX !== nothing                        # :X: the direction is the state's (per chain)
                            aeX = tbX.st.soc.ae
                            dE = Dict((s.unit[j], s.step[j]) => aeX[ch, b, 1, j] * ks1[s.unit[j]] * M.sh[s.unit[j]]
                                      for j in 1:DV.nslots(s) if s.unit[j] > 0 && aeX[ch, b, 1, j] != 0)
                            tgE, _ = project(gapE, dE)
                            tgX = NaN
                        end
                        dr = d.draws[ch, b, :]
                        push!(rows, (kind=Symbol(s.kind, s.chart == 1 ? "h" : "o"), cls=cname(s.cls), ta=s.ta, sb=s.sb, slots=DV.nslots(s), win=length(s.win),
                                     ncell=length(s.nodes), chain=ch, start=ch <= hA ? "A" : "B", escale=s.escale,
                                     tmin=d.tmin[ch, b], tlo=d.tlo[ch, b], thi=d.thi[ch, b], cmean=d.cmean[ch, b], csd=d.csd[ch, b],
                                     wlo=d.wlo[ch, b][1], whi=d.whi[ch, b][1], guard=d.over[ch, b],
                                     null=count(==(0.0), dr) / ndraw, absdraw=mean(abs, dr), sddraw=std(dr),
                                     energy=mean(abs, dr) * s.escale, tgapE=tgE, tgapX=tgX,
                                     toward=closing(dr, ch <= hA, isfinite(tgE) ? tgE : tgX), tmin_over_sd=d.tmin[ch, b] / max(d.csd[ch, b], 1e-300)))
                    end
                end
            end
        end
    end
    comparison && append!(rows, compare_present(P, M, ix, S, st, cp, sp, k, gapE; nsite=nsite, ndraw=ndraw, seed=seed, hlong=hlong))
    write_rows(joinpath(outdir, "stx_predict.csv"), rows)
    summ = summarize(rows)
    write_rows(joinpath(outdir, "stx_predict_summary.csv"), summ)
    return rows, summ
end

"""
The same single-draw diagnostics for the present long-range plateaus `:slong` (one unit, a cyclic
interval) and the tree aggregates `:sblkg{L}u{U}` (a class's units in a tree cell, a dyadic block of
L ≤ 32 steps, the plateau), from the same state; their direction in stored energy is the plateau.
"""
function compare_present(P, M, ix, S, st, cp, sp, k, gapE; nsite, ndraw, seed, hlong)
    E = P.E
    C = size(S.θ, 1)
    hA = C ÷ 2
    ks1 = DV.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1][1, :]
    gr = DV.block_groups(P, ix)
    tp = DV.topo(M; ctx=DV.sched_ctx(; sources=(groups=gr,), slong_hours=hlong))
    rng = MersenneTwister(seed + 99)
    rows = Any[]
    T = M.T
    cname(q) = E.stors[ix.sidx[q][1]].carrier
    # slong: sites (s, a, L) of the plan's draw
    rs_ = DV.slong_rounds(:slong, tp, M, rng)
    allsites = [x for r in rs_ for x in r]
    for cls in unique(cname(x[1]) for x in allsites)
        cs = [x for x in allsites if cname(x[1]) == cls]
        pick = cs[sort(randperm(rng, length(cs))[1:min(4nsite, length(cs))])]
        rounds = Vector{Vector{Tuple}}()
        for x in pick                                     # one unit per round (footprints: the unit's node)
            r = findfirst(rr -> all(y -> tp.snode[y[1]] != tp.snode[x[1]], rr), rounds)
            r === nothing ? push!(rounds, Tuple[x]) : push!(rounds[r], x)
        end
        for rd in rounds
            tab = predict_table(:slong, tp, [rd])
            d = round_diag(:slong, tab, st, cp, sp, k; ndraw=ndraw, seed=seed + length(rows))
            for (b, (s, a, Lx)) in enumerate(rd)
                dE = Dict((s, mod1(a + j, T)) => ks1[s] * M.sh[s] for j in 1:Lx)
                tg, _ = project(gapE, dE)
                for ch in 1:C
                    dr = d.draws[ch, b, :]
                    push!(rows, (kind=:slong, cls=cls, ta=-1, sb=5, slots=2, win=Lx, ncell=1, chain=ch, start=ch <= hA ? "A" : "B",
                                 escale=ks1[s] * M.sh[s], tmin=d.tmin[ch, b], tlo=d.tlo[ch, b], thi=d.thi[ch, b], cmean=d.cmean[ch, b],
                                 csd=d.csd[ch, b], wlo=d.wlo[ch, b][1], whi=d.whi[ch, b][1], guard=d.over[ch, b],
                                 null=count(==(0.0), dr) / ndraw, absdraw=mean(abs, dr), sddraw=std(dr), energy=mean(abs, dr) * ks1[s] * M.sh[s],
                                 tgapE=tg, tgapX=NaN, toward=closing(dr, ch <= hA, tg), tmin_over_sd=d.tmin[ch, b] / max(d.csd[ch, b], 1e-300)))
                end
            end
        end
    end
    # sblkg: the plateau of every bucket at L = 32 and L = 2
    for Lb in (2, 32), U in gr.buckets
        f = DV.blkgsym(Lb, U, false)
        rds = DV.block_group_rounds(Lb, U, tp, rng)
        isempty(rds) && continue
        allg = [x for r in rds for x in r]
        pick = allg[sort(randperm(rng, length(allg))[1:min(nsite, length(allg))])]
        rd = Tuple[]
        for x in pick                                     # disjoint node sets in one round
            any(y -> !isempty(intersect(Set(tp.snode[y[1]]), Set(tp.snode[x[1]]))), rd) || push!(rd, x)
        end
        tab = predict_table(f, tp, [rd])
        d = round_diag(f, tab, st, cp, sp, k; ndraw=ndraw, seed=seed + length(rows))
        for (b, (us, b0, p)) in enumerate(rd)
            dE = Dict((u, b0 + j) => ks1[u] * M.sh[u] for u in us for j in 1:Lb)
            tg, _ = project(gapE, dE)
            esc = sum(ks1[u] * M.sh[u] for u in us)
            for ch in 1:C
                dr = d.draws[ch, b, :]
                push!(rows, (kind=Symbol(:sblkg, Lb), cls=cname(us[1]), ta=-1, sb=U, slots=length(us) * (Lb + 1), win=Lb, ncell=length(us),
                             chain=ch, start=ch <= hA ? "A" : "B", escale=esc, tmin=d.tmin[ch, b], tlo=d.tlo[ch, b], thi=d.thi[ch, b],
                             cmean=d.cmean[ch, b], csd=d.csd[ch, b], wlo=d.wlo[ch, b][1], whi=d.whi[ch, b][1], guard=d.over[ch, b],
                             null=count(==(0.0), dr) / ndraw, absdraw=mean(abs, dr), sddraw=std(dr), energy=mean(abs, dr) * esc,
                             tgapE=tg, tgapX=NaN, toward=closing(dr, ch <= hA, tg), tmin_over_sd=d.tmin[ch, b] / max(d.csd[ch, b], 1e-300)))
            end
        end
    end
    return rows
end

"Per (kind, class, time depth, space level): sites, medians of the energy per draw, |t|, |t_gap|, their ratio, the null fraction, the walls."
function summarize(rows)
    keys_ = unique((r.kind, r.cls, r.ta, r.sb) for r in rows)
    out = Any[]
    med(x) = isempty(x) ? NaN : median(x)
    for key in sort(keys_; by=x -> (string(x[1]), x[2], x[3], x[4]))
        rr = [r for r in rows if (r.kind, r.cls, r.ta, r.sb) == key]
        tg = [abs(isfinite(r.tgapE) ? r.tgapE : r.tgapX) for r in rr]
        ratio = [r.absdraw / max(t, 1e-300) for (r, t) in zip(rr, tg) if isfinite(t) && t > 0]
        walls = vcat([r.wlo for r in rr], [r.whi for r in rr])
        cw = Dict(w => count(==(w), walls) for w in unique(walls))
        wtxt = join(["$(w):$(round(100 * n / length(walls); digits=0))%" for (w, n) in sort(collect(cw); by=x -> -x[2])], " ")
        push!(out, (kind=key[1], cls=key[2], ta=key[3], sb=key[4], n=length(rr), slots=med([r.slots for r in rr]),
                    energy_MWh=med([r.energy for r in rr]), absdraw=med([r.absdraw for r in rr]), csd=med([r.csd for r in rr]),
                    tgap=med(filter(isfinite, tg)), draw_over_gap=med(ratio),
                    toward=(v = filter(isfinite, [r.toward for r in rr]); isempty(v) ? NaN : mean(v)), null=mean(r.null for r in rr),
                    guard=mean(Float64(r.guard) for r in rr), walls=wtxt))
    end
    return out
end

"Write rows of NamedTuples as CSV."
function write_rows(path, rows)
    isempty(rows) && return
    open(path, "w") do io
        println(io, join(string.(keys(rows[1])), ","))
        for r in rows
            println(io, join([x isa AbstractString ? "\"$x\"" : x isa AbstractFloat ? @sprintf("%.6g", x) : string(x) for x in values(r)], ","))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_predict(ARGS[1], ARGS[2], ARGS[3])
end
