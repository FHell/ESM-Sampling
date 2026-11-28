# Phase 1c of E36 (docs/st_hierarchy.md §11): do the per-unit capacity scores differ between the two starts of
# an operation-mixing run (campaign H15) where its slow coordinates have not met? Plain arrays, no compile:
# from a snapshot of opmix_device.jl, sweeps of the fast families only (`DV.FAMILIES_FAST`: they leave the
# seasonal and regional coordinates where they are), the capacity score s_k (`cap_score`, the score the
# Langevin drift uses) of every investable unit after every sweep, then per unit the between-start
# difference of the means against the within-start differences and their standard errors (per-sweep sd and
# the integrated autocorrelation time), in units of the unit's capex force β_k ∂K/∂k after the ratio
# r = β_k/β_v (the drift is −β_k∂K + r s̄: r D/f is the difference of the Langevin drift between the two
# positions in units of the capex force, the units of the lag probe's gap, docs/system/sampler.md §11.4).
#
#   include("device/scripts/score_gap.jl")    # in a session with opmix_lib.jl loaded (ML, DV, ObsSpec, …)
#   G = score_setup(cfgpath, snapshot)        # problem, starts, snapshot state, plan of the fast families
#   R = score_run!(G, nsweeps)                # per sweep (nsweeps, C, fields, nodes) scores and forces,
#                                             # tier-B coefficients at the start and the end
#   tab = score_table(G, R; burn)             # per unit: means, SEs, between and within differences
#   score_summary(G, tab), slow_check(G, R)   # per field; the slow coordinates before and after
isdefined(Main, :ObsSpec) || include(joinpath(@__DIR__, "opmix_lib.jl"))

"Problem, the two starts, the snapshot's state, the observables and the plan of the fast families (arrays)."
function score_setup(cfgpath::AbstractString, snapshot::AbstractString; capacities="heuristic", seed=31)
    cfg = ML.load_config(cfgpath)
    pr = opmix_problem(cfg, capacities)
    P, s0 = pr.P, pr.s0
    L = ML.nlevels(P) - 1
    C = cfg.nchains
    M, ix = DV.pack(P, L)
    chains = [s0 for _ in 1:C]
    S = DV.to_device(P, M, ix, chains)
    make_starts!(S, P, M, ix; hmin=cfg.storage_long_hours)
    cnt = read_opmix_snapshot!(snapshot, S)
    cnt === nothing && error("no snapshot at $snapshot")
    O = ObsSpec(P, M, ix, chains; seed=cfg.seed)
    LM = ML.LocalModel(P, L; cell_power=cfg.cell_level_power, xr_partner=cfg.xloc_partner_hops, xr_ball=cfg.xloc_ball_hops)
    pl = DV.plan(M, S, P.βv; cls=DV.proxy_class(S.dnet, DV.load_shares(P, chains)), families=DV.FAMILIES_FAST,
                 cells=DV.cell_info(P, LM, ix), budget=256 * 2.0^20, jump=:auto, backend="cpu", rng=MersenneTwister(303),
                 sources=DV.host_sources(P, LM, ix; chains=C), tables=DV.host_tables(nothing),
                 slong_moves=cfg.storage_long_moves, slong_hours=cfg.storage_long_hours, group_budget=cfg.storage_group_budget)
    Rid = x -> deepcopy(x)
    st = DV.flat_state(M, S)
    rb, _ = DV.rebuild_program(M, DV.rebuild_dims(C, M, ix), Rid, (st, S.kg, S.ks, S.dnet, S.cren, S.capren); compile=false)
    st, _, _, _ = rb(st, S.kg, S.ks, S.dnet, S.cren, S.capren)
    return (; cfg, P, M, ix, C, S, O, pl, st, sweep=cnt["sweep"], rng=MersenneTwister(collect(reinterpret(UInt32, [UInt64(seed)]))))
end

"Capacity scores and capex forces (C, fields, nodes) of the investable units of host state S (NaN where a node has none)."
function unit_scores(O, S, M)
    r, _ = DV.cost_parts(M, S)
    sc = DV.cap_score(O.KP, O.RP, S.ω, S.uc, S.e, S.kg, S.ks, O.RS.kr, O.RS.A, r, Val(O.physical); βv=O.βv, βk=O.βk)
    nf, Nn, C = length(O.um), length(O.um[1]), size(S.ω, 1)
    s, f = fill(NaN, C, nf, Nn), fill(NaN, C, nf, Nn)
    for fi in 1:nf, (n, (b, q)) in enumerate(O.um[fi])
        b == 0 && continue
        s[:, fi, n] .= b == 1 ? sc.sg[:, q] : b == 2 ? sc.ss[:, q] : sc.sr[:, q]
        f[:, fi, n] .= b == 1 ? sc.fg[:, q] : b == 2 ? sc.fs[:, q] : sc.fr[:, q]
    end
    return s, f
end

"`nsweeps` sweeps of the fast families from G's state; per sweep the unit scores and forces, tier B at the start and the end."
function score_run!(G, nsweeps::Int; log_every=25)
    O, M, C, pl = G.O, G.M, G.C, G.pl
    nf, Nn = length(O.um), length(O.um[1])
    SC, FC = zeros(nsweeps, C, nf, Nn), zeros(nsweeps, C, nf, Nn)
    Sh = deepcopy(G.S)
    DV.unflat!(Sh, G.st)
    cB0 = observe(O, Sh, M, zeros(C))[4]
    st, gd, fv = G.st, DV.guard_zeros(C, length(pl.fams)), Val(pl.fams)
    t0 = time()
    for s in 1:nsweeps
        st, gd = DV.run_sweeps_g(st, gd, pl.cp, pl.sp, pl.k, pl.dev, 1, G.rng, fv)
        DV.unflat!(Sh, st)
        SC[s, :, :, :], FC[s, :, :, :] = unit_scores(O, Sh, M)
        s % log_every == 0 && (println("sweep ", s, " ", round(time() - t0; digits=0), " s"); flush(stdout))
    end
    cB1 = observe(O, Sh, M, zeros(C))[4]
    return (; SC, FC, cB0, cB1, S=Sh, st, seconds=time() - t0)
end

"Integrated autocorrelation time (Sokal's window, c = 5) of a series; 1 for a constant one."
function iact(x::AbstractVector)
    n = length(x); y = x .- mean(x); v = sum(abs2, y) / n
    v <= 0 && return 1.0
    τ = 1.0
    for k in 1:n-1
        ρ = sum(y[1:n-k] .* y[1+k:n]) / (n * v)
        τ += 2ρ
        k >= 5τ && break
    end
    return max(τ, 1.0)
end

"""
Per unit (field, node): chain means after `burn` sweeps, their SEs (sd √(τ/n), τ per chain), the between-start
difference D = mean(A) − mean(B) with SE, the within-start differences W1 = c1 − c2, W2 = c3 − c4 with SEs,
the capex force f (chain 1) and the normalised differences r D/f, r W/f (r = β_k/β_v: the drift's units);
`need` the sweeps for a per-unit SE of 0.1 f (sd/f and τ of this run). C = 4 chains assumed (1–2 A, 3–4 B).
"""
function score_table(G, R; burn=10)
    rk = G.O.βk / G.O.βv
    SC, FC = R.SC, R.FC
    n, C, nf, Nn = size(SC)
    C == 4 || error("score_table: 4 chains (two per start) assumed")
    rows = Any[]
    names = [string(sp.name) for sp in G.P.E.kspecs]
    for fi in 1:nf, nd in 1:Nn
        isnan(SC[1, 1, fi, nd]) && continue
        m, se, τ = zeros(C), zeros(C), zeros(C)
        for c in 1:C
            x = SC[burn+1:end, c, fi, nd]
            m[c] = mean(x); τ[c] = iact(x); se[c] = std(x) * sqrt(τ[c] / length(x))
        end
        f = FC[end, 1, fi, nd]
        D = (m[1] + m[2]) / 2 - (m[3] + m[4]) / 2; seD = 0.5 * sqrt(sum(abs2, se))
        W1, W2 = m[1] - m[2], m[3] - m[4]
        push!(rows, (field=names[fi], node=nd, f=f, mean=mean(m), sd=mean(std(SC[burn+1:end, c, fi, nd]) for c in 1:C), tau=maximum(τ),
                     D=D, seD=seD, zD=D / seD, W1=W1, zW1=W1 / sqrt(se[1]^2 + se[2]^2), W2=W2, zW2=W2 / sqrt(se[3]^2 + se[4]^2),
                     Df=rk * D / f, seDf=rk * seD / abs(f), W1f=rk * W1 / f, W2f=rk * W2 / f,
                     need=(rk * mean(std(SC[burn+1:end, c, fi, nd]) for c in 1:C) / abs(f) / 0.1)^2 * maximum(τ)))
    end
    return rows
end

"""
Per field: units, units beyond 3 SE between the starts and within (either pair), the mean z² between and
within (≈ 1 without a difference), the largest |r D/f| (its node, z), the median SE and the 90 % quantile
of |r D/f|, the field's summed r D and SE in units of its summed force, the median τ and the sweeps for a
per-unit SE of 0.1; `ratio` the field's r ⟨s⟩/Σf (1 at stationary capacities, sampler.md §11.4).
"""
function score_summary(tab; rk=1.0)
    out = Any[]
    for fld in unique(r.field for r in tab)
        rr = [r for r in tab if r.field == fld]
        i = argmax([abs(r.Df) for r in rr])
        sumf = sum(r.f for r in rr)
        push!(out, (field=fld, units=length(rr), between3=count(r -> abs(r.zD) > 3, rr),
                    within3=count(r -> abs(r.zW1) > 3, rr) + count(r -> abs(r.zW2) > 3, rr),
                    z2D=mean(r.zD^2 for r in rr), z2W=mean((r.zW1^2 + r.zW2^2) / 2 for r in rr),
                    maxDf=rr[i].Df, at=rr[i].node, z=rr[i].zD, medSEf=median(r.seDf for r in rr),
                    q90absDf=quantile([abs(r.Df) for r in rr], 0.9),
                    fieldDf=rk * sum(r.D for r in rr) / sumf, fieldSEf=rk * sqrt(sum(r.seD^2 for r in rr)) / abs(sumf),
                    medtau=median(r.tau for r in rr), need=median(r.need for r in rr),
                    ratio=rk * sum(r.mean for r in rr) / sumf))
    end
    return out
end

"""
The slow coordinates before and after the sweeps: per class of the tier-B coefficients (field, time depth,
space level), the gap between the starts' means (A − B) at the start and at the end, and its change, in
units of the starts' gap (median over the class's coefficients); for the classes with time depth ≤ `tmax`.
"""
function slow_check(G, R; tmax=2, fields=nothing)
    O = G.O
    out = Any[]
    hA = G.C ÷ 2
    for (j, k) in enumerate(O.cls)
        k.tdepth <= tmax || continue
        nm = O.F[k.field].name
        fields === nothing || nm in fields || continue
        idx = k.offB .+ (1:length(k.pairs))
        g0 = vec(mean(R.cB0[idx, 1:hA]; dims=2) .- mean(R.cB0[idx, hA+1:end]; dims=2))
        g1 = vec(mean(R.cB1[idx, 1:hA]; dims=2) .- mean(R.cB1[idx, hA+1:end]; dims=2))
        w0 = vec(abs.(R.cB0[idx, 1] .- R.cB0[idx, 2]) .+ abs.(R.cB0[idx, 3] .- R.cB0[idx, 4])) ./ 2
        isempty(g0) && continue
        push!(out, (field=nm, tdepth=k.tdepth, slevel=k.slevel, n=length(idx), gap_over_within=median(abs.(g0) ./ max.(w0, 1e-30)),
                    change_over_gap=median(abs.(g1 .- g0) ./ max.(abs.(g0), 1e-30))))
    end
    return out
end

"Correlation across the nodes of a field's normalised between-start difference with a node vector (NaN-safe)."
function node_corr(tab, fld, v)
    rr = [r for r in tab if r.field == fld]
    x = [r.Df for r in rr]; y = [v[r.node] for r in rr]
    ok = isfinite.(x) .& isfinite.(y)
    return count(ok) > 2 && std(y[ok]) > 0 ? cor(x[ok], y[ok]) : NaN
end

"Rows to a CSV file."
function write_score_rows(path, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(string.(keys(rows[1])), ","))
        for r in rows; println(io, join(string.(values(r)), ",")); end
    end
end

"""
Projection of a field's normalised between-start difference r D/f on a node pattern v (e.g. the tilt sign of
the first country contrast, `tilt_sign`): amplitude a = Σ v x / Σ v² with its SE from the units' SEs, z = a/SE,
and the correlation; the same for the two within-start differences (the null).
"""
function node_projection(tab, fld, v)
    rr = [r for r in tab if r.field == fld && v[r.node] != 0]
    w = [v[r.node] for r in rr]; den = sum(abs2, w)
    a = sum(w .* [r.Df for r in rr]) / den
    se = sqrt(sum(abs2, w .* [r.seDf for r in rr])) / den
    aw = [sum(w .* [getfield(r, x) for r in rr]) / den for x in (:W1f, :W2f)]
    return (field=fld, units=length(rr), a=a, se=se, z=a / se, corr=node_corr(tab, fld, v), a_within1=aw[1], a_within2=aw[2])
end
