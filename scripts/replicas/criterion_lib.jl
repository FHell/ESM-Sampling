# The end-to-end criterion of the mixing half on the replica–Langevin sampler (campaign H21, ledger
# E38; docs/system/roadmap.md "Current focus", CLAUDE.md "What has to mix"): replica chains from
# far-apart capacity starts (low ×0.5, high ×2, `chain_starts`) and the question whether their
# capacity scores meet, per carrier and as coarse spatial contrasts of the per-node capacities, how
# large the dispatch lag is, and what it costs. Estimators on the records of a run
# (`replicas/<c>/...` of the out.h5 of device/scripts/run_device.jl, docs/system/data.md); pure
# Julia on ESMSampling (HDF5, TOML, `haar_basis`), no Reactant: included by
# scripts/replicas/criterion.jl and test/test_replica_criterion.jl.
#
# The estimators (all over the chains of one run; the records are the host checkpoints, one per
# `record_every` steps; chains from the low start against chains from the high start):
#   * the spread: over the production records (after the warm-up; all records without a warm-up) the
#     mean m and variance of every chain; s_pool = √((v_low + v_high)/2) with v_start the mean of the
#     start's chains' production variances (the stationary sd of the series).
#   * production means (the rule of H13, H14): the low and high starts "meet in production" when
#     |m_low − m_high| ≤ s_pool, m_low, m_high the means over the start's chains and the production
#     records (z = |m_low − m_high| / s_pool, met when z ≤ 1).
#   * meeting record (`spread_meeting`; the operation-mixing ladder's `meeting` compares block means
#     with the within-BLOCK spread, which is far smaller than the stationary sd for series that wander
#     slowly, as capacities do, and so reports "not met" for chains that agree in production; here the
#     scale is the stationary sd): blocks of W = max(5, ⌈n/45⌉) records; a block agrees when the low
#     chains' and the high chains' means over the block differ by at most κ s_pool, κ = 2 (the block
#     means of a slowly wandering series scatter by about s_pool, so a gap below 1 sd cannot be resolved
#     per block; the production means above are judged at 1); the meeting record is
#     the first agreeing block from which at least 90 % of the later blocks agree, "not met" when that
#     tail covers less than 10 % of the run. Reported as a step (record × record_every) and as the wall
#     seconds of the record. A series that is not met in production (z > 1) is not met.
#   * coarse spatial contrasts: the per-node capacities of a k field (`knodes`, the field's support
#     nodes) projected on the field's Haar basis of the partition, c = Uᵀk, U = `haar_basis(parts,
#     support; edges)` (the columns: "net" = the top cell, "c<d>" contrasts between countries at the
#     bisection depth d, "n<d>" between nodes of a country), each coefficient a series with the
#     meeting rule above; per (field, level) the number of coefficients, those not met, the latest
#     and the median meeting step, the largest production z.
using Statistics, Printf
include(joinpath(@__DIR__, "..", "mixing", "scale_lib.jl"))     # `meeting`, `loglog_fit`
using ESMSampling: haar_basis

# ---------------------------------------------------------------------------------------------
# series: meeting and production means
# ---------------------------------------------------------------------------------------------

"Chain order for `meeting`: the chains of the low start first, then those of the high start; (order, number of low chains)."
function start_order(starts::AbstractVector{<:AbstractString})
    lo = findall(==("low"), starts)
    hi = findall(==("high"), starts)
    (isempty(lo) || length(lo) != length(hi)) && error("start_order: equal numbers of low and high chains needed, got $(length(lo)) low, $(length(hi)) high")
    return vcat(lo, hi), length(lo)
end

"""
    series_meeting(X, starts, rec_every, wall; nwarm=0) -> NamedTuple

X: chains × records of one quantity (chain c from `starts[c]`, "low" or "high"). The meeting record
(`spread_meeting`, header) as a step (`meet_step` = record · `rec_every`; −1 not met) and in wall seconds
since the first record (`meet_wall`; NaN not met; `wall`: wall seconds of the records of the first
chain), and the production statistics of the records after `nwarm` records: `m_low`, `m_high`, `s_pool`,
`z` = |m_low − m_high| / s_pool (Inf when s_pool = 0 and the means differ, 0 when they are equal),
`met_prod` = z ≤ 1, and `mean` the mean of both over production.
"""
function series_meeting(X::AbstractMatrix, starts, rec_every::Integer, wall::AbstractVector; nwarm::Int=0,
                        nblocks::Int=45, frac=0.9, tail=0.1, minblock::Int=5, kappa=2.0)
    ord, nl = start_order(starts)
    Xo = X[ord, :]
    n = size(X, 2)
    P = Xo[:, nwarm+1:end]
    size(P, 2) >= 2 || (P = Xo)
    mc = vec(mean(P; dims=2)); vc = vec(var(P; dims=2, corrected=false))
    ml, mh = mean(mc[1:nl]), mean(mc[nl+1:end])
    s = sqrt((mean(vc[1:nl]) + mean(vc[nl+1:end])) / 2)
    z = s > 0 ? abs(ml - mh) / s : (ml == mh ? 0.0 : Inf)
    rec, met = spread_meeting(Xo, nl, kappa * s; nblocks, frac, tail, minblock)
    met &= z <= 1
    return (; met, meet_rec=met ? rec : -1, meet_step=met ? rec * rec_every : -1,
            meet_wall=met ? wall[rec] - wall[1] : NaN, m_low=ml, m_high=mh, s_pool=s, z, met_prod=z <= 1, mean=(ml + mh) / 2)
end

"""
    spread_meeting(X, nl, s; nblocks=45, frac=0.9, tail=0.1, minblock=5) -> (record, met)

X: chains × records with the `nl` low chains first; the rule of the header (blocks of
W = max(minblock, ⌈n/nblocks⌉) records agree when the two starts' block means differ by at most `s`; the caller passes κ s_pool).
"""
function spread_meeting(X::AbstractMatrix, nl::Int, s::Real; nblocks::Int=45, frac=0.9, tail=0.1, minblock::Int=5)
    n = size(X, 2)
    W = max(minblock, cld(n, nblocks))
    nb = n ÷ W
    nb < 1 && return (n + 1, false)
    scale = maximum(abs, X; init=0.0)
    agree = falses(nb)
    for b in 1:nb
        r = (b - 1) * W + 1:b * W
        d = abs(mean(X[1:nl, r]) - mean(X[nl+1:end, r]))
        agree[b] = s > 0 ? d <= s : d <= 1e-9 * max(scale, 1e-300)
    end
    good = cumsum(reverse(agree))
    for b in 1:nb
        agree[b] || continue
        len = nb - b + 1
        if good[len] >= frac * len
            (len * W >= tail * n) || return (n + 1, false)
            return ((b - 1) * W + 1, true)
        end
    end
    return (n + 1, false)
end

# ---------------------------------------------------------------------------------------------
# coarse contrasts of the per-node capacities
# ---------------------------------------------------------------------------------------------

"""
Level labels of the columns of a Haar basis (U, counts) of `haar_basis`: "net" (the top cell),
"c<d>" (contrasts between countries, d the bisection depth), "n<d>" (between nodes inside a
country); the number of support nodes of every column. The depth of a column is the number of
columns of the same partition level whose support strictly contains its own. (As `basis_labels` of
device/scripts/opmix_lib.jl, which loads ESMDevice.)
"""
function basis_labels(U, counts::Vector{Int})
    S, n = size(U)
    sup = [Set(findall(!iszero, U[:, j])) for j in 1:n]
    lev = [findfirst(>=(j), counts) for j in 1:n]
    lab = String[]
    for j in 1:n
        q = lev[j]
        if q == 1
            push!(lab, "net")
        else
            d = count(i -> i != j && lev[i] == q && length(sup[i]) > length(sup[j]) && issubset(sup[j], sup[i]), 1:n)
            push!(lab, (q == 2 ? "c" : q == 3 ? "n" : "l$(q)_") * string(d))
        end
    end
    return lab, length.(sup)
end

"Space kind of a level label: `net`, `country` (c*), `node` (n*), else the label."
space_kind(lab::AbstractString) = lab == "net" ? "net" : startswith(lab, "c") ? "country" : startswith(lab, "n") ? "node" : lab    # ("net" first: it starts with "n")

"""
    field_bases(parts, supports, edges) -> Vector{NamedTuple}

Per k field: the Haar basis of the model's partition on the field's support (`U`), the labels and
sizes of its columns. `parts` = P.E.parts, `supports[f]` = the support nodes of field f,
`edges` = `ESMSampling.transfer_edges(P.E.sys)`.
"""
function field_bases(parts, supports, edges)
    out = NamedTuple[]
    for sup in supports
        U, counts, _ = haar_basis(parts, collect(sup); edges=edges)
        lab, sz = basis_labels(U, counts)
        push!(out, (; U=Matrix(U), counts, labels=lab, sizes=sz, support=collect(sup)))
    end
    return out
end

"""
    contrast_levels(K, lens, bases, starts, rec_every, wall; nwarm=0) -> (rows, perfield)

K: (Σ_f |support_f|) × records of the chain (stack of the fields, `knodes`) of every chain: a
vector of such matrices, one per chain (chain c from `starts[c]`). Per (field, level label): the
number of coefficients, those not met, the latest and median meeting step of the met ones, the
largest production z, and the rms production gap of the level relative to the field's production
mean total (`gap_rel`). `rows` a vector of NamedTuples, `perfield[f]` the field's totals' production mean.
"""
function contrast_levels(K::AbstractVector, lens::AbstractVector{<:Integer}, bases, starts, rec_every::Integer, wall; nwarm::Int=0)
    nf, nch = length(lens), length(K)
    off = vcat(0, cumsum(lens))
    rows = NamedTuple[]
    totals = Float64[]
    for f in 1:nf
        B = bases[f]
        r = off[f]+1:off[f+1]
        size(B.U, 1) == length(r) || error("contrast_levels: field $f has $(length(r)) node rows, its basis $(size(B.U, 1))")
        Cc = [B.U' * K[c][r, :] for c in 1:nch]                           # coefficients × records, per chain
        tot = mean(sum(K[c][r, nwarm+1:end]; dims=1) for c in 1:nch) |> mean
        push!(totals, tot)
        res = Dict{String,Any}()
        for lab in unique(B.labels)
            js = findall(==(lab), B.labels)
            met_steps, nnot, zmax, gaps = Int[], 0, 0.0, Float64[]
            for j in js
                X = reduce(vcat, [reshape(Cc[c][j, :], 1, :) for c in 1:nch])
                sm = series_meeting(X, starts, rec_every, wall; nwarm=nwarm)
                sm.met ? push!(met_steps, sm.meet_step) : (nnot += 1)
                isfinite(sm.z) && (zmax = max(zmax, sm.z))
                sm.z == Inf && (zmax = Inf)
                push!(gaps, sm.m_low - sm.m_high)
            end
            push!(rows, (; field=f, level=lab, kind=space_kind(lab), ncoef=length(js), n_notmet=nnot,
                         meet_max=isempty(met_steps) ? -1 : maximum(met_steps), meet_med=isempty(met_steps) ? -1 : round(Int, median(met_steps)),
                         z_max=zmax, gap_rel=tot != 0 ? sqrt(mean(abs2, gaps)) / abs(tot) : NaN))
        end
    end
    return rows, totals
end


"""
    country_pseudo_k(Q, qnames, carriers, supports, node_country) -> Matrix

Runs recorded before `replicas/<c>/knodes` existed keep the country totals of every carrier among the
monitored quantities (`chains/<c>/Q`, rows `qnames` = "k_<carrier>_<country>"). The "net" and
country-contrast coefficients c = Uᵀk of the Haar basis are constant on a country's nodes, so they follow
from the country totals alone: the pseudo node array puts each country's total on the first of its
support nodes (all other nodes 0), stacked field by field as `knodes`; its "net" and "c<d>" coefficients
are those of the real capacities, its node-level ("n<d>") coefficients are not (drop them). `Q`:
quantities × records of one chain; `node_country[n]` the country label of node n.
"""
function country_pseudo_k(Q::AbstractMatrix, qnames::AbstractVector{<:AbstractString}, carriers, supports, node_country)
    idx = Dict(String(n) => i for (i, n) in enumerate(qnames))
    blocks = Matrix{Float64}[]
    for (f, sup) in enumerate(supports)
        K = zeros(length(sup), size(Q, 2))
        for cty in unique(node_country[collect(sup)])
            j = findfirst(n -> node_country[n] == cty, sup)
            r = get(idx, "k_$(carriers[f])_$(cty)", 0)
            r == 0 && error("country_pseudo_k: no quantity k_$(carriers[f])_$(cty)")
            K[j, :] .= Q[r, :]
        end
        push!(blocks, K)
    end
    return reduce(vcat, blocks)
end

# ---------------------------------------------------------------------------------------------
# the lag of the dispatch (probes) and the cost
# ---------------------------------------------------------------------------------------------

"""
    lag_stats(gap, dtilde, pstep, nwarm_steps) -> NamedTuple

Probe records of one chain: `gap` (carriers × probes, gap/β_k∂K), `dtilde` (probes), `pstep` (the
step of each probe's copy), production probes those with step > `nwarm_steps`. Per carrier the
mean gap and its standard error over the production probes (`gap_mean`, `gap_se`), the mean D̃
(`dtilde_mean`) and the number of probes.
"""
function lag_stats(gap::AbstractMatrix, dtilde::AbstractVector, pstep::AbstractVector, nwarm_steps::Real)
    sel = findall(>(nwarm_steps), pstep)
    n = length(sel)
    gm = n > 0 ? vec(mean(gap[:, sel]; dims=2)) : fill(NaN, size(gap, 1))
    gs = n > 1 ? vec(std(gap[:, sel]; dims=2)) ./ sqrt(n) : fill(NaN, size(gap, 1))
    return (; gap_mean=gm, gap_se=gs, dtilde_mean=n > 0 ? mean(dtilde[sel]) : NaN, nprobes=n)
end

"Seconds per step of the production records: (wall(last) − wall(first production record)) / the steps between; NaN with fewer than two records."
function wall_per_step(wall::AbstractVector, rec_every::Integer, nwarm_rec::Int)
    i0 = max(nwarm_rec + 1, 1)
    length(wall) - i0 < 1 && return NaN
    return (wall[end] - wall[i0]) / ((length(wall) - i0) * rec_every)
end

"""
The device and host seconds per step from `device_profile_seconds` of summary_device.toml (per step,
averaged over the run): device = operation + repair + score + langevin + weather + rebuild + probe;
host = host + weather_host + download + gate (the host loop, the weather process on the host, the
downloads, the gate); `redraw_wait`, `redraw` as recorded.
"""
function cost_parts(prof::AbstractDict)
    g(k) = Float64(get(prof, k, 0.0))
    dev = sum(g, ("operation", "repair", "score", "langevin", "weather", "rebuild", "probe"))
    host = sum(g, ("host", "weather_host", "download", "gate"))
    return (; device_s=dev, host_s=host, step_s=dev + host, host_share=dev + host > 0 ? host / (dev + host) : NaN,
            operation_s=g("operation"), redraw_wait_s=g("redraw_wait"), compile_s=sum(Float64(v) for (k, v) in prof if startswith(k, "compile_")))
end

# ---------------------------------------------------------------------------------------------
# ladder across runs
# ---------------------------------------------------------------------------------------------

"""
    ladder_fits(rows, key) -> Vector{NamedTuple}

`rows`: one NamedTuple per run with `N`, `T`, `family` (a label of what must be equal: families,
repair, replicas) and the numeric field `key`. For every group with equal T the fit of log key on
log N, and for every group with equal N the fit of log key on log T (`loglog_fit`; the exponent is
reported only with at least three rungs, else NaN; non-positive and non-finite values are left out
and counted).
"""
function ladder_fits(rows, key::Symbol)
    out = NamedTuple[]
    for (axis, other) in ((:N, :T), (:T, :N))
        for fam in unique(r.family for r in rows), ov in unique(getproperty(r, other) for r in rows)
            sel = [r for r in rows if r.family == fam && getproperty(r, other) == ov]
            length(sel) >= 2 || continue
            x = Float64[getproperty(r, axis) for r in sel]; y = Float64[getproperty(r, key) for r in sel]
            f = loglog_fit(x, y)
            push!(out, (; key=String(key), axis=String(axis), fixed="$(other)=$ov", family=fam, n=f.n, slope=f.n >= 3 ? f.slope : NaN,
                        se=f.se, xs=x, ys=y))
        end
    end
    return out
end
