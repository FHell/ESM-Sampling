# Scale-resolved mixing statistics (ledger E34, docs/mixing_ladder.md): the dyadic time basis of
# the observables, the estimators of the per-scale analysis, and the reader of the records written
# by device/scripts/opmix_device.jl. Pure Julia on top of ESMSampling (HDF5, TOML), no Reactant:
# included by the device driver (device project), by scripts/mixing/opmix_scales.jl (root project,
# also on CPU nodes) and by the deterministic check device/test/test_opmix.jl.
#
# Estimators (all over the chains of one run; chains 1..C/2 from start A, the rest from start B):
#   * τ_int: Sokal's automatic window (c = 5) on the autocovariance pooled over the chains around
#     their common mean (a chain that has not met the others keeps ρ(t) high), computed by FFT;
#     "unresolved" when the window does not close before n/3 lags, when n < 50 τ, or when the
#     segment drifts (last third against first third beyond 3 standard errors computed with τ);
#   * 1 − ρ₁: one minus the lag-1 autocorrelation of the same pooled estimate;
#   * the meeting record: the record from which the two starts' means agree within the
#     within-start spread in ≥ 90 % of the later blocks (block length max(5, n/100) records),
#     or "not met" when that tail is shorter than 10 % of the run;
#   * the stationary sd: the pooled sd around the common mean over the analysis segment
#     (records after max(meeting, n/10));
#   * the gap readout (`gap_blocks`, `gap_summary`, `write_gaps`): in 10 equal blocks of the run the
#     two starts' gap |m_A − m_B| against the within-start spread, and the e-folding of the gap in
#     sweeps from a fit of log gap on the block-centre sweep (blocks 2–10), for the unmet coordinates.
using Statistics, Printf, Random
import ESMSampling
const SL_HDF5 = ESMSampling.HDF5
const SL_TOML = ESMSampling.TOML

# ---------------------------------------------------------------------------------------------
# time basis: graph Haar on the path of T steps (the bisection of `ESMSampling.haar_basis` with
# singleton cells in time order), orthonormal and complete for any T
# ---------------------------------------------------------------------------------------------

"""
Haar basis of ℝᵀ on the path 1…T: vector 1 the mean (1/√T), then the contrasts of the balanced
bisection in preorder (as `bisect_contrasts!`: the first half has ⌊n/2⌋ steps), split j contrasting
[a_j, h_j] against [h_j+1, b_j] with weights (1/|A|, −1/|B|)/√(1/|A| + 1/|B|). `depth[j]` is the
bisection depth (0: the two halves of the year; −1 the mean), so block length ≈ T/2^(depth+1) steps.
"""
struct PathHaar
    T::Int
    a::Vector{Int}
    h::Vector{Int}
    b::Vector{Int}
    depth::Vector{Int}
end

function PathHaar(T::Int)
    a, h, b, d = [1], [0], [T], [-1]
    function rec(lo, hi, dep)
        n = hi - lo + 1
        n < 2 && return
        k = argmin([abs(2j - n) for j in 1:n-1])       # as bisect_contrasts! (first minimum)
        push!(a, lo); push!(h, lo + k - 1); push!(b, hi); push!(d, dep)
        rec(lo, lo + k - 1, dep + 1)
        rec(lo + k, hi, dep + 1)
    end
    rec(1, T, 0)
    return PathHaar(T, a, h, b, d)
end

"Coefficients of every column of X (T × S) in the path Haar basis: C (T × S), C = Uᵀ X, by prefix sums."
function time_coefs(H::PathHaar, X::AbstractMatrix)
    T, S = size(X)
    T == H.T || error("time_coefs: $(T) rows, basis of $(H.T)")
    P = zeros(T + 1, S)
    @inbounds for s in 1:S, t in 1:T
        P[t+1, s] = P[t, s] + X[t, s]
    end
    C = zeros(T, S)
    @inbounds for s in 1:S
        C[1, s] = P[T+1, s] / sqrt(T)
        for j in 2:T
            a, h, b = H.a[j], H.h[j], H.b[j]
            na, nb = h - a + 1, b - h
            C[j, s] = ((P[h+1, s] - P[a, s]) / na - (P[b+1, s] - P[h+1, s]) / nb) / sqrt(1 / na + 1 / nb)
        end
    end
    return C
end

"The basis as a dense matrix (T × T; tests only)."
function path_matrix(H::PathHaar)
    U = zeros(H.T, H.T)
    U[:, 1] .= 1 / sqrt(H.T)
    for j in 2:H.T
        a, h, b = H.a[j], H.h[j], H.b[j]
        na, nb = h - a + 1, b - h
        nrm = sqrt(1 / na + 1 / nb)
        U[a:h, j] .= 1 / na / nrm
        U[h+1:b, j] .= -1 / nb / nrm
    end
    return U
end

# ---------------------------------------------------------------------------------------------
# autocovariance by FFT (radix 2, no package)
# ---------------------------------------------------------------------------------------------

"In-place iterative radix-2 FFT of a complex vector of length 2^m (sign −1: forward)."
function fft2!(x::Vector{ComplexF64}, sign::Int=-1)
    n = length(x)
    ispow2(n) || error("fft2!: length $n is not a power of 2")
    j = 1
    for i in 1:n-1                                     # bit reversal
        i < j && ((x[i], x[j]) = (x[j], x[i]))
        k = n >> 1
        while k >= 1 && j > k
            j -= k
            k >>= 1
        end
        j += k
    end
    len = 2
    while len <= n
        w = cis(sign * 2π / len)
        for s in 1:len:n
            wk = complex(1.0)
            for k in 0:(len>>1)-1
                u = x[s+k]
                v = x[s+k+(len>>1)] * wk
                x[s+k] = u + v
                x[s+k+(len>>1)] = u - v
                wk *= w
            end
        end
        len <<= 1
    end
    return x
end

"Raw lagged sums Σ_i y_i y_{i+t}, t = 0…n−1, of one series (FFT, zero padded)."
function lagsums(y::AbstractVector{<:Real})
    n = length(y)
    m = nextpow(2, 2n)
    z = zeros(ComplexF64, m)
    z[1:n] .= y
    fft2!(z, -1)
    z .= abs2.(z)
    fft2!(z, 1)
    return real.(z[1:n]) ./ m
end

"""
Autocorrelation ρ(t), t = 0…n−1, of the chains (rows of X, C × n) pooled around their common mean,
and the pooled variance γ(0). γ(t) = Σ_c Σ_i y_{c,i} y_{c,i+t} / (C (n − t)).
"""
function pooled_acf(X::AbstractMatrix)
    C, n = size(X)
    μ = mean(X)
    acc = zeros(n)
    for c in 1:C
        acc .+= lagsums(X[c, :] .- μ)
    end
    γ = acc ./ (C .* (n .- (0:n-1)))
    γ[1] <= 0 && return fill(NaN, n), 0.0
    return γ ./ γ[1], γ[1]
end

"""
    tau_int(ρ; c=5) -> (τ, M, closed)

Sokal's integrated autocorrelation time with the automatic window: the smallest M with
M ≥ c τ(M), τ(M) = 1 + 2 Σ_{t=1}^{M} ρ(t), searched up to n/3 lags; `closed = false` (and τ the
value at n/3) when no such M exists there.
"""
function tau_int(ρ::AbstractVector; c::Real=5)
    n = length(ρ)
    isnan(ρ[1]) && return (NaN, 0, false)
    τ = 1.0
    Mmax = max(1, n ÷ 3)
    for M in 1:Mmax
        τ += 2ρ[M+1]
        M >= c * τ && return (τ, M, true)
    end
    return (τ, Mmax, false)
end

# ---------------------------------------------------------------------------------------------
# meeting of the two starts
# ---------------------------------------------------------------------------------------------

"""
    meeting(X; frac=0.9, minblock=5, nblocks=100, tail=0.1, rtol=1e-9) -> (record, met)

X: C × n, chains 1…C/2 from start A, the rest from start B. Blocks of W = max(minblock, ⌈n/nblocks⌉)
records; in block b the means m_A, m_B of the two starts' values and the within-start spread
s = √((v_A + v_B)/2) (variances of each start's values in the block around its block mean); the
block agrees when |m_A − m_B| ≤ s (or, with s = 0, when the difference is below rtol of the
scale). The meeting block is the first agreeing block from which ≥ `frac` of the blocks agree;
returns the first record of that block, and met = false (record n + 1) when no such block exists
or its tail covers fewer than `tail` × n records.
"""
function meeting(X::AbstractMatrix; frac=0.9, minblock::Int=5, nblocks::Int=100, tail=0.1, rtol=1e-9)
    C, n = size(X)
    hA = C ÷ 2
    W = max(minblock, cld(n, nblocks))
    nb = n ÷ W
    nb < 1 && return (n + 1, false)
    agree = falses(nb)
    scale = maximum(abs, X; init=0.0)
    for b in 1:nb
        r = (b-1)*W+1:b*W
        A, B = vec(X[1:hA, r]), vec(X[hA+1:C, r])
        mA, mB = mean(A), mean(B)
        s = sqrt((var(A; corrected=false) + var(B; corrected=false)) / 2)
        agree[b] = s > 0 ? abs(mA - mB) <= s : abs(mA - mB) <= rtol * max(scale, 1e-300)
    end
    good = cumsum(reverse(agree))                      # agreeing blocks from b to the end: good[nb − b + 1]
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
# per-series statistics
# ---------------------------------------------------------------------------------------------

"""
    series_stats(X; lag=1, resolve=50, zdrift=3) -> NamedTuple

Statistics of one observable (X: chains × records, record i taken after sweep i·lag): the meeting
sweep (−1: not met), the analysis segment (records after max(meeting, n/10); the second half when not met),
τ_int in sweeps, closed window, 1 − ρ(1 record), the pooled sd, the drift of the segment and its
z-score, and the flags:

* `drifting`: the segment is not stationary. d = (mean of the last third − mean of the first third)
  of the segment, all chains pooled; its standard error from the estimated τ (in records),
  SE = σ √(2 τ / (C m/3)) = σ √(6τ/(C m)) (two thirds of m/3 records of C chains, each with
  C m/(3τ) effective samples, taken as independent), σ² the pooled variance; drifting when
  |d| > `zdrift` SE. This catches what the meeting rule cannot: chains whose starts are equal in a
  coordinate meet at once, and then drift together through the transient of the common base;
* `unresolved` = not met, or window not closed, or the segment shorter than `resolve` τ, or drifting.
`drift` is d/σ (in units of the sd), `zdrift` d/SE.
"""
function series_stats(X::AbstractMatrix; lag::Int=1, resolve::Real=50, zdrift::Real=3)
    C, n = size(X)
    mrec, met = meeting(X)
    s0 = met ? max(mrec, n ÷ 10 + 1) : n ÷ 2 + 1
    Y = X[:, s0:n]
    m = size(Y, 2)
    if m < 4
        return (; meet_sweep=met ? mrec * lag : -1, met, tau=NaN, closed=false, rho1=NaN, sd=NaN, drift=NaN, zdrift=NaN,
                drifting=false, unresolved=true, nseg=m)
    end
    ρ, γ0 = pooled_acf(Y)
    τ, _, closed = tau_int(ρ)
    third = max(1, m ÷ 3)
    d = mean(Y[:, end-third+1:end]) - mean(Y[:, 1:third])
    σ = sqrt(max(γ0, 0.0))
    se = σ * sqrt(6 * max(τ, 1.0) / (C * m))
    z = se > 0 ? d / se : (d == 0 ? 0.0 : Inf)
    drifting = abs(z) > zdrift
    unres = !met || !closed || !(m >= resolve * τ) || drifting
    return (; meet_sweep=met ? mrec * lag : -1, met, tau=τ * lag, closed, rho1=isnan(ρ[1]) ? NaN : 1 - ρ[min(2, m)],
            sd=σ, drift=σ > 0 ? d / σ : 0.0, zdrift=z, drifting, unresolved=unres, nseg=m)
end

# ---------------------------------------------------------------------------------------------
# gap between the two starts over the run (relaxation of the unmet coordinates)
# ---------------------------------------------------------------------------------------------

"Least-squares slope of y on x with its standard error (NaN with fewer than 3 points)."
function lin_fit(x::AbstractVector, y::AbstractVector)
    n = length(x)
    n < 2 && return (slope=NaN, se=NaN)
    mx, my = mean(x), mean(y)
    sxx = sum(abs2, x .- mx)
    sxx > 0 || return (slope=NaN, se=NaN)
    b = sum((x .- mx) .* (y .- my)) / sxx
    n < 3 && return (slope=b, se=NaN)
    res = y .- (my .+ b .* (x .- mx))
    return (slope=b, se=sqrt(sum(abs2, res) / (n - 2) / sxx))
end

"""
    gap_blocks(X, sweeps; nb=10) -> NamedTuple

The gap between the two starts of one observable over the run. X: C × n (chains 1…C/2 from start A,
the rest from start B), record i taken after sweep `sweeps[i]`. The records are cut into `nb` equal
blocks (block b the records ⌊(b−1)n/nb⌋+1 … ⌊bn/nb⌋); per block the gap |m_A − m_B| of the two
starts' means, the within-start spread s = √((v_A + v_B)/2) (as `meeting`) and their ratio
(0 for gap = s = 0, Inf for s = 0 < gap), and the block-centre sweep (the mean sweep of the block).

`efold`: the e-folding of the gap in sweeps, −1/slope of the least-squares fit of log gap on the
block-centre sweep over the blocks after the first (the first holds the start's own transient);
NaN ("no decay") when the gap is at noise level in the first fitted block (gap/s < 1), when a
fitted gap is 0, or when the slope is not negative at two standard errors (slope + 2 se ≥ 0: a
constant offset, or a gap that does not decay over the run). `last_first` = gap of the last block /
gap of the first.
"""
function gap_blocks(X::AbstractMatrix, sweeps::AbstractVector; nb::Int=10)
    C, n = size(X)
    hA = C ÷ 2
    n >= nb || return (gap=fill(NaN, nb), sd=fill(NaN, nb), ratio=fill(NaN, nb), centre=fill(NaN, nb), efold=NaN,
                        slope=NaN, se=NaN, last_first=NaN)
    gap, sd, ratio, centre = zeros(nb), zeros(nb), zeros(nb), zeros(nb)
    for b in 1:nb
        r = (b-1)*n÷nb+1:b*n÷nb
        A, B = vec(X[1:hA, r]), vec(X[hA+1:C, r])
        gap[b] = abs(mean(A) - mean(B))
        sd[b] = sqrt((var(A; corrected=false) + var(B; corrected=false)) / 2)
        ratio[b] = sd[b] > 0 ? gap[b] / sd[b] : (gap[b] == 0 ? 0.0 : Inf)
        centre[b] = mean(Float64.(sweeps[r]))
    end
    fit = nb >= 3 && all(>(0), gap[2:nb]) ? lin_fit(centre[2:nb], log.(gap[2:nb])) : (slope=NaN, se=NaN)
    decays = nb >= 3 && ratio[2] >= 1 && isfinite(fit.slope) && isfinite(fit.se) && fit.slope + 2fit.se < 0
    return (; gap, sd, ratio, centre, efold=decays ? -1 / fit.slope : NaN, slope=fit.slope, se=fit.se,
            last_first=gap[1] > 0 ? gap[nb] / gap[1] : NaN)
end

"""
    gap_summary(Xs; sweeps, nb=10) -> NamedTuple
    gap_summary(gs, met; nb=10) -> NamedTuple

The gap statistics of a group of coefficients (`Xs`: the C × n series of a scale class's tier-B
subsample, or one scalar; or their `gap_blocks` results `gs` and meeting flags `met`): per
coefficient `gap_blocks` and the meeting rule (`meeting`, as `series_stats`); the unmet coefficients
are those whose starts have not met. Per block the median and the maximum of gap/s over the unmet
coefficients (`over = "unmet"`; over all of them when every one has met, `over = "all"`), the
median over the unmet coefficients of gap(last block)/gap(first block), and of the finite
e-foldings (`efold_med`, NaN when none; `n_efold` the number of unmet coefficients with a finite
e-folding).
"""
function gap_summary(Xs::AbstractVector; sweeps::AbstractVector, nb::Int=10)
    return gap_summary([gap_blocks(X, sweeps; nb=nb) for X in Xs], [meeting(X)[2] for X in Xs]; nb=nb)
end

function gap_summary(gs::AbstractVector, met::AbstractVector{Bool}; nb::Int=10)
    U = findall(!, met)
    sel = isempty(U) ? eachindex(gs) : U
    rmed = isempty(sel) ? fill(NaN, nb) : [median([gs[i].ratio[b] for i in sel]) for b in 1:nb]
    rmax = isempty(sel) ? fill(NaN, nb) : [maximum([gs[i].ratio[b] for i in sel]) for b in 1:nb]
    lf = filter(isfinite, [gs[i].last_first for i in U])
    ef = filter(isfinite, [gs[i].efold for i in U])
    return (; n=length(gs), n_notmet=length(U), over=isempty(U) ? "all" : "unmet", rmed, rmax,
            last_first=isempty(lf) ? NaN : median(lf), efold_med=isempty(ef) ? NaN : median(ef), n_efold=length(ef),
            centre=isempty(gs) ? fill(NaN, nb) : gs[1].centre, per=gs, met)
end

"Space kind of a level label: net, country (c0, c1, …) or node (n0, …)."
space_kind(l::AbstractString) = l == "net" ? "net" : startswith(l, "c") ? "country" : "node"

"""
    write_gaps(R, path; nb=10, seasonal=2) -> Dict

`summary_gaps.csv` of a record R (`read_record`; needs meta, bsweep, coefB, sweep, scalars), with
`gap_summary`'s columns (coefficients, number not met, over which the block statistics run, the
median gap(last)/gap(first) and e-folding in sweeps over the unmet coefficients with the number of
finite e-foldings, per block b the median `rmed_b` and maximum `rmax_b` of gap/s):
* `kind = class`: one row per scale class (field, time depth, space level; its tier-B subsample);
* `kind = pooled`: per field and space kind (`slevel` = net, country: the levels c*, node: n*) the
  coefficients of the seasonal classes (time depths −1 … `seasonal`, `tdepth` = "-1..2") pooled;
* `kind = scalar`: one row per global scalar (every tier-A record).
Returns the block-centre sweeps of the two tiers (for summary_opmix.toml).
"""
function write_gaps(R, path::AbstractString; nb::Int=10, seasonal::Int=2)
    m = R.meta
    hdr = ["kind", "field", "tdepth", "block_hours", "slevel", "ncoef", "n_notmet", "over", "last_first", "efold_med", "n_efold"]
    append!(hdr, ["rmed_$b" for b in 1:nb]); append!(hdr, ["rmax_$b" for b in 1:nb])
    rows = [join(hdr, ",")]
    row(kind, f, td, bh, sl, g) = join(Any[kind, f, td, bh, sl, g.n, g.n_notmet, g.over, fmtg(g.last_first), fmtg(g.efold_med), g.n_efold,
                                           fmtg.(g.rmed)..., fmtg.(g.rmax)...], ",")
    cB = fill(NaN, nb)
    if R.coefB !== nothing && length(R.bsweep) >= nb
        fields = m["fields"]
        pool = Dict{Tuple{String,String},Tuple{Vector{Any},Vector{Bool}}}()
        for j in eachindex(m["class_field"])
            Xs = [Float64.(R.coefB[m["class_offB"][j]+i, :, :]) for i in 1:m["class_nB"][j]]
            isempty(Xs) && continue
            g = gap_summary(Xs; sweeps=R.bsweep, nb=nb)
            cB = g.centre
            f, sl = fields[m["class_field"][j]], m["class_slevel"][j]
            push!(rows, row("class", f, m["class_tdepth"][j], fmtg(m["class_hours"][j]), sl, g))
            if m["class_tdepth"][j] <= seasonal
                gs, mt = get!(pool, (f, space_kind(sl)), (Any[], Bool[]))
                append!(gs, g.per); append!(mt, g.met)
            end
        end
        for f in fields, k in ("net", "country", "node")
            haskey(pool, (f, k)) || continue
            push!(rows, row("pooled", f, "-1..$seasonal", "", k, gap_summary(pool[(f, k)]...; nb=nb)))
        end
    end
    cA = fill(NaN, nb)
    if R.scalars !== nothing && length(R.sweep) >= nb
        for (i, nm) in enumerate(m["scalar_names"])
            g = gap_summary([Float64.(R.scalars[i, :, :])]; sweeps=R.sweep, nb=nb)
            cA = g.centre
            push!(rows, row("scalar", nm, "", "", "", g))
        end
    end
    open(io -> foreach(r -> println(io, r), rows), path, "w")
    return Dict{String,Any}("blocks" => nb, "block_sweeps_tierB" => cB, "block_sweeps_tierA" => cA)
end

"Least-squares slope of log y on log x with its standard error (NaN with fewer than 3 points)."
function loglog_fit(x::AbstractVector, y::AbstractVector)
    ok = [i for i in eachindex(x) if x[i] > 0 && y[i] > 0 && isfinite(y[i])]
    length(ok) < 2 && return (slope=NaN, se=NaN, n=length(ok))
    lx, ly = log.(x[ok]), log.(y[ok])
    mx, my = mean(lx), mean(ly)
    sxx = sum(abs2, lx .- mx)
    b = sum((lx .- mx) .* (ly .- my)) / sxx
    length(ok) < 3 && return (slope=b, se=NaN, n=length(ok))
    res = ly .- (my .+ b .* (lx .- mx))
    se = sqrt(sum(abs2, res) / (length(ok) - 2) / sxx)
    return (slope=b, se=se, n=length(ok))
end

# ---------------------------------------------------------------------------------------------
# records of a run (device/scripts/opmix_device.jl): meta.h5 and the segments seg_*.h5
# ---------------------------------------------------------------------------------------------

"Segment files of a record directory, in order."
segfiles(dir::AbstractString) = sort(filter(f -> startswith(f, "seg_") && endswith(f, ".h5"), readdir(dir)))

"""
    read_record(dir; parts) -> NamedTuple

The record of one run: `meta` (Dict of the meta.h5 datasets and attributes), and the concatenated
segments: `sweep` (tier A record sweeps), `scalars` (nscal, C, nA), `power` (ncls, C, nA), `coefA`
(nA_coef, C, nA), `bsweep`, `coefB` (nB_coef, C, nB), `dt` (device seconds per call), `ns` (sweeps per call), `score` (nS, C, nA; the per-unit
score coefficients in drift units, `nothing` for a record made before they were recorded: its meta then has no `score_*`).
`parts` (default: all) selects the datasets read; the others come back empty (`nothing` for the
arrays). The tier-A coefficients and powers are most of a long record (over 1 GB at 40 000 sweeps).
"""
function read_record(dir::AbstractString; parts=("sweep", "scalars", "power", "coefA", "bsweep", "coefB", "dt", "ns", "score"))
    meta = Dict{String,Any}()
    SL_HDF5.h5open(joinpath(dir, "meta.h5"), "r") do f
        for k in keys(f)
            meta[k] = read(f[k])
        end
        for (k, v) in SL_HDF5.attrs(f)
            meta[k] = v
        end
    end
    sel = parts
    parts = Dict{String,Vector{Any}}(k => Any[] for k in ("sweep", "scalars", "power", "coefA", "bsweep", "coefB", "dt", "ns", "score"))
    for s in segfiles(dir)
        SL_HDF5.h5open(joinpath(dir, s), "r") do f
            for k in keys(parts)
                k in sel && haskey(f, k) && push!(parts[k], read(f[k]))
            end
        end
    end
    cat3(v, d) = isempty(v) ? nothing : cat(v...; dims=d)
    return (; meta, sweep=something(cat3(parts["sweep"], 1), Int[]), scalars=cat3(parts["scalars"], 3), power=cat3(parts["power"], 3),
            coefA=cat3(parts["coefA"], 3), bsweep=something(cat3(parts["bsweep"], 1), Int[]), coefB=cat3(parts["coefB"], 3),
            dt=something(cat3(parts["dt"], 1), Float64[]), ns=something(cat3(parts["ns"], 1), Int[]),
            score=cat3(parts["score"], 3))
end

fmtg(x) = isnan(x) ? "NaN" : isinf(x) ? "Inf" : @sprintf("%.4g", x)

# ---------------------------------------------------------------------------------------------
# the per-unit capacity scores (summary_scores.csv): the criterion in drift units
# ---------------------------------------------------------------------------------------------

"Probe tolerance of the lag probe's gap, in drift units (docs/system/sampler.md §11.4): D̃ < 2, |gap| < 0.1."
const SCORE_TOL = 0.1

"""
    score_coef_stats(X, lag; tol=SCORE_TOL) -> NamedTuple

One score coefficient (X: C × n records in drift units, chains 1…C/2 from start A). The meeting rule and the analysis segment
as `series_stats` (records after max(meeting, n/10), the second half when not met); in the segment the starts' means `mA`,
`mB` and D = mA − mB (drift units); its standard error se = σ √(2 τ / (C/2 · m)): σ and τ (in records) of the pooled
within-chain series (each chain around its own mean: the autocorrelation of the sampling noise, not of a gap between
the starts), m records, C/2 chains per start; z = D/se (Inf for se = 0 < |D|); `below_tol` = |D| < `tol`, `below_3se` =
|z| < 3.
"""
function score_coef_stats(X::AbstractMatrix, lag::Int; tol::Real=SCORE_TOL)
    C, n = size(X)
    hA = C ÷ 2
    st = series_stats(X; lag=lag)
    s0 = st.met ? max(st.meet_sweep ÷ lag, n ÷ 10 + 1) : n ÷ 2 + 1
    s0 = min(s0, n - 3)
    Y = X[:, s0:n]
    m = size(Y, 2)
    mA, mB = mean(Y[1:hA, :]), mean(Y[hA+1:C, :])
    D = mA - mB
    Yd = Y .- mean(Y; dims=2)
    ρ, γ0 = pooled_acf(Yd)
    τ = isnan(ρ[1]) ? 1.0 : max(tau_int(ρ)[1], 1.0)
    σ = sqrt(max(γ0, 0.0))
    se = σ * sqrt(2τ / (hA * m))
    z = se > 0 ? D / se : (D == 0 ? 0.0 : Inf)
    return (; met=st.met, meet_sweep=st.meet_sweep, tau=st.tau, tau_noise=τ * lag, mA, mB, D, se, z, nseg=m,
            below_tol=abs(D) < tol, below_3se=abs(z) < 3)
end

"""
    write_scores(R, path; nb=10, tol=SCORE_TOL) -> Dict

`summary_scores.csv` of a record R (`read_record`; needs `score` and the `score_*` meta; nothing is written for a record
without them, which returns `nothing`): per k field and space level of its Haar basis (net, country c*, node n*) and per
coefficient of the net and country levels. Columns: `kind` (`class`, or `coef` with `coef` the index in the field's basis),
`field`, `level`, `coef`, `nodes` (support nodes of the coefficient; the class median), `ncoef`, `n_notmet` (the meeting
rule), `meet_max` (latest meeting sweep of the met ones), `tau_max` (sweeps, of the series), `mean_A`, `mean_B`, `D`, `se`,
`z` of the coefficient with the largest |D| (drift units: the difference of the Langevin drift between the two starts in
units of the capex force), `max_absD`, `max_z` over the class, `below_tol` (max |D| < `tol`: the probe's gap tolerance),
`below_3se` (max |z| < 3), `tol_sweep` (the centre of the first of `nb` blocks of the run from which the starts' gap of every
coefficient of the class stays below `tol` in all later blocks; −1 never), `gapmax_b` (b = 1 … `nb`: the largest block gap of
the class, drift units), and `gap_summary`'s columns (`over`, `last_first`, `efold_med`, `n_efold`, `rmed_b`, `rmax_b`: the
gap over the within-start spread, as summary_gaps.csv).
"""
function write_scores(R, path::AbstractString; nb::Int=10, tol::Real=SCORE_TOL)
    m = R.meta
    (R.score !== nothing && haskey(m, "score_field") && length(R.sweep) >= nb) || return nothing
    knames, fld, lev, szs = m["score_knames"], m["score_field"], m["score_level"], m["score_nodes"]
    n = size(R.score, 3)
    lag = length(R.sweep) >= 2 ? R.sweep[2] - R.sweep[1] : 1
    hdr = ["kind", "field", "level", "coef", "nodes", "ncoef", "n_notmet", "meet_max", "tau_max", "mean_A", "mean_B", "D", "se", "z", "max_absD", "max_z",
           "below_tol", "below_3se", "tol_sweep", "over", "last_first", "efold_med", "n_efold"]
    append!(hdr, ["gapmax_$b" for b in 1:nb]); append!(hdr, ["rmed_$b" for b in 1:nb]); append!(hdr, ["rmax_$b" for b in 1:nb])
    rows = [join(hdr, ",")]
    out = Dict{String,Any}()
    for fi in unique(fld), l in unique(lev[fld .== fi])
        js = findall(j -> fld[j] == fi && lev[j] == l, eachindex(fld))
        Xs = [Float64.(R.score[j, :, :]) for j in js]
        stats = [score_coef_stats(X, lag; tol) for X in Xs]
        gs = [gap_blocks(X, R.sweep; nb=nb) for X in Xs]
        g = gap_summary(gs, [s.met for s in stats]; nb=nb)
        gmax = [maximum(gi.gap[b] for gi in gs) for b in 1:nb]
        ok = [all(<(tol), gmax[b:nb]) for b in 1:nb]
        tolsw = (b = findfirst(ok)) === nothing ? -1 : round(Int, g.centre[b])
        i = argmax([abs(s.D) for s in stats])
        maxz = maximum(abs(s.z) for s in stats)
        metm = [s.meet_sweep for s in stats if s.met]
        fin = filter(isfinite, [s.tau for s in stats])
        common = (maximum(abs(s.D) for s in stats), maxz, maximum(abs(s.D) for s in stats) < tol, maxz < 3, tolsw)
        push!(rows, join(Any["class", knames[fi], l, "", fmtg(median(szs[js])), length(js), count(s -> !s.met, stats), isempty(metm) ? -1 : maximum(metm),
                             fmtg(isempty(fin) ? NaN : maximum(fin)), fmtg(stats[i].mA), fmtg(stats[i].mB), fmtg(stats[i].D), fmtg(stats[i].se), fmtg(stats[i].z),
                             fmtg(common[1]), fmtg(common[2]), common[3], common[4], common[5], g.over, fmtg(g.last_first), fmtg(g.efold_med), g.n_efold,
                             fmtg.(gmax)..., fmtg.(g.rmed)..., fmtg.(g.rmax)...], ","))
        out["$(knames[fi])/$l"] = Dict("max_absD" => common[1], "max_z" => common[2], "below_tol" => common[3], "below_3se" => common[4], "tol_sweep" => tolsw)
        if space_kind(l) != "node"                        # the few coarse coefficients one by one
            for (k, j) in enumerate(js)
                s, gi, X = stats[k], gs[k], Xs[k]
                okc = [all(<(tol), gi.gap[b:nb]) for b in 1:nb]
                tsw = (b = findfirst(okc)) === nothing ? -1 : round(Int, gi.centre[b])
                gk = gap_summary([gi], [s.met]; nb=nb)
                push!(rows, join(Any["coef", knames[fi], l, j - first(findall(jj -> fld[jj] == fi, eachindex(fld))) + 1, szs[j], 1, s.met ? 0 : 1, s.met ? s.meet_sweep : -1,
                                     fmtg(s.tau), fmtg(s.mA), fmtg(s.mB), fmtg(s.D), fmtg(s.se), fmtg(s.z), fmtg(abs(s.D)), fmtg(abs(s.z)), s.below_tol, s.below_3se, tsw,
                                     gk.over, fmtg(gk.last_first), fmtg(gk.efold_med), gk.n_efold, fmtg.(gi.gap)..., fmtg.(gk.rmed)..., fmtg.(gk.rmax)...], ","))
            end
        end
    end
    open(io -> foreach(r -> println(io, r), rows), path, "w")
    return out
end


"""
    analyze_run(dir; out=dir) -> Dict

Per-run analysis of the record in `dir` (its `opmix/` subdirectory or the directory itself):
writes `summary_scales.csv` (one row per field × time depth × space level: coefficients in the
class and in the subsample, per subsample coefficient the worst τ, its median, the number
unresolved (drifting included) and the number drifting, the smallest and median 1 − ρ₁, the latest meeting sweep and the number not met, the
median sd; the same statistics of the class power), `summary_scalars.csv` (the global scalars),
`summary_gaps.csv` (the gap between the two starts in 10 blocks of the run, per class and scalar:
`write_gaps`) and returns the summary Dict (written by the caller into summary_opmix.toml).
"""
function analyze_run(dir::AbstractString; out::AbstractString=dir)
    rdir = isfile(joinpath(dir, "meta.h5")) ? dir : joinpath(dir, "opmix")
    R = read_record(rdir)
    m = R.meta
    nA = length(R.sweep)
    lagA = nA >= 2 ? R.sweep[2] - R.sweep[1] : 1
    lagB = length(R.bsweep) >= 2 ? R.bsweep[2] - R.bsweep[1] : 1
    cls_field, cls_td, cls_sl = m["class_field"], m["class_tdepth"], m["class_slevel"]
    cls_n, cls_hours, cls_nodes = m["class_count"], m["class_hours"], m["class_nodes"]
    offA, nAc = m["class_offA"], m["class_nA"]
    offB, nBc = m["class_offB"], m["class_nB"]
    fields = m["fields"]
    rows = String[]
    push!(rows, join(["field", "tdepth", "block_hours", "slevel", "nodes", "ncoef", "nsub",
                      "tau_max", "tau_med", "n_unresolved", "n_drifting", "dec1_min", "dec1_med", "meet_max", "n_notmet", "sd_med",
                      "pow_tau", "pow_unresolved", "pow_drifting", "pow_dec1", "pow_meet", "tierA_tau_max", "tierA_unresolved"], ","))
    slow = Dict{String,Any}()
    for j in eachindex(cls_field)
        # tier B: the whole subsample, every lagB sweeps
        stB = [series_stats(Float64.(R.coefB[offB[j]+i, :, :]); lag=lagB) for i in 1:nBc[j]]
        # tier A: the first coefficients and the class power, every sweep (lagA)
        stA = [series_stats(Float64.(R.coefA[offA[j]+i, :, :]); lag=lagA) for i in 1:nAc[j]]
        sp = series_stats(Float64.(R.power[j, :, :]); lag=lagA)
        τs = [s.tau for s in stB]
        fin = filter(isfinite, τs)
        τmax = isempty(fin) ? NaN : maximum(fin)
        d1 = filter(isfinite, [s.rho1 for s in stA])
        meets = [s.meet_sweep for s in stB if s.met]
        τA = filter(isfinite, [s.tau for s in stA])
        push!(rows, join(Any[fields[cls_field[j]], cls_td[j], fmtg(cls_hours[j]), cls_sl[j], fmtg(cls_nodes[j]), cls_n[j], nBc[j],
                             fmtg(τmax), fmtg(isempty(fin) ? NaN : median(fin)), count(s -> s.unresolved, stB), count(s -> s.drifting, stB),
                             fmtg(isempty(d1) ? NaN : minimum(d1)), fmtg(isempty(d1) ? NaN : median(d1)),
                             isempty(meets) ? -1 : maximum(meets), count(s -> !s.met, stB),
                             fmtg(median([s.sd for s in stB])), fmtg(sp.tau), sp.unresolved, sp.drifting, fmtg(sp.rho1), sp.met ? sp.meet_sweep : -1,
                             fmtg(isempty(τA) ? NaN : maximum(τA)), count(s -> s.unresolved, stA)], ","))
        f = fields[cls_field[j]]
        cur = get(slow, f, nothing)
        if cur === nothing || (isfinite(τmax) && τmax > cur["tau_max"])
            slow[f] = Dict{String,Any}("tau_max" => isfinite(τmax) ? τmax : -1.0, "tdepth" => cls_td[j], "slevel" => cls_sl[j],
                                       "unresolved_in_field" => 0)
        end
        slow[f]["unresolved_in_field"] = get(slow[f], "unresolved_in_field", 0) + count(s -> s.unresolved, stB)
    end
    open(io -> foreach(r -> println(io, r), rows), joinpath(out, "summary_scales.csv"), "w")
    # global scalars
    snames = m["scalar_names"]
    srows = [join(["scalar", "tau", "unresolved", "drifting", "zdrift", "dec1", "meet_sweep", "sd", "drift", "mean_A_last", "mean_B_last"], ",")]
    sdict = Dict{String,Any}()
    for (i, nm) in enumerate(snames)
        X = Float64.(R.scalars[i, :, :])
        st = series_stats(X; lag=lagA)
        C = size(X, 1)
        tl = max(1, size(X, 2) ÷ 10)
        mA, mB = mean(X[1:C÷2, end-tl+1:end]), mean(X[C÷2+1:end, end-tl+1:end])
        push!(srows, join(Any[nm, fmtg(st.tau), st.unresolved, st.drifting, fmtg(st.zdrift), fmtg(st.rho1), st.met ? st.meet_sweep : -1, fmtg(st.sd), fmtg(st.drift),
                              fmtg(mA), fmtg(mB)], ","))
        sdict[nm] = Dict("tau" => st.tau, "unresolved" => st.unresolved, "drifting" => st.drifting, "meet_sweep" => st.met ? st.meet_sweep : -1, "sd" => st.sd)
    end
    open(io -> foreach(r -> println(io, r), srows), joinpath(out, "summary_scalars.csv"), "w")
    gaps = write_gaps(R, joinpath(out, "summary_gaps.csv"))
    scores = write_scores(R, joinpath(out, "summary_scores.csv"))       # nothing for a record without the score coefficients
    sweeps = nA == 0 ? 0 : R.sweep[end]
    devs = sum(R.dt; init=0.0) / max(1, sum(R.ns; init=0))
    return Dict{String,Any}("sweeps" => sweeps, "records_A" => nA, "records_B" => length(R.bsweep), "lag_A" => lagA, "lag_B" => lagB,
                            "device_s_per_sweep" => devs, "slowest_per_field" => slow, "scalars" => sdict, "gaps" => gaps, "scores" => scores === nothing ? Dict{String,Any}() : scores,
                            "T" => m["T"], "N" => m["N"], "dt_hours" => m["dt_hours"])
end
