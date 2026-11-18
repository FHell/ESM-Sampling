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
#     (records after max(meeting, n/10)).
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
    read_record(dir) -> NamedTuple

The record of one run: `meta` (Dict of the meta.h5 datasets and attributes), and the concatenated
segments: `sweep` (tier A record sweeps), `scalars` (nscal, C, nA), `power` (ncls, C, nA), `coefA`
(nA_coef, C, nA), `bsweep`, `coefB` (nB_coef, C, nB), `dt` (device seconds per call), `ns` (sweeps per call).
"""
function read_record(dir::AbstractString)
    meta = Dict{String,Any}()
    SL_HDF5.h5open(joinpath(dir, "meta.h5"), "r") do f
        for k in keys(f)
            meta[k] = read(f[k])
        end
        for (k, v) in SL_HDF5.attrs(f)
            meta[k] = v
        end
    end
    parts = Dict{String,Vector{Any}}(k => Any[] for k in ("sweep", "scalars", "power", "coefA", "bsweep", "coefB", "dt", "ns"))
    for s in segfiles(dir)
        SL_HDF5.h5open(joinpath(dir, s), "r") do f
            for k in keys(parts)
                haskey(f, k) && push!(parts[k], read(f[k]))
            end
        end
    end
    cat3(v, d) = isempty(v) ? nothing : cat(v...; dims=d)
    return (; meta, sweep=something(cat3(parts["sweep"], 1), Int[]), scalars=cat3(parts["scalars"], 3), power=cat3(parts["power"], 3),
            coefA=cat3(parts["coefA"], 3), bsweep=something(cat3(parts["bsweep"], 1), Int[]), coefB=cat3(parts["coefB"], 3),
            dt=something(cat3(parts["dt"], 1), Float64[]), ns=something(cat3(parts["ns"], 1), Int[]))
end

fmtg(x) = isnan(x) ? "NaN" : isinf(x) ? "Inf" : @sprintf("%.4g", x)

"""
    analyze_run(dir; out=dir) -> Dict

Per-run analysis of the record in `dir` (its `opmix/` subdirectory or the directory itself):
writes `summary_scales.csv` (one row per field × time depth × space level: coefficients in the
class and in the subsample, per subsample coefficient the worst τ, its median, the number
unresolved (drifting included) and the number drifting, the smallest and median 1 − ρ₁, the latest meeting sweep and the number not met, the
median sd; the same statistics of the class power), `summary_scalars.csv` (the global scalars) and
returns the summary Dict (written by the caller into summary_opmix.toml).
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
    sweeps = nA == 0 ? 0 : R.sweep[end]
    devs = sum(R.dt; init=0.0) / max(1, sum(R.ns; init=0))
    return Dict{String,Any}("sweeps" => sweeps, "records_A" => nA, "records_B" => length(R.bsweep), "lag_A" => lagA, "lag_B" => lagB,
                            "device_s_per_sweep" => devs, "slowest_per_field" => slow, "scalars" => sdict,
                            "T" => m["T"], "N" => m["N"], "dt_hours" => m["dt_hours"])
end
