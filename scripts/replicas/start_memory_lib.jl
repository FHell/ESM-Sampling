# Memory of the planted start, pooled over many coarse contrasts (docs/system/data.md §8, "Start-memory
# estimator"; campaign H30). Pure Julia (Statistics, LinearAlgebra): included by scripts/replicas/start_memory.jl
# and test/test_start_memory.jl.
#
# Data: chains c, each planted from one of S sources (states); coefficients j; records at steps t (the planted
# state is t = 0 and is not a record). `X[c]` is coefficients × records, `a0` coefficients × S the planted values.
#
#   ã_js = (a0_js − mean_s a0_js) / scale_j,     scale_j: the sd of coefficient j over all chains and the
#                                                records of the last third (between-chain spread included)
#   A(t) = Σ_j Σ_s ã_js x̄_sj(t)/scale_j / Σ_js ã_js²,      x̄_sj the mean over the chains of source s
#
# the regression of the state at step t on the source's planted value: A(0) = 1, A = 0 when the start is
# forgotten. The ã are centred over the sources, so whatever all chains share drops out; the planted values
# come from the source snapshot, not from the runs' records, so no noise of a run is in both factors. A is
# linear in the chains: A(t) = Σ_s mean_{c of s} z_c(t), z_c(t) = Σ_j ã_{j s(c)} x_cj(t)/scale_j / Σ ã².
#
#   * the reference: the memory left after the first steps, A_ref = mean of A over the records with t ≤ `ref`
#     (100 steps), at their mean step t0; B(t) = A(t)/A_ref for the later records, B(t0) = 1. The loss in the
#     first steps (a new chain's large first Langevin steps, fast coordinates of the planted state) is left out
#     of the time. `ref` = 0: from the planted state, t0 = 0, B = A;
#   * the statistic: the mean memory Ā = (1/H) ∫_{t0}^T B dt (trapezoid), H = T − t0;
#   * τ: the time of the single exponential with the same Ā over H, (τ/H)(1 − e^{−H/τ}) = Ā (Ā ≥ 1: Inf;
#     Ā ≤ 0: 0). For a mixture of modes it is a mean relaxation time over the horizon, not the slowest
#     mode's; no mode or weight is chosen;
#   * errors: delete-one-chain jackknife stratified by source (df = chains − sources; at least 2 chains of
#     every source), of Ā; the interval of τ is τ at the ends of Ā ± t_df se (monotone);
#   * comparison with a baseline, for a ratio F of all relaxation times (no form of the decay assumed): if the
#     rung's times are F times the baseline's, B_rung(t0 + s) = B_base(t0 + s/F), and so the rung's mean memory
#     over a horizon h_r equals the baseline's over h_r/F. Tested with h_r = H min(F, 1), h_b = H min(1/F, 1)
#     (H the common horizon, so neither side needs more than H): D = Ā_rung(h_r) − Ā_base(h_b), both errors by
#     the jackknife, Welch degrees of freedom, one-sided; t > 0: the rung relaxes slower than F times the baseline.
#     With ref > 0 both times are counted from t0, so for a mixture of modes the equality holds up to a shift of
#     t0 (1 − 1/F) ≤ t0 (below 0.01 in Ā); for one exponential it is exact.
using Statistics, LinearAlgebra

"Sd of every coefficient over all chains and the records of the last third."
function late_scale(X::Vector{<:AbstractMatrix})
    n = size(X[1], 2)
    r = n - n ÷ 3 + 1:n
    return [std(reduce(vcat, [x[j, r] for x in X])) for j in 1:size(X[1], 1)]
end

"""
    chain_terms(X, src, a0, scale) -> z

chains × records: each chain's term z_c(t) of A (header). Coefficients with scale 0 are left out.
"""
function chain_terms(X::Vector{<:AbstractMatrix}, src::AbstractVector{<:Integer}, a0::AbstractMatrix, scale::AbstractVector)
    keep = findall(>(0), scale)
    ã = (a0[keep, :] .- mean(a0[keep, :]; dims=2)) ./ scale[keep]
    D = sum(abs2, ã)
    D > 0 || error("start_memory: the sources do not differ in any coefficient")
    w = ã ./ scale[keep] ./ D
    return reduce(vcat, [w[:, src[c]]' * X[c][keep, :] for c in eachindex(X)])
end

"A(t) from the chains' terms: the sum over sources of the mean over each source's chains."
memory_curve(z::AbstractMatrix, src::AbstractVector{<:Integer}) =
    reduce(+, [vec(mean(z[findall(==(s), src), :]; dims=1)) for s in unique(src)])

"""
    referenced(A, t, T; ref=0) -> (; t0, A0, tt, B)

The reference (header) and the memory relative to it: the records after `ref` up to the horizon `T`, their
steps `tt` from t0 and B = A/A0.
"""
function referenced(A::AbstractVector, t::AbstractVector, T::Real; ref::Real=0)
    n = searchsortedlast(t, T)
    n >= 1 && t[n] == T || error("start_memory: the horizon $T is not a record step")
    m = searchsortedlast(t, ref)
    m < n || error("start_memory: no records after the reference window of $ref steps")
    t0, A0 = m == 0 ? (0.0, 1.0) : (mean(view(t, 1:m)), mean(view(A, 1:m)))
    return (; t0=float(t0), A0, tt=t[m+1:n] .- t0, B=A[m+1:n] ./ A0)
end

"""
    memory_weights(t, T; ref=0, h=nothing) -> (; c, v, u, t0, h)

The mean memory over the horizon h (from the reference's t0; default: to T) as Ā = c + (v ⋅ A)/(u ⋅ A):
`u` the mean over the reference records (ref = 0: none, the denominator is 1), `v` the trapezoid weights of
the later records, from B(t0) = 1 (the constant `c`), B interpolated linearly at t0 + h.
"""
function memory_weights(t::AbstractVector, T::Real; ref::Real=0, h=nothing)
    n = searchsortedlast(t, T)
    n >= 1 && t[n] == T || error("start_memory: the horizon $T is not a record step")
    m = searchsortedlast(t, ref)
    m < n || error("start_memory: no records after the reference window of $ref steps")
    t0 = m == 0 ? 0.0 : float(mean(view(t, 1:m)))
    H = T - t0
    hh = h === nothing ? H : float(h)
    0 < hh <= H * (1 + 1e-12) || error("start_memory: horizon $hh outside (0, $H]")
    v = zeros(length(t)); u = zeros(length(t))
    u[1:m] .= 1 / max(m, 1)
    c, prev, iprev = 0.0, 0.0, 0                       # iprev = 0: the point (t0, 1)
    for i in m+1:n
        x = t[i] - t0
        d = min(x, hh) - prev
        f = x <= hh ? 1.0 : d / (x - prev)             # the part of the interval up to h
        # ∫ over [prev, prev + d] of the line from B_prev to B_i: d [(1 − f/2) B_prev + (f/2) B_i]
        wp, wi = d * (1 - f / 2) / hh, d * f / 2 / hh
        iprev == 0 ? (c += wp) : (v[iprev] += wp)
        v[i] += wi
        prev, iprev = x, i
        x >= hh && break
    end
    return (; c, v, u, t0, h=hh)
end

"Ā of the curve A by the weights; a reference memory ≤ 0.05 counts as forgotten (0)."
function weighted_memory(w, p::Real, q::Real)
    q_ = all(iszero, w.u) ? 1.0 : q
    return q_ > 0.05 ? w.c + p / q_ : 0.0
end

"Ā = (1/h) ∫ B dt from B(t0) = 1 (default h: to the horizon T)."
function mean_memory(A::AbstractVector, t::AbstractVector, T::Real=t[end]; ref::Real=0, h=nothing)
    w = memory_weights(t, T; ref, h)
    return weighted_memory(w, dot(w.v, A), dot(w.u, A))
end

"""
    memory_jackknife(z, src, t, T; ref=100, h=nothing) -> (; value, se, df)

Ā over h of the chains' terms with its jackknife error (`jackknife` of `mean_memory`, from per-chain sums).
"""
function memory_jackknife(z::AbstractMatrix, src::AbstractVector{<:Integer}, t::AbstractVector, T::Real; ref::Real=100, h=nothing)
    w = memory_weights(t, T; ref, h)
    y = hcat(z * w.v, z * w.u)                        # chains × (p, q)
    return jackknife((y, s) -> (m = memory_curve(y, s); weighted_memory(w, m[1], m[2])), y, src)
end

"g(τ) = (τ/T)(1 − e^{−T/τ}), the mean memory of exp(−t/τ) over a horizon T."
memory_of_tau(τ, T) = isinf(τ) ? 1.0 : τ <= 0 ? 0.0 : -(τ / T) * expm1(-T / τ)

"The inverse of `memory_of_tau` (Ā ≥ 1: Inf; Ā ≤ 0: 0; τ above 1e6 T is Inf)."
function tau_of_memory(Ā, T)
    Ā <= 0 && return 0.0
    Ā >= memory_of_tau(1e6 * T, T) && return Inf
    lo, hi = log(1e-9 * T), log(1e6 * T)
    for _ in 1:80
        m = (lo + hi) / 2
        memory_of_tau(exp(m), T) < Ā ? (lo = m) : (hi = m)
    end
    return exp((lo + hi) / 2)
end

"""
    jackknife(f, z, src) -> (; value, se, df)

`f(z, src)` with the delete-one-chain jackknife error, stratified by source.
"""
function jackknife(f, z::AbstractMatrix, src::AbstractVector{<:Integer})
    var_ = 0.0
    for s in unique(src)
        cs = findall(==(s), src)
        n = length(cs)
        n >= 2 || error("start_memory: a source with $n chain; the error needs 2 of every source")
        θ = map(cs) do c
            keep = setdiff(1:length(src), c)
            f(z[keep, :], src[keep])
        end
        var_ += (n - 1) / n * sum(abs2, θ .- mean(θ))
    end
    return (; value=f(z, src), se=sqrt(var_), df=length(src) - length(unique(src)))
end

"Student-t quantile (df ≥ 1, possibly fractional) by bisection of the integrated density."
function tquantile(p::Real, df::Real)
    0.5 <= p < 1 || error("tquantile: p in [0.5, 1)")
    # CDF(t) − 1/2 = ∫_0^t f; substitution t = √df tan θ: f dt = cos^{df−1}θ dθ / B
    I(θ, n=2000) = (h = θ / n; h / 3 * sum((i == 0 || i == n ? 1 : isodd(i) ? 4 : 2) * max(cos(i * h), 0.0)^(df - 1) for i in 0:n))
    total = I(π / 2)
    lo, hi = 0.0, π / 2
    for _ in 1:60
        m = (lo + hi) / 2
        I(m) / total < 2p - 1 ? (lo = m) : (hi = m)
    end
    return sqrt(df) * tan((lo + hi) / 2)
end

"""
    memory_stats(z, src, t; T=t[end], ref=100, level=0.95) -> NamedTuple

Ā with its jackknife error, τ with its two-sided interval, the late memory (mean B over the last third of
the records) with its error, the reference memory A0, the horizon H (field `T`), and A(t) with its error
per record.
"""
function memory_stats(z::AbstractMatrix, src::AbstractVector{<:Integer}, t::AbstractVector; T::Real=t[end], ref::Real=100, level=0.95)
    n = searchsortedlast(t, T)
    j = memory_jackknife(z, src, t, T; ref)
    q = tquantile(1 - (1 - level) / 2, j.df)
    A = memory_curve(z, src)[1:n]
    r = referenced(A, t, T; ref)
    H = T - r.t0
    late = jackknife(z, src) do y, s
        B = referenced(memory_curve(y, s), t, T; ref).B
        mean(B[end-length(B)÷3+1:end])
    end
    Ase = [jackknife((y, s) -> memory_curve(y, s)[1], view(z, :, i:i), src).se for i in 1:n]
    return (; Ā=j.value, se=j.se, df=j.df, T=float(H), A0=r.A0, τ=tau_of_memory(j.value, H),
            τlo=tau_of_memory(j.value - q * j.se, H), τhi=tau_of_memory(j.value + q * j.se, H), late=late.value,
            late_se=late.se, A, Ase)
end

"""
    stretch_test(r, b, F) -> (; D, se, df, t, h_r, h_b)

The hypothesis "the rung's relaxation times are F times the baseline's" (header). `r`, `b`: (; z, src, t, T,
ref), the chains' terms with their sources, record steps, horizon step and reference.
"""
function stretch_test(r, b, F::Real)
    F > 0 || error("start_memory: ratio $F")
    r.ref == b.ref || error("start_memory: references differ ($(r.ref), $(b.ref))")
    H = min(r.T - memory_weights(r.t, r.T; ref=r.ref).t0, b.T - memory_weights(b.t, b.T; ref=b.ref).t0)
    hr, hb = H * min(F, 1), H * min(1 / F, 1)
    jr = memory_jackknife(r.z, r.src, r.t, r.T; ref=r.ref, h=hr)
    jb = memory_jackknife(b.z, b.src, b.t, b.T; ref=b.ref, h=hb)
    v1, v2 = jr.se^2, jb.se^2
    D = jr.value - jb.value
    se = sqrt(v1 + v2)
    df = se > 0 ? se^4 / (v1^2 / jr.df + v2^2 / jb.df) : float(jr.df)
    return (; D, se, df, t=se > 0 ? D / se : sign(D) * Inf, h_r=hr, h_b=hb)
end

"""
    verdict(r, b, F_log, F_prop; level=0.95) -> (; word, above_log, below_prop, t_log, t_prop)

The verdict on the rung's times against the baseline's, from two one-sided stretch tests at `level`:
`above_log` (slower than F_log times: the logarithmic ratio rejected from above), `below_prop` (faster than
F_prop times: proportional scaling rejected). word: "grows" if above_log (whether or not below_prop), "flat"
if below_prop and not above_log, else "undecided".
"""
function verdict(r, b, F_log, F_prop; level=0.95)
    lo, hi = stretch_test(r, b, F_log), stretch_test(r, b, F_prop)
    above_log = lo.t > tquantile(level, max(lo.df, 1.0))
    below_prop = -hi.t > tquantile(level, max(hi.df, 1.0))
    word = above_log ? "grows" : below_prop ? "flat" : "undecided"
    return (; word, above_log, below_prop, t_log=lo.t, t_prop=hi.t)
end

# ---- alternative estimators (reported beside; not used by the verdict) ------------------------------

"Least-squares τ of A = e^{−t/τ} (through A(0) = 1) over the records given."
function tau_exp1(A, t)
    g = exp.(range(log(50), log(1e6); length=600))
    return g[argmin([sum(abs2, A .- exp.(-t ./ τ)) for τ in g])]
end

"Least-squares τ of A = C e^{−t/τ}, C free (for a window without the start)."
function tau_expfree(A, t)
    g = exp.(range(log(50), log(1e6); length=600))
    res = map(g) do τ
        e = exp.(-t ./ τ)
        C = dot(A, e) / dot(e, e)
        sum(abs2, A .- C .* e)
    end
    return g[argmin(res)]
end
