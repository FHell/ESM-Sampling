# The start-pair mixing test (docs/system/data.md §8, "Start-pair test"; campaign H28): chains planted on
# both sides of a known slow coordinate (`replica_start_from`, two groups A and B), judged by the decay of
# the gap between the groups. Pure Julia (Statistics, Random): included by scripts/replicas/gap_relax.jl and
# test/test_gap_relax.jl.
#
# For one observable X (chains × records, records at steps t; chains of group A and of group B):
#   * the gap g(t) = mean_A X(t) − mean_B X(t) over the chains, its standard error from the chain spread
#     se(t) = √(var_A(t)/n_A + var_B(t)/n_B);
#   * the window: the records of the fit (production by default: the kernel is frozen there);
#   * g0: the mean gap over the first `nhead` records of the window (sign s = sign g0); g_end: the mean gap
#     over the last third of the window;
#   * the verdict: "met" when |g_end| < 2 s_pool, s_pool = √((v_A + v_B)/2), v_G the variance of all values
#     of group G over the last third (the within-group spread, chains and records pooled); else "not met";
#     the observable is `informative` only when the start gap is resolved, z0 = |g0|/s_pool ≥ 2 (a gap that
#     starts within the spread says nothing about its relaxation, whatever the verdict);
#   * the rate: a least-squares fit of log(s·g(t)) = a − λ t on the stretch above the noise, the records of
#     the window from its start up to (not including) the first record with s·g(t) ≤ 2 se(t) (at least
#     `minfit` records; fewer: no fit); τ_fit = 1/λ (Inf for λ ≤ 0);
#   * the decay bound: τ_pt = Δt / ln(g0/g_end) (Δt between the centres of the head and of the last third;
#     Inf when s·g_end ≥ |g0|), and the lower bound τ_lb = Δt / ln(g0⁺/g_end⁻) with g0⁺ = |g0| + 2 sd and
#     g_end⁻ = s·g_end − 2 sd (sd from the bootstrap; Inf when g_end⁻ ≥ g0⁺; NaN, unresolved, when g_end⁻ ≤ 0);
#   * the error: a bootstrap over the chains within each group (chains drawn with replacement, A and B
#     separately; the window, the noise threshold 2 se(t) and the head fixed): sd and the 2.5/97.5 %
#     percentiles of λ, g0, g_end; τ's interval is 1/λ's (λ ≤ 0: Inf);
#   * per chain its position p = (m_end − m_B0)/(m_A0 − m_B0), m_end its mean over the last third, m_G0
#     group G's mean over the head (1: where A started, 0: where B started); a chain of A with p < 0.5 or
#     of B with p > 0.5 has crossed (`crossed`).
using Statistics, Random

"Gap between the group means per record and its standard error from the chain spread (a group of one chain: 0)."
function group_gap(X::AbstractMatrix, A::AbstractVector{<:Integer}, B::AbstractVector{<:Integer})
    ma = vec(mean(X[A, :]; dims=1)); mb = vec(mean(X[B, :]; dims=1))
    va = length(A) > 1 ? vec(var(X[A, :]; dims=1)) : zero(ma)
    vb = length(B) > 1 ? vec(var(X[B, :]; dims=1)) : zero(mb)
    return ma .- mb, sqrt.(va ./ length(A) .+ vb ./ length(B))
end

"""
    decay_rate(t, y, thr; minfit=3) -> (λ, n)

Least-squares slope of log y on t (λ = −slope) over the records from the first up to (not including)
the first with y ≤ thr; `n` the number of records fitted (λ = NaN when n < `minfit`).
"""
function decay_rate(t::AbstractVector, y::AbstractVector, thr::AbstractVector; minfit::Int=3)
    i1 = findfirst(i -> !(y[i] > thr[i]), eachindex(y))
    n = i1 === nothing ? length(y) : i1 - 1
    n < minfit && return (NaN, n)
    tt = t[1:n]; ly = log.(y[1:n])
    tm = mean(tt)
    sl = sum((tt .- tm) .* (ly .- mean(ly))) / sum(abs2, tt .- tm)
    return (-sl, n)
end

"The statistics of one gap series in the window (head `h`, last third `e`): g0, g_end, λ, n_fit."
function gap_stats(g, t, thr, h, e; minfit=3)
    g0 = mean(g[h]); s = g0 >= 0 ? 1.0 : -1.0
    λ, nf = decay_rate(t, s .* g, thr; minfit)
    return (; g0, gend=mean(g[e]), λ, nfit=nf, s)
end

inv_rate(λ) = isnan(λ) ? NaN : λ > 0 ? 1 / λ : Inf

"""
    gap_relax(X, A, B, t; win=1:size(X,2), nhead=0, nboot=2000, rng=MersenneTwister(1), minfit=3) -> NamedTuple

The start-pair statistics of one observable (header): X chains × records at the steps `t`, groups `A`,
`B` (chain indices), the fit window `win` (record indices; production by default of the caller),
`nhead` head records (0: max(3, ⌈n/20⌉) of the window's n). Returns g0, g_end, s_pool, z_end = |g_end|/s_pool,
`met`, λ and τ_fit with the bootstrap sd and percentiles, n_fit, τ_pt, τ_lb, Δt, the positions and
crossings of the chains, and g(t), se(t) over all records.
"""
function gap_relax(X::AbstractMatrix, A::AbstractVector{<:Integer}, B::AbstractVector{<:Integer}, t::AbstractVector;
                   win=1:size(X, 2), nhead::Int=0, nboot::Int=2000, rng=MersenneTwister(1), minfit::Int=3)
    win = collect(win)
    n = length(win)
    n >= 6 || error("gap_relax: the window has $n records, at least 6 needed")
    nh = nhead > 0 ? min(nhead, n ÷ 3) : max(3, cld(n, 20))
    h = 1:nh                                           # head, in window positions
    e = n - n ÷ 3 + 1:n                                # last third
    Xw = X[:, win]; tw = Float64.(t[win])
    g, se = group_gap(Xw, A, B)
    thr = 2 .* se
    st = gap_stats(g, tw, thr, h, e; minfit)
    s = st.s
    va = var(vec(Xw[A, e])); vb = var(vec(Xw[B, e]))
    spool = sqrt((va + vb) / 2)
    zend = spool > 0 ? abs(st.gend) / spool : (st.gend == 0 ? 0.0 : Inf)
    met = zend < 2
    z0 = spool > 0 ? abs(st.g0) / spool : Inf
    # bootstrap over chains within each group
    λb, g0b, geb = Float64[], Float64[], Float64[]
    for _ in 1:nboot
        Ab = A[rand(rng, 1:length(A), length(A))]; Bb = B[rand(rng, 1:length(B), length(B))]
        gb, _ = group_gap(Xw, Ab, Bb)
        g0 = mean(gb[h])
        λ, _ = decay_rate(tw, s .* gb, thr; minfit)
        push!(λb, λ); push!(g0b, g0); push!(geb, mean(gb[e]))
    end
    fin(v) = filter(!isnan, v)
    sdv(v) = length(fin(v)) > 1 ? std(fin(v)) : NaN
    pct(v, p) = isempty(fin(v)) ? NaN : quantile(fin(v), p)
    λsd, λlo, λhi = sdv(λb), pct(λb, 0.025), pct(λb, 0.975)
    g0sd, gesd = sdv(g0b), sdv(geb)
    Δt = mean(tw[e]) - mean(tw[h])
    a0, ae = abs(st.g0), s * st.gend
    τpt = ae >= a0 ? Inf : ae <= 0 ? 0.0 : Δt / log(a0 / ae)
    g0p, gem = a0 + 2 * g0sd, ae - 2 * gesd
    τlb = gem <= 0 ? NaN : gem >= g0p ? Inf : Δt / log(g0p / gem)
    # positions of the chains
    mA0, mB0 = mean(Xw[A, h]), mean(Xw[B, h])
    pos = [(mean(Xw[c, e]) - mB0) / (mA0 - mB0) for c in 1:size(X, 1)]
    crossed = [c for c in vcat(A, B) if (c in A && pos[c] < 0.5) || (c in B && pos[c] > 0.5)]
    gall, seall = group_gap(X, A, B)
    return (; g0=st.g0, gend=st.gend, spool, zend, met, z0, informative=z0 >= 2, λ=st.λ, λsd, λlo, λhi, τfit=inv_rate(st.λ), τlo=inv_rate(λhi), τhi=inv_rate(λlo),
            nfit=st.nfit, τpt, τlb, Δt, g0sd, gesd, pos, crossed, nhead=nh, nwin=n, g=gall, se=seall)
end
