# Autocorrelation times from lag differences with a pooled variance (move_ladder.md §13; campaigns H32 and H31).
# Needs only Statistics. A "series" is one chain of one run: a vector of one observable over its late sweeps.
#
# Sokal's window on one run centres the run on its own mean and misses slow parts, so its τ grows with the run length.
# Here every chain has one variance σ²_c, pooled over all runs that sample the same distribution, and
#   ρ(k) = 1 − mean((x(t+k) − x(t))²) / (2 σ²_c),     τ_K = 1 + 2 Σ_{k ≤ K} ρ̄(k)
# with ρ̄ the mean over the series of one line (arm). Neither needs the run's own mean.

"σ²_c per chain: every run X (chains, sweeps) of the pool, concatenated."
lag_var(pool) = [var(reduce(vcat, [X[c, :] for X in pool])) for c in 1:size(pool[1], 1)]

"ρ(1…K) of one series with variance v."
function lag_rho(x, v, K)
    n = length(x)
    return map(1:K) do k
        s = 0.0
        @inbounds @simd for t in 1:n-k
            s += abs2(x[t+k] - x[t])
        end
        1 - s / (n - k) / (2v)
    end
end

"""
Exponential tail a·exp(−k/τ_e) fitted to ρ̄ over k = K1 … K2 (K2: the last lag before ρ̄ first falls below `floor`), and
τ = τ_{K2} + 2 Σ_{k > K2} a·exp(−k/τ_e). nothing: the range is shorter than K1 lags or ρ̄ does not decay there.
"""
function tail_fit(ρ; K1=30, floor=0.05)
    j = findfirst(<(floor), ρ)
    K2 = j === nothing ? length(ρ) : j - 1
    K2 >= 2K1 || return nothing
    k = K1:K2
    y = log.(ρ[k])
    kc = k .- mean(k)
    slope = sum(kc .* y) / sum(abs2, kc)
    slope < 0 || return nothing
    q = exp(slope)
    last = exp(mean(y) + slope * (K2 - mean(k)))
    return (τ=1 + 2sum(@view ρ[1:K2]) + 2last * q / (1 - q), τe=-1 / slope, K2=K2)
end

"""
One line (arm) of runs X (chains, sweeps), with the pooled variances v. Returns at the short and the long window τ, its
standard error over the series (chains × replicates), ρ̄ at the window's end with its error, the replicates' own τ (chain
means) and the tail fit with a jackknife error over the series.
"""
function lag_line(runs, v; Ks=100, Kl=minimum(size(X, 2) for X in runs) ÷ 20)
    C = size(runs[1], 1)
    n = minimum(size(X, 2) for X in runs)
    n > 2Ks || return nothing
    Kl = max(Kl, Ks)
    ρ = [lag_rho(@view(X[c, :]), v[c], Kl) for X in runs for c in 1:C]
    m = length(ρ)
    se(z) = std(z) / sqrt(length(z))
    win(K) = (τs = [1 + 2sum(@view r[1:K]) for r in ρ];
              (K=K, τ=mean(τs), se=se(τs), ρ=mean(r[K] for r in ρ), ρse=se([r[K] for r in ρ]),
               reps=[mean(τs[(i-1)*C+1:i*C]) for i in eachindex(runs)]))
    ρbar = mean(ρ)
    fit = tail_fit(ρbar)
    if fit !== nothing
        jk = Float64[]
        for i in 1:m
            f = tail_fit((m .* ρbar .- ρ[i]) ./ (m - 1))
            f === nothing || push!(jk, f.τ)
        end
        fit = (; fit..., se=length(jk) == m ? sqrt((m - 1) / m * sum(abs2, jk .- mean(jk))) : NaN)
    end
    return (; n, short=win(Ks), long=win(Kl), fit, ρbar)
end

"""
The flags of one window: \"\" resolved; \"L\" lower bound (ρ̄ at the window's end is above 0.05 and above twice its error:
the sum has not ended); \"E\" not resolved (the standard error is above a quarter of τ).
"""
lag_flag(w) = (w.ρ > max(0.05, 2w.ρse) ? "L" : "") * (w.se > 0.25abs(w.τ) ? "E" : "")

"""
Has each line forgotten its start? xs: the late sweeps (chains, sweeps) of one line's runs; v: the pooled variances;
τ: the line's autocorrelation time; ref: the mean per chain that the runs should agree with (the mean over every run of the
group; in full sweeps the same number for every chain).
 spread  root mean square over runs and chains of (chain mean − ref) / sqrt(v τ / n): 1 for a line that has forgotten
 fifth   (mean of the last fifth − mean of the first fifth), averaged over runs and chains, over its error
Both errors come from τ: with τ a lower bound they are too small and the check is strict.
"""
function start_check(xs, v, τ, ref)
    C = size(xs[1], 1)
    z = [(mean(@view x[c, :]) - ref[c]) / sqrt(v[c] * max(τ, 1) / size(x, 2)) for x in xs for c in 1:C]
    d = Float64[]; e2 = Float64[]
    for x in xs, c in 1:C
        n = size(x, 2) ÷ 5
        push!(d, mean(@view x[c, end-n+1:end]) - mean(@view x[c, 1:n]))
        push!(e2, 2v[c] * max(τ, 1) / n)
    end
    return (spread=sqrt(mean(abs2, z)), fifth=mean(d) / sqrt(sum(e2)) * length(d))
end

"\"\" passed; \"S\" the chains' means spread more than twice their errors; \"D\" first and last fifth differ by more than 3 errors."
start_flag(s) = (s.spread > 2 ? "S" : "") * (abs(s.fifth) > 3 ? "D" : "")

"Change along the line fitted to x, in units of the standard deviation about the line."
function trend_sd(x)
    t = collect(1:length(x)) .- (length(x) + 1) / 2
    b = sum(t .* (x .- mean(x))) / sum(abs2, t)
    return b * length(x) / std(x .- mean(x) .- b .* t)
end
