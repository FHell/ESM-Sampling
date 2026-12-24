# Relaxation of the capacity scores with a window long enough (theory/22 par. 22.12): the scores that barrier/scripts/scores_c.jl
# recorded for H45 (without pairs in time) and H48 (with), ample capacities; the correlations summed to 50 rounds, as reported
# there, and to at least 5 times the resulting time. Node prices apart, by whether the node has a pumped store or a reservoir.
#   . hpc/env.sh; esm_load_julia; julia --project=. -t 1 theory/scripts/score_window.jl SIZE     (SIZE = name of a file of campaigns/H35/data)
# Reads results/barrier/e54 (made by scores_c.jl, not versioned) and the problem files of H35 (campaigns/H35/data beside the repository). Changes nothing.
const ROOT = normpath(joinpath(@__DIR__, "..", "..")); include(joinpath(ROOT, "barrier/src/Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier; const C = joinpath(ROOT, "results/barrier/e54"); const D = joinpath(dirname(rstrip(ROOT, '/')), "campaigns/H35/data"); const L = 60      # lags of 10 rounds
size_ = ARGS[1]; d = deserialize("$D/$size_.jls"); R = BR.real_system(d; burn=false); gas = [g for g in R.units if d.ucar[g] == "gas"]; node = d.unode[gas]; ng = length(gas); ns = length(R.stores)
has(c) = Set(d.snode[q] for q in R.stores if d.scar[q] == c); big = union(has("PHS"), has("hydro")); near = [n in big for n in node]
"correlations at lags 1..L of row i, variance and mean pooled over the runs; runs: which ones"
function rho(V, i, runs)
    v = var(reduce(vcat, [@view V[r][i, :] for r in runs])); v > 0 || return nothing; o = zeros(L)
    for l in 1:L; s = 0.0; n = 0; for r in runs; y = @view V[r][i, :]; @inbounds @simd for t in 1:length(y)-l; s += abs2(y[t+l] - y[t]); end; n += length(y) - l; end; o[l] = 1 - s / n / 2v; end; return o
end
tauK(ρ, K) = 10 * max(1.0, 1 + 2sum(@view ρ[1:K]))
tauW(ρ) = (for K in 5:L; t = tauK(ρ, K); 10K >= 5t && return t; end; tauK(ρ, L))
for (lab, pat) in (("with", r"^ample_.*netG0\.85C4_"), ("without", r"^H45.*netG0\.85C4P0_"))
    fs = sort([f for f in readdir(C) if occursin(pat, f) && endswith(f, "_$size_.jls")]); V = [deserialize(joinpath(C, f))[:, 31:end] for f in fs]; sc = [i for i in 1:2ng+ns if any(v -> any(>(1e-9) ∘ abs, @view v[i, :]), V)]
    for runs in (collect(eachindex(V)), [1, 3], [2, 4])
        ρ = Dict(i => rho(V, i, runs) for i in sc); filter!(p -> p.second !== nothing, ρ); all_ = collect(keys(ρ)); pr = [i for i in all_ if ng < i <= 2ng]; f(q, I, g) = quantile([g(ρ[i]) for i in I], q)
        m(I) = (isempty(I) ? zeros(L) : mean(ρ[i] for i in I)); mp = m(pr); m1 = m([i for i in pr if near[i-ng]]); m2 = m([i for i in pr if !near[i-ng]]); w(r) = @sprintf("%5.1f %5.1f %5.1f %5.1f", tauK(r, 5), tauK(r, 10), tauK(r, 20), tauK(r, 40))
        @printf("%-9s %-7s runs %-12s all scores: q90 window 50 %5.1f, window 5 tau %5.1f, median %5.1f | node prices (mean correlation) windows 50 100 200 400: %s | with big store %s | without %s | corr at 50 100 200: %.2f %.2f %.2f\n",
            size_, lab, string(runs), f(.9, all_, r -> tauK(r, 5)), f(.9, all_, tauW), f(.5, all_, tauW), w(mp), w(m1), w(m2), mp[5], mp[10], mp[20])
    end
end
