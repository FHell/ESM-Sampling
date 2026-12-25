# theory/31 par. 31.9: crowding number of all limits of the year and the grid together, by time scale. Relative rooms y (limit of a step x step), cosines in time (orthonormal). In a band of frequencies the covariance between the limits of a step
# is taken as the same for every frequency and pooled over them (that is exact for a law that does not change over the year; else a mean over the year): few directions, many samples. Largest eigenvalue: direction from one run, judged on the other, and back.
# weights=1: level limits weighted by min(1, full power per step / mean room) (par. 31.11, Lemma 48).
# Sets: all limits; without the levels of reservoirs; without any levels; only levels.
#   julia --project=. -t 4 theory/scripts/check_crowding_bands.jl PROBLEM.jls STATES_A.f32 STATES_B.f32 [skip=1: every Nth state]      (40 nodes: 30 s; 256: 1 to 2 min)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(4)
function top(X; its=80); v = normalize!(randn(Float32, size(X, 1))); l = 0f0; for _ in 1:its; w = X * (X' * v); l = norm(w); v = w ./ l; end; return l / size(X, 2), v; end
function main(fp, files, skip, weights)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); kind = String.(R.sys.kind[1:ms])
    bands = [r for r in (0:2, 3:8, 9:26, 27:3:80, 81:12:364) if last(r) < T]; fr = reduce(vcat, collect.(bands)); C = Float32[sqrt((j == 0 ? 1 : 2) / T) * cos(pi * j * (t - 0.5) / T) for t in 1:T, j in fr]
    Ks = [filesize(f) ÷ 4n for f in files]; ks = [ceil(Int, 0.2K)+1:skip:K for K in Ks]; xm = zeros(n); v = Vector{Float32}(undef, n); each(g) = for (f, r) in zip(files, ks); open(f) do io; for k in r; seek(io, 4n * (k - 1)); read!(io, v); g(v); end; end; end
    each(v -> xm .+= v); K = sum(length, ks); xm ./= K; mu = P.a0 .+ At' * xm; w = Float32.(ifelse.(mu .> 1e-9, 1 ./ max.(mu, 1e-9), 0)); weights == 1 && for (i, s) in enumerate(R.sys.lines), t in 1:T; lo, up = s.lim[1, t], s.lim[2, t]; e = (mu[lo] + mu[up]) * d.dt / d.h[R.stores[i]]; for a in (lo, up); w[a] *= sqrt(min(1, e / mu[a])); end; end; Z = Array{Float32}(undef, ms, size(C, 2), K); k = 0; AT = [At[:, (t-1)*ms+1:t*ms] for t in 1:T]; Y = Matrix{Float32}(undef, ms, T); tr = 0.0
    each() do v
        x = v .- xm; Threads.@threads for t in 1:T; Y[:, t] = (AT[t]' * x) .* view(w, (t-1)*ms+1:t*ms); end; k += 1; Z[:, :, k] = Y * C; tr += sum(abs2, Y)
    end
    KA = length(ks[1]); for r in (1:KA, KA+1:K); Z[:, :, r] .-= mean(@view(Z[:, :, r]); dims=3); end
    @printf("%d nodes, %d steps, %d limits per step, states %d and %d; mean variance of a relative room %.2f; per band: judged (one run alone)\n", d.N, T, ms, KA, K - KA, tr / K / m)
    for (name, on) in ("all" => trues(ms), "no reservoir levels" => .!startswith.(kind, "level_hydro"), "no levels" => .!startswith.(kind, "level_"), "only levels, no reservoirs" => startswith.(kind, "level_") .& .!startswith.(kind, "level_hydro")); o = findall(on); print(rpad(name, 28))
        for b in bands; f = findall(in(b), fr); A = reshape(Z[o, f, 1:KA], length(o), :); B = reshape(Z[o, f, KA+1:K], length(o), :); (la, va), (lb, vb) = top(A), top(B); j = (sum(abs2, B' * va) / size(B, 2) + sum(abs2, A' * vb) / size(A, 2)) / 2
            sh = Dict{String,Float64}(); for (i, z) in enumerate(va); q = kind[o[i]]; sh[q] = get(sh, q, 0.0) + z^2; end; z = argmax(sh); @printf("| %d-%d: %.1f (%.1f) %s %.2f, one %.2f ", first(b), last(b), j, (la + lb) / 2, z, sh[z], maximum(abs2, va)); end; println()
    end
end
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
main(ARGS[1], ARGS[2:3], opt("skip", 1), opt("weights", 0))
