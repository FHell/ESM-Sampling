# The crowding number of a real run (theory/31): largest eigenvalue of the covariances of the relative rooms y_a = (room of limit a) / (its mean), over the limits of one store (the year), of one step (the grid), and all.
# Two independent runs: the direction from run A is judged on run B and the other way round ("judged"); the eigenvalue of one run alone is too large by noise ("raw").
#   julia --project=. -t 4 check_crowding.jl grid|stores PROBLEM.jls STATES_A.f32 STATES_B.f32 [every=1: every Nth step] [near=0: see NEAR below]      (grid: 1 min at 40 nodes; the first 20 % of the states are left out)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1)
function states(f, n); K = filesize(f) ÷ 4n; X = Matrix{Float32}(undef, n, K); read!(f, X); return X[:, ceil(Int, 0.2K)+1:K]; end
"relative rooms (states x limits) of a set of limits; each run about its own mean, over the common mean. centre: levels of one store, averaged over the exact draw that shifts them all together (uniform between the first limits met)"
const NEAR = Ref(0.0)      # near=0.1: instead of the relative rooms the events "room below 0.1 of its mean", over the root of their probability (theory/31 par. 31.6: limits that bind together)
function rel(At, a0, X, KA, set; centre=false)
    K = size(X, 1); Y = zeros(Float32, K, length(set)); rv, nz = rowvals(At), nonzeros(At)
    for i in eachindex(set)
        y = @view Y[:, i]; y .= a0[set[i]]; for p in nzrange(At, set[i]); c = nz[p]; x = @view X[:, rv[p]]; @inbounds @simd for k in 1:K; y[k] += c * x[k]; end; end; y .= max.(y, 0f0)
    end
    if centre
        up = [nz[first(nzrange(At, a))] > 0 for a in set]; for k in 1:K; lo = minimum(@view Y[k, up]); hi = minimum(@view Y[k, .!up]); h = (hi - lo) / 2; for i in eachindex(set); Y[k, i] += up[i] ? h : -h; end; end
    end
    for i in eachindex(set)
        y = @view Y[:, i]; mu = sum(y) / K; mu > 0 || (y .= 0; continue)
        if NEAR[] > 0; y .= y .< NEAR[] * mu; mu = sqrt(sum(y) / K); mu > 0 || continue; end; a = @view y[1:KA]; b = @view y[KA+1:K]; a .= (a .- mean(a)) ./ mu; b .= (b .- mean(b)) ./ mu
    end
    return Y
end
gram(Y) = (G = zeros(Float32, size(Y, 1), size(Y, 1)); BLAS.syrk!('U', 'N', 1f0, Y, 0f0, G); Float64.(Symmetric(G, :U)))
function eig2(G, KA)
    r = Float64[]; j = Float64[]; K = size(G, 1)
    for (p, q) in ((1:KA, KA+1:K), (KA+1:K, 1:KA)); E = eigen(Symmetric(G[p, p]), length(p):length(p)); w = E.vectors[:, 1]; v = E.values[1]; push!(r, v / length(p)); push!(j, v > 1e-9 ? sum(abs2, G[q, p] * w) / v / length(q) : 0.0); end      # 0: a group that never comes near a limit
    return mean(r), mean(j)
end
"autocorrelation time (in kept states) of the direction found on one run, seen on the other: mean of both ways, window 5 tau"
function tau2(G, KA)
    K = size(G, 1); t = Float64[]
    for (p, q) in ((1:KA, KA+1:K), (KA+1:K, 1:KA))
        w = eigen(Symmetric(G[p, p]), length(p):length(p)).vectors[:, 1]; y = G[q, p] * w; y .-= mean(y); n = length(y); v = max(sum(abs2, y) / n, 1e-300); s = 1.0
        for l in 1:n÷4; s += 2sum(y[i] * y[i+l] for i in 1:n-l) / (n - l) / v; l >= 5max(s, 1) && break; end; push!(t, max(s, 1))
    end
    return mean(t)
end
function main(what, fp, fa, fb, every)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); a0 = P.a0
    XA, XB = states(fa, n), states(fb, n); KA = size(XA, 2); X = permutedims([XA XB]); XA = XB = nothing; K = size(X, 1); q(v, p) = quantile(v, p)
    @printf("%s: %d nodes, %d steps, %d limits, %d coordinates; states %d and %d\n", what, d.N, T, m, n, KA, K - KA); l = ReentrantLock()
    if what == "grid"
        G = zeros(K, K); steps = 1:every:T; W = zeros(length(steps)); J = similar(W); M = similar(W); S = similar(W)
        Threads.@threads :dynamic for i in eachindex(steps); t = steps[i]; Y = rel(At, a0, X, KA, (t-1)*ms+1:t*ms); g = gram(Y); W[i], J[i] = eig2(g, KA); v = sum(abs2, Y; dims=1) ./ K; M[i] = maximum(v); S[i] = sum(v); lock(() -> (G .+= g), l); end
        @printf("one step, all limits of the grid: raw median %.1f | judged median %.2f, 90 %% %.2f, largest %.2f (step %d); sum of the variances per coordinate %.2f, largest variance %.2f\n", median(W), median(J), q(J, 0.9), maximum(J), steps[argmax(J)], sum(S) / n * T / length(steps), maximum(M))
        r, j = eig2(G, KA); @printf("all these steps together: raw %.1f, judged %.2f\n", r, j)
    else
        cnt = diff(At.colptr); A = P.A; ns = length(R.stores); res = Vector{Any}(undef, ns)
        Threads.@threads :dynamic for i in 1:ns
            s = R.stores[i]; L = [a for t in 1:T for a in rowvals(A)[nzrange(A, R.idx.lev[i, t])] if cnt[a] == 1]; Y = rel(At, a0, X, KA, L); e = eig2(gram(Y), KA); gc = gram(rel(At, a0, X, KA, L; centre=true)); f = eig2(gc, KA); tc = tau2(gc, KA); v = vec(sum(abs2, Y; dims=1)) ./ K
            res[i] = (name="$(d.scar[s]) n$(d.snode[s])", car=String(d.scar[s]), raw=e[1], jud=e[2], cen=f[2], tau=tc, sum=sum(v), hours=d.h[s], k=d.ks[s], nl=length(L))
        end
        for c in unique(o.car for o in res); v = [o for o in res if o.car == c]; @printf("levels of one store over the year, %-8s %3d stores, %d limits each: raw median %.1f | judged median %.2f, 90 %% %.2f, largest %.2f | sum of variances, median %.0f || what the shift leaves, judged: median %.2f, 90 %% %.2f, largest %.2f\n", c, length(v), v[1].nl, median(o.raw for o in v), median(o.jud for o in v), q([o.jud for o in v], 0.9), maximum(o.jud for o in v), median(o.sum for o in v), median(o.cen for o in v), q([o.cen for o in v], 0.9), maximum(o.cen for o in v)); end
        for c in unique(o.car for o in res); v = [o for o in res if o.car == c]; @printf("  relaxation of that direction in kept states, %-8s median %.1f, 90 %% %.1f, largest %.1f; correlation of log tau with log number %.2f\n", c, median(o.tau for o in v), q([o.tau for o in v], 0.9), maximum(o.tau for o in v), cor([log(o.tau) for o in v], [log(max(o.cen, 1e-3)) for o in v])); end
        z = sort(res, by=o -> o.cen); for part in Iterators.partition(z, cld(length(z), 6)); @printf("  number %.2f to %.2f: tau median %.1f states\n", part[1].cen, part[end].cen, median(o.tau for o in part)); end
        println("largest after the shift: ", join([@sprintf("%s %.1f (tau %.0f; %.0f h, %.0f MW)", o.name, o.cen, o.tau, o.hours, o.k) for o in sort(res, by=o -> -o.cen)[1:min(8, end)]], "; "))
        println("largest: ", join([@sprintf("%s %.1f (sum %.0f, %.0f h, %.0f MW)", o.name, o.jud, o.sum, o.hours, o.k) for o in sort(res, by=o -> -o.jud)[1:min(8, end)]], "; "))
    end
end
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2])); NEAR[] = opt("near", 0.0)
main(ARGS[1:4]..., opt("every", 1))
