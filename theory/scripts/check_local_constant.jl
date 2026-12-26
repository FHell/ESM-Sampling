# theory/31 par. 31.28: the local constant of Prop. 67 at saved states of the real system, every limit, no names. Metric M = sum theta''(u_a) n_a n_a', theta'' = 1/(mean u_a x u_a); for a limit on one coordinate that couples steps
# theta'' = 1/(r u (1 + (u/r)^3)), r^2 = 3 Var(change of that coordinate per step). c_a = g (2 th d/u - l) + ..., d = n' M^-1 n, l = L u_a; C_a = (1 - 3 c + 9/5.5 price) min(d / u^2, pi / (u^2 theta'')), pi = 1 / (1 + (u/r)^2) for the limits with an r, else 1. Diagonal of the inverse: blocks of two steps (k, T + 1 - k), so the closed year is a chain.
#   julia --project=. -t 4 theory/scripts/check_local_constant.jl PROBLEM.jls STATES.f32 [states=4 | at=0.5: one state] [worst=50] [weights=0: weight 1 for every limit] [test=1: against plain solves]        40 nodes: 1 min and 15 s per state
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(4)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
haskey_(k) = any(startswith(k * "="), ARGS)
"diagonal of A M^-1 A' for the rows of A' = At: M block tridiagonal in the blocks `of` (block of each coordinate)"
function leverages(M, At, of)
    K = maximum(of); I = [findall(==(k), of) for k in 1:K]; at = zeros(Int, length(of)); for i in I; at[i] = 1:length(i); end
    S = Vector{Any}(undef, K); E = [Matrix(M[I[k], I[k+1]]) for k in 1:K-1]; W = Vector{Matrix{Float64}}(undef, K - 1); D = Matrix(M[I[1], I[1]])
    for k in 1:K; S[k] = cholesky!(Symmetric(D)); k < K && (W[k] = S[k] \ E[k]; D = Matrix(M[I[k+1], I[k+1]]) .- E[k]' * W[k]); end
    G = Vector{Matrix{Float64}}(undef, K); O = Vector{Matrix{Float64}}(undef, K - 1); G[K] = inv(S[K]); for k in K-1:-1:1; O[k] = -W[k] * G[k+1]; G[k] = inv(S[k]) .- O[k] * W[k]'; end
    d = zeros(size(At, 2)); rv, nz = rowvals(At), nonzeros(At)
    Threads.@threads for a in axes(At, 2); s = 0.0; for p in nzrange(At, a), q in nzrange(At, a); i, j = rv[p], rv[q]; ki, kj = of[i], of[j]; s += nz[p] * nz[q] * (ki == kj ? G[ki][at[i], at[j]] : ki < kj ? O[ki][at[i], at[j]] : O[kj][at[j], at[i]]); end; d[a] = s; end
    return d
end
function main(fp, fx, ns, nw)
    wt = opt("weights", 1) == 1
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); kind = String.(R.sys.kind); K = filesize(fx) ÷ 4n; k0 = ceil(Int, 0.2K) + 1; ks = haskey_("at") ? [k0 + round(Int, opt("at", 0.0) * (K - k0))] : unique(round.(Int, range(k0, K, ns)))
    step = zeros(Int, n); for t in 1:T; step[R.idx.lev[:, t]] .= t; end; for a in 1:m; t = (a - 1) ÷ ms + 1; for i in @view(rowvals(At)[nzrange(At, a)]); step[i] == 0 && (step[i] = t); end; end
    of = [min(t, T + 1 - t) for t in step]; cp = zeros(Bool, n); cp[vec(R.idx.lev)] .= true; next = zeros(Int, n); for i in axes(R.idx.lev, 1), t in 1:T; next[R.idx.lev[i, t]] = R.idx.lev[i, mod1(t + 1, T)]; end      # coordinates that couple steps, and the same one a step later
    xm = zeros(n); s1 = zeros(n); s2 = zeros(n); io = open(fx); v = Vector{Float32}(undef, n); L = findall(cp); for k in k0:K; seek(io, 4n * (k - 1)); read!(io, v); xm .+= v; for i in L; z = Float64(v[next[i]]) - v[i]; s1[i] += z; s2[i] += z^2; end; end; nk = K - k0 + 1; xm ./= nk; vr = max.(s2 ./ nk .- (s1 ./ nk) .^ 2, 0)
    mu = P.a0 .+ At' * xm; cnt = diff(At.colptr); use = findall((mu .> 1e-9) .& (cnt .> 0)); At = At[:, use]; mu = mu[use]; kd = kind[use]; st = (use .- 1) .÷ ms .+ 1; a0 = P.a0[use]; mm = length(use); c = P.beta / 3 .* P.c
    lev = [cnt[use[a]] == 1 && cp[rowvals(At)[first(nzrange(At, a))]] for a in 1:mm]; r = fill(Inf, mm); for a in findall(lev); p = first(nzrange(At, a)); r[a] = max(abs(nonzeros(At)[p]) * sqrt(3 * vr[rowvals(At)[p]]), 1e-3 * mu[a]); end
    @printf("%d nodes, %d steps, %d coordinates, %d limits (%d on quantities that couple steps), %d kept states\n", d.N, T, n, mm, count(lev), nk); tot = Dict{String,Vector{Float64}}()
    for k in ks
        seek(io, 4n * (k - 1)); read!(io, v); u = max.(a0 .+ At' * Float64.(v), 1e-7 .* mu); q = ifelse.(lev, (u ./ r) .^ 3, 0.0); w = ifelse.(lev, 1 ./ r, 1 ./ mu); th = w ./ (u .* (1 .+ q)); ze = 1 .+ 3 .* q ./ (1 .+ q)
        M = At * Diagonal(th) * At'; dd = leverages(M, At, of); F = cholesky(Symmetric(M)); sg = th .* dd; g = 1 ./ (1 .+ q); l = At' * (F \ (At * (ze .* th .* dd ./ u) .- c))       # u = a0 + A x, so n = -A: l = A tau (A' s - c)
        if opt("test", 0) == 1; for a in rand(1:mm, 5); e = Vector(At[:, a]); @printf("   test: leverage %.6e by blocks, %.6e by a solve\n", dd[a], dot(e, F \ e)); end; @printf("   sum of leverages %.3f, coordinates %d\n", sum(sg), n); end
        cc = w .* g .* (2 .* dd ./ u .- l) .+ ifelse.(lev, 3 .* w .* g .^ 2 .* q ./ u, 0.0) .* dd; pr = (w .* g .* dd ./ u) .^ 2; pi_ = ifelse.(lev .& wt, 1 ./ (1 .+ (u ./ r) .^ 2), 1.0); cc .+= 2 .* (1 .- pi_) .* w .* g .* dd ./ u; pay = min.(dd ./ u .^ 2, pi_ ./ (u .^ 2 .* th)); C = (1 .- 3 .* cc .+ 9 / 5.5 .* pr) .* pay
        o = sortperm(C; rev=true); y = normalize!(randn(n)); Lm = 0.0; S = At * Diagonal(pi_ ./ dd) * At'; for _ in 1:60; z = F \ (S * y); Lm = sqrt(dot(z, M * z) / dot(y, M * y)); y = z ./ norm(z); end; f = pi_ .* (At' * y) .^ 2 ./ dd; f ./= sum(f); sh = Dict{String,Float64}(); for a in 1:mm; sh[kd[a]] = get(sh, kd[a], 0.0) + f[a]; end; bk = argmax(sh)
        @printf("state %d: smallest room / mean %.1e | C_a: share above 3, 30, 300: %.4f %.5f %.6f, largest %.1f | crowding: %.1f (%s %.2f, step %d)\n", k, minimum(u ./ mu), mean(C .> 3), mean(C .> 30), mean(C .> 300), C[o[1]], Lm, bk, sh[bk], st[argmax(f)])
        W = o[1:nw]; Xa = zeros(nw); near = zeros(nw); who = fill(0, nw)
        for p in Iterators.partition(1:nw, 25); Z = F \ Matrix(At[:, W[p]]); B = At' * Z; for (j, i) in enumerate(p); a = W[i]; X = -u[a] * dot(@view(Z[:, j]), c) / dd[a]; best = 0.0; for b in 1:mm; b == a && continue; tb = B[b, j]; c2 = min(tb^2 / (dd[a] * dd[b]), 1.0); X += ze[b] * sg[b] * (1 - c2) * tb * u[a] / (dd[a] * u[b]); if u[b] < u[a] && c2 > best; best = c2; who[i] = b; end; end; Xa[i] = X; near[i] = best; end; end
        own = (1 .- 3 .* (1 .- Xa .+ 2 .* (1 .- pi_[W])) .+ 9 / 5.5) .* pay[W]; bestof = min.(own, C[W]); kc = Dict{String,Int}(); for a in W; kc[kd[a]] = get(kc, kd[a], 0) + 1; end
        @printf("   %d worst (down to C = %.1f): %s | nearly parallel (squared correlation above 0.9) to a nearer one: %d | with the own speed instead: largest %.1f; better of the two: largest %.1f\n", nw, C[W[end]], join(["$a $b" for (a, b) in sort(collect(kc), by=x -> -x[2])[1:min(5, end)]], ", "), count(>(0.9), near), maximum(own), maximum(bestof))
        for i in sortperm(bestof; rev=true)[1:3]; a = W[i]; b = who[i]; @printf("     %-22s step %3d: room / mean %.1e, leverage %.2f, C %.1f, own speed %.1f (X %.2f); nearest parallel: %s step %d, squared correlation %.3f, room / mean %.1e\n", kd[a], st[a], u[a] / mu[a], sg[a], C[a], own[i], Xa[i], b == 0 ? "none" : kd[b], b == 0 ? 0 : st[b], near[i], b == 0 ? NaN : u[b] / mu[b]); end
    end; close(io)
end
main(ARGS[1], ARGS[2], opt("states", 4), opt("worst", 50))
