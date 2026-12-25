# theory/31 par. 31.17: tiny rooms cost no digits if they enter a step's matrix as a small correction. One kept state (x, u in the chain's order; barrier/scripts/thin_check.jl dump=), W = k / u^2.
# Step t: H = B'WB (dispatch), G = B'Wg (levels), wanted F = g'Wg - G'H^-1 G. Shared limits (several coordinates) with W_a above a ceiling tau are capped to tau (W^c); the rest delta = W - W^c comes back exactly:
# F = F^c + J'(1/delta + V'V)^-1 J, V = L_c^-1 b_a', J = g_a - V'Y, Y = L_c^-1 G^c (Lemma 55). tau: from the largest weight down by factors 10 until the smallest pivot / diagonal of H^c is above `aim`. No names, no units.
# Printed: how many limits that takes in the steps that lose digits; for the worst steps the range of the eigenvalues of F_exact^-1 F (1 = right), F_exact with 256 bits; also with all weights of the capped limits a million times larger.
#   julia --project=. -t 8 theory/scripts/check_tiny_rooms.jl PROBLEM.jls STATE.jls [worst=6]      (40 nodes, 2 920 steps: 80 s)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, SparseArrays, Printf; const BR = Barrier; BLAS.set_num_threads(1)
function setup(fp, fs)
    d, b = deserialize(fp), deserialize(fs); sys = BR.real_system(d; burn=false).sys; P = sys.P; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); pl = lp.pl; T, nx = lp.T, lp.nx; m = length(P.a0); ms = m ÷ T; ns = length(sys.stores)
    u = zeros(m); u[pl.lperm] .= b.u; At = SparseMatrixCSC(P.A'); inv_ = zeros(Int, length(b.x)); inv_[pl.S.perm] .= eachindex(inv_); lev = Dict(BR.level_at(lp, q, t) => (q, t) for q in 1:ns, t in 1:T)
    steps = map(1:T) do t; I, J, V = Int[], Int[], Float64[]; g = zeros(ms, ns)
        for i in 1:ms, q in nzrange(At, (t-1)*ms+i); j = inv_[At.rowval[q]]; if j <= T * nx; push!(I, i); push!(J, j - (t - 1) * nx); push!(V, At.nzval[q]); else; (s, r) = lev[j]; r == t && (g[i, s] = At.nzval[q]); end; end
        Bs = sparse(I, J, V, ms, nx); keep = findall(i -> any(!iszero, @view(Matrix(Bs[i:i, :])[1, :])), 1:ms); (; B=Matrix(Bs)[keep, :], g=g[keep, :], u=u[(t-1)*ms.+keep], kind=String.(sys.kind[(t-1)*ms.+keep])); end
    return steps, k_of(b)
end
k_of(b) = 36.0
"Cholesky by columns; the smallest pivot / diagonal; a pivot that is not positive is set to its diagonal, as in the sampler"
function chol!(M); n = size(M, 1); low = one(eltype(M)); for j in 1:n; d0 = M[j, j]; for i in 1:j-1; d0 += M[j, i]^2; end; p = M[j, j]; low = min(low, p / d0); p > 0 || (p = d0; M[j+1:n, j] .= 0); s = sqrt(p); M[j, j] = s; @views M[j+1:n, j] ./= s
        for l in j+1:n; f = M[l, j]; f == 0 || (@views M[l:n, l] .-= f .* M[l:n, j]); end; end; return LowerTriangular(M), low; end
function schur(B, g, W); H = B' * (W .* B); L, low = chol!(H); X = sqrt.(W) .* g; Y = L \ (B' * (W .* g)); return X'X - Y'Y, L, Y, low; end
"ceiling tau, capped weights, smallest pivot / diagonal, tries"
function ceiling(s, W, aim); shared = [count(!iszero, @view s.B[i, :]) > 1 for i in axes(s.B, 1)]; tau = maximum(W[shared]); Wc = copy(W); tries = 1; low = chol!(s.B' * (Wc .* s.B))[2]
    while low < aim && tries < 40; tau /= 10; Wc = [shared[i] ? min(W[i], tau) : W[i] for i in eachindex(W)]; low = chol!(s.B' * (Wc .* s.B))[2]; tries += 1; end; return Wc, low, tries; end
function corrected(s, W, Wc); a = findall(Wc .< W); F, L, Y, low = schur(s.B, s.g, Wc); isempty(a) && return F
    V = L \ s.B[a, :]'; J = s.g[a, :] - V' * Y; K = cholesky(Symmetric(Matrix(V'V) + Diagonal(1 ./ (W[a] .- Wc[a])))); Q = K.L \ J; return F + Q'Q; end
function range_(F, L); X = L \ BigFloat.(F); X = Matrix((L \ X')'); e = eigvals(Symmetric(Float64.((X + X') / 2))); return e[1], e[end]; end
function main(a)
    worst = parse(Int, get(Dict(split(z, "=") for z in a[3:end]), "worst", "6")); steps, k = setup(a[1], a[2]); T = length(steps); W = [k ./ s.u .^ 2 for s in steps]; low = zeros(T)
    Threads.@threads :dynamic for t in 1:T; low[t] = chol!(steps[t].B' * (W[t] .* steps[t].B))[2]; end; bad = findall(<(1e-9), low)
    @printf("%d steps, %d coordinates, %d levels; smallest pivot / diagonal as it is: below 1e-9 in %d steps, below 1e-12 in %d\n", T, size(steps[1].B, 2), size(steps[1].g, 2), length(bad), count(<(1e-12), low)); aims = (1e-9, 1e-7, 1e-5)
    C = [Vector{Any}(undef, length(bad)) for _ in aims]; for (c, aim) in zip(C, aims); Threads.@threads :dynamic for q in eachindex(bad); c[q] = ceiling(steps[bad[q]], W[bad[q]], aim); end
        n = [count(c[q][1] .< W[bad[q]]) for q in eachindex(bad)]; kinds = Dict{String,Int}(); for q in eachindex(bad), i in findall(c[q][1] .< W[bad[q]]); K = steps[bad[q]].kind[i]; kinds[K] = get(kinds, K, 0) + 1; end
        @printf("aim %.0e: limits capped per such step mean %.1f, most %d (%s), tries mean %.1f, reached in %d of %d\n", aim, sum(n) / length(n), maximum(n), kinds, sum(x -> x[3], c) / length(c), count(x -> x[2] >= aim, c), length(c)); end; flush(stdout)
    ts = sortperm(low[bad])[1:worst]; out = Vector{String}(undef, worst); setprecision(BigFloat, 256)
    Threads.@threads :dynamic for q in 1:worst; b = ts[q]; t = bad[b]; s = steps[t]; ex(W) = (Fx = schur(BigFloat.(s.B), BigFloat.(s.g), BigFloat.(W))[1]; chol!(copy(Fx))[1]); L = ex(W[t]); r0 = range_(schur(s.B, s.g, W[t])[1], L); r = map(c -> range_(corrected(s, W[t], c[b][1]), L), C)
        c = C[2][b][1]; W6 = [c[i] < W[t][i] ? 1e6 * W[t][i] : W[t][i] for i in eachindex(c)]; L6 = ex(W6); r6 = range_(corrected(s, W6, c), L6)
        dev(r) = max(1 - r[1], r[2] - 1); out[q] = @sprintf("step %4d, smallest shared room %.1e: largest error of F, relative: as it is %.1e; corrected, aim 1e-9 %.1e, 1e-7 %.1e, 1e-5 %.1e; tiny weights a million times larger, aim 1e-7 %.1e", t, minimum(s.u[i] for i in axes(s.B, 1) if count(!iszero, @view s.B[i, :]) > 1), dev(r0), dev.(r)..., dev(r6)); end
    foreach(println, out)
end
main(ARGS)
