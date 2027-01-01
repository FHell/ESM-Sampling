# S1, towards long times: what one pivot step of the block tridiagonal factorisation of S costs on a card (theory/43 §43.5): a Cholesky factor of an m x m block, a triangular solve with m columns, the product of the result with itself. One at a time, and k pieces of the year side by side.
# usage: bash barrier/gpu/run.sh 4 sectors/scripts/pivot_time.jl [m=1369,2738] [side=1,8,16]
using CUDA, LinearAlgebra, Printf
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2])); println(CUDA.name(CUDA.device()))
best(f, n=4) = (f(); minimum(CUDA.@elapsed(f()) for _ in 1:n))
for m in parse.(Int, split(option("m", "1369,2738"), ",")), R in (Float32, Float64)
    X = randn(R, m, m); M = CuArray(X * X' ./ m + I); C = CuArray(randn(R, m, m)); L = copy(M); W = copy(C); P = copy(M)
    a = best(() -> (copyto!(L, M); CUDA.CUSOLVER.potrf!('L', L))); b = best(() -> (copyto!(W, C); CUDA.CUBLAS.trsm!('L', 'L', 'N', 'N', one(R), L, W))); c = best(() -> CUDA.CUBLAS.syrk!('L', 'T', -one(R), W, one(R), P)); g = best(() -> CUDA.CUBLAS.gemm!('T', 'N', -one(R), W, W, one(R), P))
    @printf("m %d %s: Cholesky %.2f ms, solve %.2f, product %.2f (half) %.2f (full); a step %.2f ms, 2920 steps %.1f s; one triangle a step %.1f GB\n", m, R, 1e3a, 1e3b, 1e3c, 1e3g, 1e3(a + b + min(c, g)), 2920(a + b + min(c, g)), 2920 * m * (m + 1) / 2 * sizeof(R) / 1e9); flush(stdout)
    for k in parse.(Int, split(option("side", "8,16"), ",")); k > 1 || continue; 3k * m^2 * sizeof(R) < 30e9 || continue
        Ms = [copy(M) for _ in 1:k]; Ls = [copy(M) for _ in 1:k]; Ws = [copy(C) for _ in 1:k]; Ps = [copy(M) for _ in 1:k]
        a = best(() -> (foreach(copyto!, Ls, Ms); CUDA.CUSOLVER.potrfBatched!('L', Ls))); b = best(() -> CUDA.CUBLAS.trsm_batched!('L', 'L', 'N', 'N', one(R), Ls, Ws)); c = best(() -> CUDA.CUBLAS.gemm_batched!('T', 'N', -one(R), Ws, Ws, one(R), Ps))
        @printf("   %2d side by side: Cholesky %.2f ms, solve %.2f, product %.2f; 2920 steps %.1f s\n", k, 1e3a, 1e3b, 1e3c, 2920 / k * (a + b + c)); flush(stdout); end
    CUDA.reclaim(); end
