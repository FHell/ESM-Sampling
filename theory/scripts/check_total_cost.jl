# 31 §31.39: is the spread of the total cost that of the law? For a law e^{-beta c.x} on a convex set in n dimensions var(beta c.x) <= n, and = n on a cone (beta of the sampler, a third of sys.P.beta).
#   julia --project=. -t 16 theory/scripts/check_total_cost.jl PROBLEM.jls STATES.f32 [STATES.f32 ...]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier
acf(x, l) = (y = x .- mean(x); sum(@view(y[1:end-l]) .* @view(y[l+1:end])) / sum(abs2, y))
function main(fp, runs)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = BR.weigh(R.sys, "zero"); n, m = BR.ncoord(P), BR.nlimit(P); v = Vector{Float32}(undef, n)
    for fs in runs; K = filesize(fs) ÷ 4n; k0 = K ÷ 5 + 1; X = zeros(n); open(fs) do io; for k in k0:K; seek(io, 4n * (k - 1)); read!(io, v); X .+= v; end; end; X ./= K - k0 + 1; e = zeros(K)
        open(fs) do io; for k in 1:K; seek(io, 4n * (k - 1)); read!(io, v); e[k] = P.beta * dot(P.c, v .- X); end; end
        z = e[k0:end]; L = length(z); h = L ÷ 2; tau(q) = 1 + 2 * sum(max(acf(q, l), 0) for l in 1:min(60, L ÷ 4))
        println(basename(fs)); @printf("n %d, m %d, states %d | var(beta c.x)/n %.2f (halves %.2f %.2f), memory %.1f states\n", n, m, L, var(z) / n, var(z[1:h]) / n, var(z[h+1:end]) / n, tau(z))
        println("  beta c.x - mean, over sqrt n: first states ", join([@sprintf("%.0f", q / sqrt(n)) for q in e[1:min(k0, 20):min(k0, 100)]], " "), " ; ten parts ", join([@sprintf("%.2f", mean(z[(i-1)*L÷10+1:i*L÷10]) / sqrt(n)) for i in 1:10], " ")); flush(stdout); end
end
main(ARGS[1], ARGS[2:end])
