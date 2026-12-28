# cuDSS for the steps alone: accuracy against the CPU's factors, NaN, repeatability with other memory in use, times.   run.sh 4 check_cudss.jl FILE [chunks=128,2920] [orders=own,ours] [kinds=SPD,S]
using LinearAlgebra, Serialization, Printf, Statistics; include("cudss_steps.jl")
"the CPU's answer to the right side of step t, by its factor"
function by_cpu(S, Lx, b)
    v = copy(b); n = length(v); @inbounds for j in 1:n; s = v[j] /= Lx[S.Lp[j]]; for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= Lx[p] * s; end; end
    @inbounds for j in n:-1:1; s = v[j]; for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= Lx[p] * v[S.Li[p]]; end; v[j] = s / Lx[S.Lp[j]]; end; return v
end
"M x of a step and |M| |x|, from the lower triangle"
function times(S, M, x)
    y = zeros(length(x)); z = zeros(length(x)); @inbounds for j in eachindex(x), p in S.Lp[j]:S.Lp[j+1]-1; i = S.Li[p]; m = M[p]; y[i] += m * x[j]; z[i] += abs(m * x[j]); i == j && continue; y[j] += m * x[i]; z[j] += abs(m * x[i]); end; return y, z
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); list(k, v) = split(get(o, k, v), ","); d = deserialize(a[1]); S = d.step; (; T, nx) = d.dims; B = reshape(d.tests[2].R[1:nx*T], nx, T); println(CUDA.name(CUDA.device()), " on ", gethostname(), ", cuDSS ", CUDSS.version())
    X0 = zeros(nx, T); for t in 1:T; X0[:, t] = by_cpu(S, view(d.Lx, :, t), B[:, t]); end; low = [minimum(j -> d.Lx[S.Lp[j], t]^2 / d.Mx[S.Lp[j], t], 1:nx) for t in 1:T]; capped = Dict(x.t => length(x.a) for x in d.tiny); norm_(x, t) = ((y, _) = times(S, view(d.Mx, :, t), x); sqrt(max(dot(x, y), 0.0)))
    back(X, t) = ((y, z) = times(S, view(d.Mx, :, t), X[:, t]); maximum(i -> abs(B[i, t] - y[i]) / max(z[i] + abs(B[i, t]), 1e-300), 1:nx)); r0 = [back(X0, t) for t in 1:T]; @printf("CPU's factors: residual over |M||x| + |b|: median %.1e, largest %.1e; smallest pivot of its diagonal %.1e\n", median(r0), maximum(r0), minimum(low))
    for kind in list("kinds", "SPD"), order in list("orders", "own,ours"), chunk in parse.(Int, list("chunks", "128,2920"))
        GC.gc(); CUDA.reclaim(); local K; try; K = StepSolver(d; chunk=min(chunk, T), order, kind); catch e; println("$kind $order $chunk: ", first(sprint(showerror, e), 300)); continue; end
        b = CuArray(B); x = similar(b); steps_solve!(x, K, b); X = Array(x); CUDA.synchronize(); ms = [1e3 * @elapsed((steps_solve!(x, K, b); CUDA.synchronize())) for _ in 1:30]; t_ = K.times
        q = [norm_(X[:, t] .- X0[:, t], t) / norm_(X0[:, t], t) for t in 1:T]; r = [back(X, t) for t in 1:T]; w = sortperm(q; rev=true)[1:6]
        @printf("%s, order %s, batch %d: analysis %.3f s, factorisation %.4f s, again %.4f s; entries %d, of the factor %d (ours %d); solve %.3f ms (%.3f to %.3f)\n", kind, order, chunk, t_.analysis, t_.factorization, t_.again, t_.entries, t_.nnz, length(S.Li), median(ms), extrema(ms)...)
        @printf("   not finite: %d; difference from the CPU's in the norm of the step: median %.1e, above 1e-9: %d, 1e-6: %d, 1e-3: %d; residual median %.1e, largest %.1e\n   worst (step, difference, smallest pivot, capped limits): %s\n", count(!isfinite, X), median(q), (count(>(z), q) for z in (1e-9, 1e-6, 1e-3))..., median(r), maximum(r), join([@sprintf("%d %.0e %.0e %d", t, q[t], low[t], get(capped, t, 0)) for t in w], "; "))
        bad = 0; differ = 0; most = 0.0; for i in 1:200; i % 20 == 1 && (global hold = [CUDA.rand(Float64, rand(10^6:10^8)) for _ in 1:3]); hold[1] .= sin.(hold[1]); steps_solve!(x, K, b); Y = Array(x); all(isfinite, Y) || (bad += 1); Y == X || (differ += 1; most = max(most, norm(Y .- X) / norm(X))); end
        @printf("   200 more solves beside other work and memory: %d with numbers that are not finite, %d not the same bit by bit (largest difference %.1e)\n", bad, differ, most); flush(stdout)
    end
end
main(ARGS)
