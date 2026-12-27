# 27 §27.11: curvature of the price function over the capacities at the centre of the capacity solver, the dispatch eliminated. Uses barrier/src as it is; one solve per capacity.
#   julia --project=. -t 16 theory/scripts/check_capacity_curvature.jl DATA FACTOR OUT.bin      (40 nodes daily: factor 3.97, minutes; 256: 20.9, one to two hours)
#   … OUT.bin BEFORE.bin SEED r: at another place of the law of the capacities: the capacity costs are tilted by H D / beta, D drawn from the Gaussian with curvature r H + own walls of BEFORE.bin, so that the centre moves by about D; the factors kept between 0.2 and 3, since the value of a capacity is never negative
# OUT.bin: Int64 k; N = (M^-1) over the capacities, k x k; weight of the capacities' own bounds; capacity; lo; hi; cost (all Float64). OUT.bin.txt: carrier, node, store or not
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Random; const BR = Barrier; BLAS.set_num_threads(1)
d = deserialize(ARGS[1]); F = BR.free_system(d; start=0.5, factor=parse(Float64, ARGS[2])); out = ARGS[3]; k = length(F.caps)
if length(ARGS) > 3
    io = open(ARGS[4]); read(io, Int64) == k && read(io, Int64) == k || error("another system"); N0 = read!(io, zeros(k, k)); w0 = read!(io, zeros(k)); c0 = read!(io, zeros(k)); close(io); S0 = inv(Symmetric((N0 .+ N0') ./ 2)); H0 = Matrix(S0) .- Diagonal(w0)
    Random.seed!(parse(Int, ARGS[5])); D = cholesky(Symmetric(parse(Float64, ARGS[6]) .* H0 .+ Diagonal(w0))).U \ randn(k); D .= max.(D, -0.9 .* (c0 .- [q.lo for q in F.caps])); cc = @view F.P.c[end-k+1:end]; q = clamp.(1 .- (H0 * D) ./ (F.P.beta .* cc), 0.2, 3.0); cc .*= q; @printf("capacity costs times %.2f to %.2f, median %.2f; at the ends of the range: %d of %d\n", extrema(q)..., sort(q)[k÷2], count(z -> z == 0.2 || z == 3.0, q), k)
end
V = BR.Joint(F; tiny=true, zones=1, split=true, project=true, rel=1e-2, tol=0.0); P = F.P; pl = V.pl; m, n = BR.nlimit(P), BR.ncoord(P); most = k
x = F.x0[pl.S.perm]; s = (P.A * F.x0 .+ P.a0)[pl.lperm]; t0 = time(); r = BR.weighted_centre(V, ones(m), x, s, 1 ./ s; tol=0.1, most=900)
@printf("centre: ok %s, %d steps, %d iterations, %.0f s, cost %.8g; %d capacities\n", r.ok, r.steps, sum(V.its), time() - t0, BR.total_cost(F, r.x[invperm(pl.S.perm)]), k); flush(stdout)
u = r.u; BR.matrix!(V, 1 ./ u .^ 2); pl.S.perm[n-k+1:n] == n-k+1:n || error("capacities not at the end"); its0 = length(V.its)
N = zeros(k, most); for j in 1:most; b = zeros(n); b[n-k+j] = 1.0; y = BR.solve(V, b; tol=0.0, rel=1e-6); N[:, j] .= @view y[n-k+1:n]; j % 50 == 0 && (@printf("  %d columns, %.0f s, %d iterations per solve\n", j, time() - t0, round(Int, sum(V.its[its0+1:end]) / j)); flush(stdout)); end
most == k && @printf("largest asymmetry %.1e of the diagonal\n", maximum(abs(N[i, j] - N[j, i]) / sqrt(N[i, i] * N[j, j]) for i in 1:k, j in 1:k))
c = r.x[n-k+1:n]; length(ARGS) > 3 && (q = (c .- c0) ./ c0; @printf("capacities against BEFORE: asked for a change of %.2f of themselves, got %.2f (root mean square), correlation %.2f\n", sqrt(sum(abs2, D ./ c0) / k), sqrt(sum(abs2, q) / k), dot(D ./ c0, q) / sqrt(sum(abs2, D ./ c0) * sum(abs2, q)))); lo, hi = [q.lo for q in F.caps], [q.hi for q in F.caps]
open(out, "w") do io; write(io, Int64(k), Int64(most), N, 1 ./ (c .- lo) .^ 2 .+ 1 ./ (hi .- c) .^ 2, c, lo, hi, [Float64(q.cost) for q in F.caps]); end
open(out * ".txt", "w") do io; for q in F.caps; println(io, q.carrier, " ", q.node, " ", q.store > 0 ? "store" : "unit"); end; end
@printf("written, %.0f s\n", time() - t0)
