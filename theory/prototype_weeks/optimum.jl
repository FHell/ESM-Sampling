# The least cost of the system of X69 (operation and capital, 40 nodes daily): dispatch and capacities as the coordinates of one block, from the centre of the dispatch at given capacities, then the products s p = g lowered.
# The cost at a centre is at most (limits) g / beta above the optimum. (The small kinks of the stores' costs are no part of the centres, here as in the runs; they are counted in the cost.)
#   julia --project=. -t 4 theory/prototype_weeks/optimum.jl
include("setup.jl"); d, c = small_case(); F = BR.free_dispatch(d, c); Y = Year(F); W1 = Weeks(Y, 1); cold!(W1, c); B1 = W1.B[1]; k = ncaps(Y); m, n = size(B1.A); car = [q.carrier for q in F.caps]; hi = [Float64(q.hi) for q in F.caps]; Id = sparse(1.0I, k, k)
A = [B1.A Y.H; spzeros(k, n) Id; spzeros(k, n) -Id]; a = [Y.a00; zeros(k); hi]; x = [B1.x; c]; Aabs = abs.(A); B = Block(1:Y.T, 1:m+2k, 1:n+k, A, copy(A'), Aabs, [B1.bc; Y.beta .* F.K], trues(m + 2k), tril(Aabs'Aabs), nothing, a, x, A * x .+ a, ones(m + 2k), 0, 0.0, 0); BLAS.set_num_threads(Threads.nthreads())
println("$(n + k) coordinates, $(m + 2k) limits, smallest distance at the start $(minimum(B.s))"); flush(stdout)
for g in (1.0, 0.3, 0.1, 0.03, 1e-2, 3e-3, 1e-3)
    s = centre!(B; g, most=200, nt=Threads.nthreads()); s < 0 && (println("g $g: no centre"); break); z = zeros(n); z[B1.cols] .= B.x[1:n]; c1 = B.x[n+1:end]
    @printf("g %.0e: %d steps; cost %.6f bn, at most %.6f above the optimum; capital %.3f; GW %s\n", g, s, BR.total_cost(F, z, c1) / 1e9, (m + 2k) * g / Y.beta / 1e9, dot([q.cost for q in F.caps], c1) / 1e9, join(["$t $(round(sum(c1[car.==t]) / 1e3; digits=2))" for t in unique(car)], ", ")); flush(stdout)
end
