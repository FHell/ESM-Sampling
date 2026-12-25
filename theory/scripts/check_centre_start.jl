# How many steps from a bad start to the centre (theory/28 par. 28.8): prices at their target from the first step (`weighted_centre`, as in E68 and E76) against larger prices whose target falls.
# The start is the one of `free_system`. New: p = mu0 / u with mu0 = beta (cost at the start) / (number of limits); every step has the plain direction (target 0), then the direction with the target
# mu (share left by the plain one)^3 and its second-order term, never below 1, and never below LAG x mu0 x (what is left of the violation of A'p = beta c). Once the target is 1: `weighted_centre`.
#   julia --project=. -t 4 theory/scripts/check_centre_start.jl DATA FACTOR [REL=1e-3] [LAG=0.1] [old] [shed=MW]
# shed: load not served at the start beyond what is needed, per node and step (`free_system`: 1000 MW, whatever the size of the node).
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl"))
using Printf, Serialization, LinearAlgebra
const BR = Barrier; BLAS.set_num_threads(1)
function falling(V, x, u0, mu0; lag=0.1, most=200)
    pl = BR.plan(V); nt = V.n; m, n = length(u0), length(x); x, s = copy(x), copy(u0); p = mu0 ./ s; e_, dx, e = zeros(n), zeros(n), zeros(m); left = 1.0; bn = 0.0
    long(v, dv) = min(1.0, 0.95 / max(1e-9, maximum(a -> -dv[a] / v[a], 1:m)))
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; bn == 0 && (bn = norm(rd)); h = p ./ s; BR.matrix!(V, h); mu = dot(s, p) / m
        function direction(tc); e .= tc ./ s; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); ds = zeros(m); BR.rows!(ds, V.B, y, nt); return y, ds, (tc .- p .* ds) ./ s; end
        a = direction(-s .* p); ap, ad = long(s, a[2]), long(p, a[3]); ma = dot(s .+ ap .* a[2], p .+ ad .* a[3]) / m; target = max(1.0, mu * (ma / mu)^3, lag * mu0 * left * (1 - ad))
        d = direction(target .- s .* p .- clamp.(a[2] .* a[3], -target, 3target)); bp, bd = long(s, d[2]), long(p, d[3]); x .+= bp .* d[1]; s .+= bp .* d[2]; p .+= bd .* d[3]; left = norm(rd) * (1 - bd) / bn
        cost = BR.total_cost(V.F, (z = similar(x); z[pl.S.perm] .= x; z)); @printf("  %3d: %4d %4d | way plain %.2f %.2f, taken %.2f %.2f | mean product %.3g, target %.3g | violation left %.1e | cost %.6g\n", step, V.its[end-1], V.its[end], ap, ad, bp, bd, dot(s, p) / m, target, left, cost); flush(stdout)
        target == 1.0 && min(bp, bd) > 0.5 && return x, s, p, step
    end
    return x, s, p, most
end
function main(a)
    d = deserialize(a[1]); factor = parse(Float64, a[2]); rel = length(a) > 2 ? parse(Float64, a[3]) : 1e-3; lag = length(a) > 3 ? parse(Float64, a[4]) : 0.1; F = BR.free_system(d; factor); P = F.P; V = BR.Joint(F; region=4, rel, tol=0.0); pm, lp = V.pl.S.perm, V.pl.lperm; m = BR.nlimit(P)
    for z in a; startswith(z, "shed=") && (F.x0[vec(F.R.idx.shed)] .+= parse(Float64, z[6:end]) - 1000); end; minimum(P.A * F.x0 .+ P.a0) > 0 || error("the start is not inside")
    x = F.x0[pm]; u = (P.A*F.x0.+P.a0)[lp]; mu0 = P.beta * BR.total_cost(F, F.x0) / m; n = BR.ncoord(P); @printf("%s: %d variables, %d limits, start cost %.4g, mu0 %.3g, threads %d\n", join(a[3:end], " "), n, m, BR.total_cost(F, F.x0), mu0, Threads.nthreads()); k = Ref(0); t = time()
    show_(step, q) = (k[] = step; step % 5 == 0 && (@printf("  %3d: way %.2f %.2f, violation %.0e, products %.3f\n", step, q.ap, q.ad, q.dual, dot(q.s, q.p) / m); flush(stdout)))
    if "old" in a; r = BR.weighted_centre(V, ones(m), x, u, 1 ./ u; tol=0.1, most=500, show=show_); s0 = 0
    else; (x, u, p, s0) = falling(V, x, u, mu0; lag); println("the last part, as before:"); r = BR.weighted_centre(V, ones(m), x, u, p; tol=0.1, most=200, show=show_); end
    y = similar(r.x); y[pm] .= r.x; cost = BR.total_cost(F, y); @printf("%s: %d + %d steps, %d solves, %d iterations, %.0f s; cost %.8g, %.3f n/beta above the prices' bound\n", r.ok ? "arrived" : "NOT ARRIVED", s0, r.steps, length(V.its), sum(V.its), time() - t, cost, dot(r.u, r.p) / n)
end
main(ARGS)
