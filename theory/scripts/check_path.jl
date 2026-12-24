# The near-optimal capacities of the real 40 nodes (E68) with the temperature lowered in stages (theory/28 par. 28.3): the centre with all weights W, then W / Q, ..., 1, every stage started from
# the last one's distances and prices; against one call at the final temperature. The solver is that of barrier/src (weighted_centre), unchanged.
#   . hpc/env.sh; esm_load_julia; julia --project=. -t 4 theory/scripts/check_path.jl DATA FACTOR Q [REL=1e-3] [HOTREL=1e-2]        minutes; writes nothing
# DATA: file of barrier/scripts/extract_capacity.jl; FACTOR on beta; Q: ratio of two stages; REL, HOTREL: relative accuracy of the solves in the last and in the other stages.
const ROOT = normpath(joinpath(@__DIR__, "..", "..")); include(joinpath(ROOT, "barrier/src/Barrier.jl")); using Printf, Serialization, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1)
d = deserialize(ARGS[1]); factor, Q = parse.(Float64, ARGS[2:3]); rel = parse(Float64, get(ARGS, 4, "1e-3")); hotrel = parse(Float64, get(ARGS, 5, "1e-2"))
F = BR.free_system(d; start=0.5, factor); P = F.P; n, m = BR.ncoord(P), BR.nlimit(P); V = BR.Joint(F; region=4, separate=false, rel, tol=0.0); perm, lperm = V.pl.S.perm, V.pl.lperm; ref = d.free.lp.objective
back(v, p) = (z = similar(v); z[p] .= v; z); x = F.x0[perm]; u = (P.A*F.x0.+P.a0)[lperm]; W = max(1.0, P.beta * (BR.total_cost(F, F.x0) - ref) / m); W = Q^ceil(log(W) / log(Q)); s, p = copy(u), W ./ u; steps = 0; t0 = time()
while true
    global x, s, p, steps, W; last_ = W < 1.0001; V.rel = last_ ? rel : hotrel; before = sum(V.its; init=0)
    r = BR.weighted_centre(V, fill(W, m), x, s, p; tol=last_ ? 0.1 : 0.9, dual=last_ ? 0.01 : 0.1, most=last_ ? 200 : 15); x, s, p = r.x, copy(r.u), r.p; steps += r.steps; all(>(0), s) || error("outside")
    @printf("weights %8.3g: %3d steps%s, %6d iterations, cost %.6g (%.4f x variables / beta above the reference), %.1f s\n", W, r.steps, r.ok ? "" : " (cut)", sum(V.its) - before, BR.total_cost(F, back(x, perm)), (BR.total_cost(F, back(x, perm)) - ref) / (n / P.beta), time() - t0); flush(stdout)
    last_ && (println(r.ok ? "arrived" : "NOT ARRIVED", " after $steps steps, $(sum(V.its)) iterations, $(round(time() - t0; digits=1)) s"); break); W = max(1.0, W / Q)
end
