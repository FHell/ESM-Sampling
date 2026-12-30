# The way to the next centre from a predicted start: x, log s of the last two centres carried on by the share a (the capacities keep a share exp(-gamma eps) of their velocity), against the start at the last centre; how far the price sums are from the last ones after every step (root mean square over the capacities, units of the widths). 34 §34.4.
#   julia --project=. -t 8 theory/scripts/check_predicted_start.jl DATA.jls RECORD.jls FACTOR FIRST COUNT       FIRST 0: the last COUNT steps of the record; 40 nodes daily, 8 ways: 1 minute
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); o = exp(-q.set.gamma * q.set.eps); D = q.widths[end][2]; one_ = ones(m)
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); sums(p, c) = (lam = zeros(m); lam[pl.lperm] .= p; BR.price_sums(L.F, lam, c; L.big, L.small)[1])
function way(c, y; keep=false)
    at!(c); empty!(V.its); S = Vector{Float64}[]; r = curve(V, one_, y.x, y.u, y.p; tol=0.1, dual=0.01, most=80, even=-0.3, guard=0.25, watch=(i, s, p, off, b) -> (keep && push!(S, sums(p, c)); nothing)); return (; r..., its=sum(V.its), S)
end
@printf("%d limits, %d capacities, eps %.3g, share of the velocity kept %.3f\n", m, length(c0), q.set.eps, o); T = NamedTuple[]
y2 = way(q.kap[:, first_-2], (; x=copy(L.x), u=copy(L.u), p=copy(L.p))); y1 = way(q.kap[:, first_-1], y2); println("start there: ", y2.ok, " ", y1.ok); flush(stdout)
for j in first_:first_+count_-1
    global y1, y2; c = q.kap[:, j]; r = way(c, y1; keep=true); r.ok || (println("way $j not there"); break); ref = r.S[end]; g = q.set.r .* D; off(S) = [sqrt(mean(abs2, g .* (s .- ref))) for s in S]; row = Any[r.steps, r.its, off(r.S)]
    for a in (o, 1.0); f = clamp.((y1.u ./ y2.u) .^ a, 0.05, 20.0); u = y1.u .* f; z = way(c, (; x=y1.x .+ a .* (y1.x .- y2.x), u, p=1 ./ u); keep=true); push!(row, z.ok ? z.steps : 99, z.its, off(z.S)); end
    dz = (q.kap[:, j] .- q.kap[:, j-1]) ./ D; dz0 = (q.kap[:, j-1] .- q.kap[:, j-2]) ./ D; push!(T, (; a=row[1:3], b=row[4:6], c=row[7:9])); f3(v) = join([@sprintf("%.3f", x) for x in v[1:min(end, 5)]], " ")
    @printf("way %d: distance %.2f, left by the velocity %.2f | from the last centre %d steps %d iterations, off after each: %s | predicted (%.2f) %d, %d: %s | predicted (1) %d, %d: %s\n", j, norm(dz), norm(dz .- o .* dz0), row[1], row[2], f3(row[3]), o, row[4], row[5], f3(row[6]), row[7], row[8], f3(row[9])); flush(stdout); y2, y1 = y1, r
end
@printf("mean: last centre %.1f steps, %.0f iterations; predicted %.1f, %.0f; predicted with 1: %.1f, %.0f\n", mean(t.a[1] for t in T), mean(t.a[2] for t in T), mean(t.b[1] for t in T), mean(t.b[2] for t in T), mean(t.c[1] for t in T), mean(t.c[2] for t in T))
