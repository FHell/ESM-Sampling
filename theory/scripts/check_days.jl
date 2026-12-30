# The way to the next centre with steps of their own for the few time steps that hold it up (curve_days.jl), against today's. 34 §34.9. Counts only.
#   julia --project=. -t 8 theory/scripts/check_days.jl DATA.jls RECORD.jls FACTOR FIRST COUNT [variants=1,2,3,4]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl")); include(joinpath(@__DIR__, "curve_days.jl"))
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m); kind = F.R.sys.kind
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); sums(p, c) = BR.price_sums(L.F, byrow(p), c; L.big, L.small)[1]; g = q.set.r .* D
T_ = d.T; ms = m ÷ T_; A = F.R.sys.P.A; tr_ = [(a - 1) ÷ ms + 1 for a in 1:m]; tr = tr_[pl.lperm]; tc_ = [(r = nzrange(A, j); isempty(r) ? 1 : sort(tr_[A.rowval[r]])[(length(r)+1)÷2]) for j in axes(A, 2)]; tc = tc_[pl.S.perm]
stand(S) = something(findfirst(i -> i > 1 && (e = g .* (S[i] .- S[i-1]); sqrt(mean(abs2, e)) < 0.02 && maximum(abs, e) < 0.2), eachindex(S)), length(S))
function way(c, y; days=nothing)
    at!(c); empty!(V.its); S = Vector{Float64}[]; w = (i, s, p, off, b) -> (push!(S, sums(p, c)); nothing); r = days === nothing ? (; curve(V, one_, y.x, y.u, y.p; tol=0.1, dual=0.01, most=60, even=-0.3, guard=0.25, watch=w)..., own=Tuple{Int,Int}[]) : curve_days(V, one_, y.x, y.u, y.p, tr, tc, T_; tol=0.1, dual=0.01, days..., watch=w); return (; r..., its=sum(V.its), S)
end
VAR = (nothing, (; wide=1), (; wide=3), (; wide=1, few=0.1, most_of=0.8)); NAMES = ("today", "few 3 %, 1 beside", "3 beside", "few 10 %, 0.8 of W, 1 beside"); PICK = length(ARGS) > 5 ? parse.(Int, split(ARGS[6], ",")) : eachindex(VAR); H = [NTuple{4,Float64}[] for _ in NAMES]
y1 = way(q.kap[:, first_-1], (; L.x, L.u, L.p)); println("start there: ", y1.ok); flush(stdout)
for j in first_:first_+count_-1
    global y1; c = q.kap[:, j]; r = way(c, y1); r.ok || (println("way $j not there"); break); println("way $j")
    for (n, v) in enumerate(VAR); n in PICK || continue; z = n == 1 ? r : way(c, y1; days=v); more = sum(a * b for (a, b) in z.own; init=0) / T_; push!(H[n], (z.steps, z.its, stand(z.S), more)); @printf("   %-30s %d full steps%s, %d iterations, sums stand after %d, end off %.4f; own (time steps, steps): %s = %.2f full steps\n", NAMES[n], z.steps, z.ok ? "" : " NOT THERE", z.its, stand(z.S), sqrt(mean(abs2, g .* (z.S[end] .- r.S[end]))), join(z.own, " "), more); flush(stdout); end
    y1 = r
end
for (n, v) in zip(NAMES, H); isempty(v) || @printf("mean, %s: %.1f full steps, %.0f iterations, sums stand after %.1f, own steps worth %.2f\n", n, (mean(getindex.(v, k)) for k in 1:4)...); end
