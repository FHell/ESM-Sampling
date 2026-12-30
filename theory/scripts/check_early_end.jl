# Must a step of the capacities without rounds go all the way to the centre? Its force needs only the sums of the prices. 34 §34.12.
#   julia --project=. -t 8 theory/scripts/check_early_end.jl DATA.jls RECORD.jls FACTOR FIRST COUNT ZONES TOL
# For the recorded capacities of steps FIRST, FIRST + 1, ...: (1) the whole way from the last centre; the error of the force after every Newton step against its end, in widths: root mean square, largest, largest along the sum of a kind (sum over its capacities / root of their number);
# (2) the same capacities in a chain of its own whose ways end as soon as a Newton step changes the force by less than TOL (root mean square), 10 TOL (largest), 5 TOL (along a kind), and go on from where they were left; its error against (1). (3) from the last centre straight to the capacities 2 and 3 steps ahead: errors after 1, 2, 3 Newton steps.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"));
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); ZONES = parse(Int, ARGS[6]); TOL = parse(Float64, ARGS[7]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m); kind = F.R.sys.kind
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); sums(p, c) = BR.price_sums(L.F, byrow(p), c; L.big, L.small)[1]; g = q.set.r .* D
T_ = d.T; ms = m ÷ T_; A = F.R.sys.P.A; tr_ = [(a - 1) ÷ ms + 1 for a in 1:m]; tr = tr_[pl.lperm]; tc_ = [(r = nzrange(A, j); isempty(r) ? 1 : sort(tr_[A.rowval[r]])[(length(r)+1)÷2]) for j in axes(A, 2)]; tc = tc_[pl.S.perm]

ZONES > 0 && (V.K = BR.Cheap(V.C, F.R.sys, 4; zones=ZONES, dense=48, split=true, few=16, sums=true, zsums=true, forces=true)); car = [z.carrier for z in q.caps]; kinds = unique(car); W_ = haskey(q.law, :wall) ? q.law.wall : q.law.w
"error of the force in widths, by the measure g of today; along the sums of the kinds"
size_(e) = (sqrt(mean(abs2, e)), maximum(abs, e), maximum(abs(sum(e[car.==k])) / sqrt(count(==(k), car)) for k in kinds)); show_(z) = @sprintf("%.3f %.2f %.2f", z...)
function way(c, y; tol=0.0, most=60)
    at!(c); empty!(V.its); S = Vector{Float64}[]; f = g .* -expm1.(-c ./ W_)
    watch(i, s, p, off, b) = (push!(S, sums(p, c)); i >= most && return :now; tol == 0 && return nothing; i < 2 && return nothing; z = size_(f .* (S[end] .- S[end-1])); z[1] < tol && z[2] < 10tol && z[3] < 5tol ? :now : nothing)
    r = curve(V, one_, y.x, y.s, y.p; tol=0.1, dual=0.01, most=80, even=-0.3, guard=0.25, watch); return (; r..., S, f, its=sum(V.its), each=copy(V.its))
end
y1 = way(q.kap[:, first_-1], (; L.x, s=L.u, L.p)); println("start there: ", y1.ok); flush(stdout); y2 = y1; N = zeros(4)
for j in first_:first_+count_-1
    global y1, y2; c = q.kap[:, j]; r = way(c, y1); r.ok || (println("way $j not there"); break); err(z, i) = size_(r.f .* (z.S[i] .- r.S[end]))
    println("way $j: $(r.steps) steps, $(r.its) iterations; error after each: ", join([show_(err(r, i)) for i in 1:r.steps-1], " | ")); z = way(c, y2; tol=TOL); println("   ended early: $(z.steps) steps, $(z.its) iterations, error ", show_(err(z, z.steps)), z.ok ? "" : " NOT THERE"); N .+= (r.steps, r.its, z.steps, z.its)
    if j == first_; for a in 2:3; far = q.kap[:, j-1+a]; e = way(far, y1); n = way(far, y1; most=3); println("   $a steps ahead: whole way $(e.steps); error after 1, 2, 3: ", join([show_(size_(e.f .* (n.S[i] .- e.S[end]))) for i in 1:3], " | ")); end; end
    flush(stdout); y1 = r; y2 = z
end
@printf("mean: whole %.1f steps, %.0f iterations; ended early %.1f steps, %.0f iterations\n", N ./ count_...)
