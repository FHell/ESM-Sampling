# 27 §27.15: do the prices of the rounds arrive sooner from a colder centre (all products distance x price = M < 1)? At one state of a run: the centre at M, then ROUNDS rounds from it for each seed; price sums of every capacity in every round.
#   julia --project=. -t 32 theory/scripts/check_cold_start.jl DATA.jls RECORD.jls OUT M=0.3 factor=20.9 [seeds=12] [rounds=60] [short=0] [k=, alpha= those of the record]
# short=N: in the first N rounds a round that would pass a limit is not refused but shortened to 0.9 of the way to it. That is no exact round; it only brings the state to where the law is, and the exact rounds that follow forget it.
# OUT.jls: S (capacities x rounds x seeds), centre, ok. Read by check_cold_start_judge.jl OUT_1 OUT_2 …
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v)); M, R, J = num("M", "1"), int("rounds", "60"), int("seeds", "12")
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); q = deserialize(a[2]); c = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
set = merge(q.set, (; acc=5e-2)); "alpha" in keys(o) && (set = merge(set, (; alpha=num("alpha", "0.85")))); "k" in keys(o) && (set = merge(set, (; k=num("k", "35")))); L = BR.LongSteps(F, c, x0; set..., w=q.law.w, region=q.blocks); BR.restore!(L, q.state)
V, G = L.V, L.G; C, pl = G.C, G.C.pl; m, n = length(L.u), length(q.caps); z = BR.constants!(copy(F.a00), F, L.kap); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]; sums(p) = (lam = zeros(m); lam[pl.lperm] .= p; BR.price_sums(F, lam, L.kap; L.big, L.small)[1])
t = @elapsed y = M == 1 ? (; L.x, L.u, L.p, steps=0, ok=true) : curve(V, fill(M, m), L.x, L.u, M ./ L.u; tol=0.1, dual=0.01); y.ok || error("no centre at $M"); @printf("%d limits; centre at %g: %d steps, %.0f s\n", m, M, y.steps, t); flush(stdout); L.x, L.u, L.p = y.x, y.u, y.p
short = int("short", "0"); cut_ = zeros(Int, J)
function shorten!()      # after a refused round: the same way, but only so far that every limit keeps a tenth of its distance
    d_ = view(G.cg.d, 1:m); th = 1.0; @inbounds for a in 1:m; d_[a] < 0 && (th = min(th, -0.9 * C.u[a] / d_[a])); end
    G.w .*= th; @inbounds for a in 1:m; G.un[a] = C.u[a] + th * d_[a]; G.tn[a] = BR.drawn(G, a) ? G.t[a] * G.un[a] / C.u[a] : G.t[a]; end; BR.take!(G); return th
end
S, ok = zeros(n, R, J), zeros(Bool, R, J)
for j in 1:J
    C.round = (1 << 40) + j * (1 << 20); BR.to_centre!(L); for i in 1:R; S[:, i, j] .= BR.price_round!(L)[1]; ok[i, j] = G.last.ok; !G.last.ok && i <= short && (shorten!(); cut_[j] += 1); end
    serialize(a[3] * ".jls", (; S=S[:, :, 1:j], ok=ok[:, 1:j], centre=sums(L.p), M, kap=L.kap, cost=pl.P.beta .* F.K, r=L.r, D=isempty(q.law.direction) ? Float64.(q.widths[end][2]) : deserialize(q.law.direction).D, carrier=[z.carrier for z in q.caps])); @printf("seed %d: accepted %.2f, shortened %d\n", j, mean(ok[:, j]), cut_[j]); flush(stdout)
end
