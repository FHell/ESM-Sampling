# 27 §27.15: which limits refuse the rounds after a centre? As check_cold_start.jl, but for every refused round the limits that would be passed: kind, time step and place, t, distance now and at the centre, distance proposed.
#   julia --project=. -t 32 theory/scripts/check_refusals.jl DATA.jls RECORD.jls factor=20.9 [M=1] [seeds=6] [rounds=12] [k=] [alpha=]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v)); M, R, J = num("M", "1"), int("rounds", "12"), int("seeds", "6")
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); q = deserialize(a[2]); c = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
set = merge(q.set, (; acc=5e-2)); "alpha" in keys(o) && (set = merge(set, (; alpha=num("alpha", "0.85")))); "k" in keys(o) && (set = merge(set, (; k=num("k", "35")))); L = BR.LongSteps(F, c, x0; set..., w=q.law.w, region=q.blocks); BR.restore!(L, q.state)
V, G = L.V, L.G; C, pl = G.C, G.C.pl; m, n = length(L.u), length(q.caps); z = BR.constants!(copy(F.a00), F, L.kap); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]; sums(p) = (lam = zeros(m); lam[pl.lperm] .= p; BR.price_sums(F, lam, L.kap; L.big, L.small)[1])
t = @elapsed y = M == 1 ? (; L.x, L.u, L.p, steps=0, ok=true) : curve(V, fill(M, m), L.x, L.u, M ./ L.u; tol=0.1, dual=0.01); y.ok || error("no centre at $M"); @printf("%d limits; centre at %g: %d steps, %.0f s\n", m, M, y.steps, t); flush(stdout); L.x, L.u, L.p = y.x, y.u, y.p
kind = F.R.sys.kind[pl.lperm]; ms = length(F.R.sys.kind) ÷ d.T; who(a) = (b = pl.lperm[a]; (mod1(b, ms), (b - 1) ÷ ms + 1)); tally = Dict{Tuple{Int,Int},Int}(); K = Dict{String,Int}(); total = 0; other = 0
for j in 1:J
    C.round = (1 << 40) + j * (1 << 20); BR.to_centre!(L); uc = copy(C.u)
    for i in 1:R
        BR.price_round!(L); G.last.ok && continue; global total += 1; bad = findall(<=(0), G.un); isempty(bad) && (global other += 1; @printf("seed %d round %2d: no limit passed; walls %d, log ratio %.2f, kink %.2f, residual %.2f\n", j, i, G.last.hit, G.last.logw, G.last.kink, G.last.fix); continue)
        for a in bad[1:min(end, 3)]; w = who(a); tally[w] = get(tally, w, 0) + 1; K[string(kind[a])] = get(K, string(kind[a]), 0) + 1
            @printf("seed %d round %2d: %-18s place %4d step %3d: t %.2f, distance %.3g MW (at the centre %.3g), proposed %.3g; change in deviations of the round %.1f\n", j, i, kind[a], w[1], w[2], G.t[a], C.u[a], uc[a], G.un[a], sqrt(set.k) * G.t[a] / C.u[a] * (G.un[a] - C.u[a]) / sqrt(1 - set.alpha^2)); end; flush(stdout)
    end
end
println("$total of $(R * J) refused, $other without a passed limit; limits seen more than once: ", count(>(1), values(tally)), " of ", length(tally), ", the same one at most ", isempty(tally) ? 0 : maximum(values(tally)), " times; kinds: ", K)
