# 27 §27.15: how hard the first rounds after a centre push each limit. At the centre c = A'(1/u); a round knows no barrier, so its middle moves by -M^-1 c / k, M = A' diag(1/u^2) A: the distance of limit a changes by the share -(1 + alpha) d_a / k, d = (A M^-1 c) / u.
# One solve. Limits with d_a near k / (1 + alpha) are overrun: the round is refused.
#   julia --project=. -t 4 theory/scripts/check_centre_drift.jl DATA.jls FACTOR RECORD.jls [k=39] [alpha=0.85] [tol=1e-4]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1)
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); k, al = num("k", "39"), num("alpha", "0.85")
d = deserialize(a[1]); d = merge(d, (; beta=parse(Float64, a[2]) .* d.beta)); q = deserialize(a[3]); c = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c, x0; merge(q.set, (; acc=num("tol", "1e-4")))..., w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; kind = F.R.sys.kind[pl.lperm]
z = BR.constants!(copy(F.a00), F, L.kap); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]; u = zeros(length(pl.a0)); BR.rows!(u, V.B, L.x, V.n); u .+= pl.a0; @printf("%d limits, distances found again to %.1e\n", length(u), maximum(abs, u ./ L.u .- 1)); flush(stdout)
BR.matrix!(V, 1 ./ u .^ 2); y = BR.solve(V, copy(pl.bc)); r = zeros(length(u)); BR.rows!(r, V.B, y, V.n); r ./= u
@printf("d = share of its distance a limit loses per round, times k: mean square %.2f, quantiles 1 %% %.1f, 50 %% %.2f, 99 %% %.1f, 99.99 %% %.1f, largest %.1f, smallest %.1f; %d iterations\n", mean(abs2, r), quantile(r, [0.01, 0.5, 0.99, 0.9999])..., maximum(r), minimum(r), V.its[end])
for (n, h) in (("alpha $al", k / (1 + al)), ("alpha 0", k)); @printf("  %-10s k %g: overrun for certain (d > %.0f) %d limits; within 3 deviations of it (d > %.0f) %d\n", n, k, h, count(>(h), r), h * (1 - 3 / sqrt(k)), count(>(h * (1 - 3 / sqrt(k))), r)); end
e = partialsortperm(r, 1:12; rev=true); println("  the hardest pushed: ", join([@sprintf("%s %.0f", kind[i], r[i]) for i in e], ", "))
n = Dict{Symbol,Int}(); for i in findall(>(0.5k / (1 + al)), r); n[Symbol(kind[i])] = get(n, Symbol(kind[i]), 0) + 1; end; println("  above half of the mark, by kind of limit: ", n)
