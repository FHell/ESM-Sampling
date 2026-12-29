# 27 §27.13: `check_centre_force.jl` for warmer centres. All products distance x price = M in place of 1: how well does the price there, with a constant and a slope learned per capacity, do for the price after the rounds?
# A warmer centre is reached sooner. Each level goes from its own last centre.
#   julia --project=. -t 16 theory/scripts/check_centre_levels.jl DATA.jls RECORD.jls OUT levels=1,2,4,8 factor=1 [first=201] [every=15] [most=100] [stop=0.1] [acc=5e-2] [from=0]
# Writes OUT_M.jls per level, as check_centre_force.jl does; read by check_centre_force_dump.jl and check_centre_force.py.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1)
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v))
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); q = deserialize(a[2]); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; stop = num("stop", "0.1")
x0 = (y = similar(q.state.x); y[pl0.S.perm] .= q.state.x; y); L = BR.LongSteps(F, c0, x0; merge(q.set, (; stop, acc=num("acc", "5e-2")))..., w=q.law.w, region=q.blocks); BR.restore!(L, q.state)
const V = L.V; const pl = L.G.C.pl; m = length(L.u); dual = min(0.01, stop); at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); sums(p, c) = (lam = zeros(m); lam[pl.lperm] .= p; BR.price_sums(L.F, lam, c; L.big, L.small)[1])
at = collect(int("first", "201")+int("from", "0"):int("every", "15"):size(q.kap, 2)-1)[1:min(end, int("most", "100"))]; k = length(q.caps); levels = parse.(Float64, split(get(o, "levels", "1,2,4,8"), ","))
C, H, st = Dict(M => zeros(k, 0) for M in levels), Dict{Float64,Any}(M => (x=L.x, u=L.u, p=L.p) for M in levels), Dict(M => Int[] for M in levels); D = isempty(q.law.direction) ? Float64.(q.widths[end][2]) : deserialize(q.law.direction).D
for (n, i) in enumerate(at)
    c = q.kap[:, i+1]; at!(c)
    for M in levels; h = H[M]; y = BR.weighted_centre(V, fill(M, m), h.x, h.u, h.p; tol=stop, dual, most=300); y.ok || error("no centre at $M, state $n"); H[M] = y; C[M] = [C[M] sums(y.p, c)]; push!(st[M], y.steps); end
    if n % 5 == 0 || n == length(at); w = at[1:n] .+ 1
        for M in levels; f = "$(a[3])_$(M == round(M) ? Int(M) : M).jls"; serialize(f * ".tmp", (; at=at[1:n], kap=q.kap[:, w], centre=C[M], rounds=Float64.(q.s[:, w]), noise=Float64.(q.noise[:, w]), w=Float64.(q.law.w), D, r=q.set.r, L.G.C.pl.P.beta, cost=[Float64(z.cost) for z in q.caps], carrier=[z.carrier for z in q.caps], steps=st[M])); mv(f * ".tmp", f; force=true); end
        println(n, " states, steps ", join(["$M: $(round(mean(st[M]); digits=1))" for M in levels], ", ")); flush(stdout)
    end
end
