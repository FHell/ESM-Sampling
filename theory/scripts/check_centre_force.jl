# 27 §27.12: does the price at the centre, plus a slowly varying correction, do for the price after the rounds? From a record of capacity_steps.jl: at every `every`-th step the capacities are set again, the centre is
# found from the last one, and its price sums are kept beside those the chain used there (mean of its rounds). No rounds. For the CPU, 16 to 32 cores: 40 nodes daily about 3 s per state, 256 nodes 30 s.
#   julia --project=. -t 16 theory/scripts/check_centre_force.jl DATA.jls RECORD.jls OUT.jls factor=1 [first=201] [every=15] [most=100] [stop=0.3] [acc=5e-2] [from=0]      from: begin at first + from (another part of the states)
# OUT: (; at, kap, centre, rounds, noise, w, D, r, beta, cost, carrier, seconds, steps): price sums in 1/MW, columns = states; noise: of one round. Kept every 5 states. Read by check_centre_force.py.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1)
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v))
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); q = deserialize(a[2]); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl
x0 = (y = similar(q.state.x); y[pl.S.perm] .= q.state.x; y); set = merge(q.set, (; stop=num("stop", "0.3"), acc=num("acc", "5e-2"))); L = BR.LongSteps(F, c0, x0; set..., w=q.law.w, region=q.blocks); BR.restore!(L, q.state)
at = collect(int("first", "201")+int("from", "0"):int("every", "15"):size(q.kap, 2)-1)[1:min(end, int("most", "100"))]; k = length(q.caps); C, S, N, Z = (zeros(k, 0) for _ in 1:4); sec, st = Float64[], Int[]
for (n, i) in enumerate(at)
    c = q.kap[:, i+1]; t = @elapsed j = BR.jump!(L, c); lam = zeros(length(L.p)); lam[L.G.C.pl.lperm] .= L.p; s = BR.price_sums(L.F, lam, c; L.big, L.small)[1]
    global C, S, N, Z = [C s], [S Float64.(q.s[:, i+1])], [N Float64.(q.noise[:, i+1])], [Z c]; push!(sec, t); push!(st, j.steps)
    if n % 5 == 0 || n == length(at); D = isempty(q.law.direction) ? Float64.(q.widths[end][2]) : deserialize(q.law.direction).D; serialize(a[3] * ".tmp", (; at=at[1:n], kap=Z, centre=C, rounds=S, noise=N, w=Float64.(q.law.w), D, r=q.set.r, L.G.C.pl.P.beta, cost=[Float64(z.cost) for z in q.caps], carrier=[z.carrier for z in q.caps], seconds=sec, steps=st)); mv(a[3] * ".tmp", a[3]; force=true)
        @printf("%d states, %.1f s each, %.0f steps of the centre\n", n, mean(sec), mean(st)); flush(stdout); end
end
