# 27 §27.13: the search for a start (plain centre from an interior point, then passes with the leverages as weights, `volumetric` of barrier/src) with `curve` in place of the shortened steps.
#   julia --project=. -t 4 theory/scripts/check_curve_search.jl FIXED.jls factor=100 [passes=8] [fall=10,100] [ways=old,mix,new] [region=4] [acc=5e-2] [show=0] [m0=first products] [shrink=Inf] [len=1 or len=0.5,20: the first 20 steps of the plain centre at half length]      40 nodes daily: 1 to 2 minutes
# fall: by how much the products s p may fall per step on the way to 1; a step of `curve` each, without waiting for the centre in between. mix: today's way to the plain centre, `curve` in the passes only. The passes start from the last centre with p = w / s.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"))
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v)); show_ = get(o, "show", "0") == "1"
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); R = BR.real_system(d; burn=false); sys = BR.straight(R.sys); P = BR.weigh(sys, "zero"); passes = int("passes", "8")
C = BR.Chain(BR.LocalPlan(sys, P), BR.from_device(R, d.states[1], 1; inner=0.02); k=1, ntask=Threads.nthreads()); V = BR.Centring(C, sys; region=int("region", "4"), rel=num("acc", "5e-2"), lag=5, zones=0, own=0); pl = C.pl; m = length(pl.a0); x0 = copy(C.x)
s0 = zeros(m); BR.rows!(s0, V.B, x0, V.n); s0 .+= pl.a0; minimum(s0) > 0 || error("not inside"); println("$m limits"); flush(stdout)
le = parse.(Float64, split(get(o, "len", "1"), ",")); len(j) = length(le) == 1 || j <= le[2] ? le[1] : 1.0
function plain(fall)      # from s0 with products M, falling
    n = length(x0); D = zeros(n); BR.columns!(D, BR.absolute(V.B), 1 ./ s0, V.n); z = sort!([abs(pl.bc[j]) / D[j] for j in 1:n if pl.bc[j] != 0]); M = "m0" in keys(o) ? num("m0", "1") : max(1.0, z[ceil(Int, 0.9length(z))]); x, s, p, k = copy(x0), copy(s0), M ./ s0, 0; @printf("  products start at %.2g\n", M)
    while M > 1; M = max(1.0, M / fall); M == 1 && break; y = curve(V, fill(M, m), x, s, p; tol=0.3, dual=0.01, most=1, show=show_); k += y.steps; x, s, p = y.x, M ./ y.p, y.p; end
    y = curve(V, ones(m), x, s, p; tol=0.3, dual=0.01, most=int("most", "150"), show=show_, len, shrink=num("shrink", "Inf")); return (; y..., steps=y.steps + k)
end
function search(plain_, way)
    empty!(V.its); t0 = time(); y = plain_(); y.ok || return println("  the plain centre was not reached: $(y.steps) steps"); steps = [y.steps]; w = ones(m); c0 = dot(pl.bc, y.x)
    for i in 1:passes
        new = max.(BR.leverages(V, y.u, w; e=0.0, probes=8, key=i, seed=1), 1e-3); w = i == 1 ? new : i <= 3 ? sqrt.(w .* new) : w .+ (new .- w) ./ (i - 3); y = way(w, y); push!(steps, y.steps); println("  pass $i: $(y.steps) steps"); flush(stdout); y.ok || return println("  pass $i: not there after $(y.steps) steps")
    end
    @printf("  %d steps (%s), %d solves, %d iterations, %.1f s; cost of the plain centre %.6e, of the last %.6e, smallest distance %.2e\n", sum(steps), join(steps, " "), length(V.its), sum(V.its), time() - t0, c0, dot(pl.bc, y.x), minimum(y.u)); flush(stdout)
end
kinds = split(get(o, "ways", "old,new"), ",")
"old" in kinds && (println("today"); flush(stdout); search(() -> BR.plain_centre(V, x0, s0; tol=0.3, dual=0.01, most=600), (w, y) -> BR.weighted_centre(V, w, y.x, y.u, y.p; tol=0.3, dual=0.01, most=600)))
"mix" in kinds && (println("curve in the passes"); flush(stdout); search(() -> BR.plain_centre(V, x0, s0; tol=0.3, dual=0.01, most=600), (w, y) -> curve(V, w, y.x, y.u, w ./ y.u; tol=0.3, dual=0.01, most=60, show=show_)))
"new" in kinds && for f in parse.(Float64, split(get(o, "fall", "10,100"), ",")); println("curve, products fall by $f per step"); flush(stdout); search(() -> plain(f), (w, y) -> curve(V, w, y.x, y.u, w ./ y.u; tol=0.3, dual=0.01, most=100, show=show_)); end
