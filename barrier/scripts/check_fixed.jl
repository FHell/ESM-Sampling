# An independent check of the round sampler's means: plain Gibbs sampling of pi along directions fixed before the run (no r, no rounds, no tree
# levels). Directions: the columns of L^-T of three states, all of them drawn once per sweep. Uses `shift!`, tested alone against quadrature.
#   julia --project=. barrier/scripts/check_fixed.jl SYSTEM WEIGHTS K PASSES SWEEPS [SEED]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Statistics
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
let spec = ARGS[1], w = ARGS[2], k = parse(Float64, ARGS[3]), n = parse(Int, ARGS[4]), ns = parse(Int, ARGS[5])
    sd0 = length(ARGS) > 5 ? parse(Int, ARGS[6]) : 0                 # another seed for everything
    sys = make(spec); ref = BR.references(sys); P = BR.weigh(sys, w); pl = BR.Plan(P; order=sys.order); R = BR.Record(sys, pl, ref; nrand=5, perkind=0); zero_ = w == "zero"; nm = R.names
    rs = [BR.run_chain(sys, pl, R, ref.starts[s]; k=zero_ ? k : k .* P.b, n, seed=900 + s + 1000sd0, ntask=1, shift=zero_) for s in 1:2]
    A = BR.judge(nm, [r.X for r in rs]; burn=1000)
    dirs = Vector{Float64}[]
    for q in 1:3
        C = BR.Chain(pl, BR.coordinates(rs[1 + q % 2].C); k=8, seed=q + 1000sd0, store=true, ntask=1); BR.new_round!(C)
        for j in eachindex(C.x); v = zeros(length(C.x)); v[pl.S.perm[pl.S.first[j]:j]] .= C.W[pl.offw[j]+1:pl.offw[j+1]]; push!(dirs, v); end
    end
    zero_ || append!(dirs, BR.level_shifts(sys))
    Xs = map(1:2) do s
        C = BR.Chain(pl, BR.coordinates(rs[s].C); k=8, seed=50 + s + 1000sd0, shifts=dirs, ntask=1); X = zeros(length(nm) + 2, ns)
        for i in 1:ns; C.round = i; for q in eachindex(dirs); BR.shift!(C, q); end; i % 50 == 0 && BR.slack!(C.u, pl, C.x); BR.record!(@view(X[:, i]), R, C); end
        X
    end
    B = BR.judge(nm, Xs; burn=ns ÷ 10); worst = 0.0
    @printf("%s %s: rounds (k %g, 2 x %d passes) against fixed directions (2 x %d sweeps)\n", sys.name, w, k, n, ns)
    for (a, b) in zip(A, B)
        ea, eb = a.sd * sqrt(max(a.τ, 1) / (2n - 2000)), b.sd * sqrt(max(b.τ, 1) / (1.8ns)); z = (a.mean - b.mean) / sqrt(ea^2 + eb^2); worst = max(worst, abs(z))
        @printf("   %-26s %12.6g ± %-8.2g %12.6g ± %-8.2g z %+.1f   sd %.4g %.4g   tau %.0f passes, %.0f sweeps%s\n", a.name, a.mean, ea, b.mean, eb, z, a.sd, b.sd, a.τ, b.τ, b.flag)
    end
    @printf("   largest |z| of %d: %.1f\n", length(A), worst)
end
