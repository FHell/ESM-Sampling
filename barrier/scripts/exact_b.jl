# Mean cost of the b = 0 runs of B1 and B2 against the exact value (src/exact.jl).
#   julia --project=. -t 4 barrier/scripts/exact_b.jl SYSTEM M [FILE...]      SYSTEM as in stage_b.jl; M points of the level grid (ignored for steps).
#   The value jitters with M: compare several M. Season: +-0.01 MEUR at T = 256 (M 7200-19200), +-0.1 at T = 1024 (M 25600-51200);
#   short: 0.005 at T = 256 and M = 4800, growing with T
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(Threads.nthreads())
let p = split(ARGS[1], ":"), T = parse(Int, p[2]), beta = 2e-4 / 3
    sys = p[1] == "steps" ? BR.independent_steps(T) : BR.one_store(T; size=String(p[1])); ref = BR.references(sys); opt = BR.absolute_cost(sys, ref)
    ex = p[1] == "steps" ? BR.exact_cost_steps(T; beta) : first(BR.exact_cost_long(T; size=String(p[1]), beta, M=parse(Int, ARGS[2]), nc=1500))
    @printf("%s: LP %.4f MEUR; exact excess at b = 0: %.4f MEUR (M = %s)\n", sys.name, opt / 1e6, (ex - opt) / 1e6, ARGS[2])
    for f in ARGS[3:end]
        r = deserialize(f); X = [Float64.(x) for x in r.X]; J = BR.judge(r.names[1:1], X; burn=1000)[1]; n = sum(size(x, 2) - 1000 for x in X)
        se = J.sd * sqrt(max(J.τ, 1) / n); @printf("   %-45s excess %.4f +- %.4f MEUR, z %+.1f (tau %.1f)\n", basename(f), J.mean, se, (J.mean - (ex - opt) / 1e6) / se, J.τ)
    end
end
