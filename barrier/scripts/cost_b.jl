# What a round costs at every size: (a) factorisation, (b) one pass, split into the solves for the directions and the line draws, (c) bytes.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/cost_b.jl WEIGHTS K SYSTEM...      (systems as in stage_b.jl)
# The sampler with one pass per round stores no direction: w_j is solved from L when it is drawn, into one work vector per thread, and A w_j
# is computed from it (as many operations as solving level by level). Bytes "if stored" are what keeping W and A W would take.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Statistics
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
let w = ARGS[1], k = parse(Float64, ARGS[2])
    @printf("weights %s k %g, %d threads. ms: median of 15 rounds after 60; M = 1e6, multiply-adds; solves at 1 thread and draws at 1 thread are separate timings\n", w, k, Threads.nthreads())
    @printf("%-16s %8s %8s %6s | %9s %9s %9s | %9s %9s %9s %9s %9s %9s | %8s %8s %9s %9s\n", "system", "n", "m", "height", "factor M", "assem ms", "chol ms", "solve M", "draw M", "pass ms", "pass 1thr", "solve1 ms", "ns/solveop", "L MB", "tables MB", "stored MB", "Gamma ms")
    for spec in ARGS[3:end]
        sys = make(spec); P = BR.weigh(sys, w); pl = BR.Plan(P; order=sys.order); S = pl.S; ref = BR.references(sys)
        C = BR.Chain(pl, ref.starts[2]; k=w == "zero" ? k : k / 2 .* P.b, shifts=w == "zero" ? BR.level_shifts(sys) : Vector{Float64}[]); for _ in 1:60; BR.step!(C, 1); end
        for q in C.work; q.terms = 0; end
        ga = Float64[]; fa = Float64[]; pa = Float64[]
        for _ in 1:15; t0 = copy(C.time); BR.step!(C, 1); d = C.time .- t0; push!(ga, d[1]); push!(fa, d[2]); push!(pa, d[3]); end
        terms = sum(q.terms for q in C.work) / 15
        Q = C.work[1]; solve() = for j in eachindex(C.x); BR.direction!(Q.w, 0, Q.d, 0, pl, C.Lx, j); end
        solve(); ts = median([@elapsed solve() for _ in 1:5])
        C1 = BR.Chain(pl, BR.coordinates(C); k=w == "zero" ? k : k / 2 .* P.b, ntask=1); BR.step!(C1, 1); C1.time .= 0; for _ in 1:5; BR.step!(C1, 1); end; p1 = C1.time[3] / 5
        ta = median([@elapsed BR.assemble!(C) for _ in 1:5]); BR.factor!(C); o = BR.op_counts(S); sv = sum(float(S.depth[S.Li[p]]) for p in eachindex(S.Li)) + sum((pl.lb[j] - pl.la[j] + 1) for j in eachindex(C.x)) * mean(diff(pl.Ap))
        MB = 8 / 1e6; tables = (length(S.Li) + length(S.Rj) * 2 + length(pl.asm) + 2length(pl.Ai) + 3 * length(pl.a0) + 10 * length(C.x)) * MB
        @printf("%-16s %8d %8d %6d | %9.3g %9.3g %9.3g | %9.3g %9.3g %9.3g %9.3g %9.3g %9.2f | %8.3g %8.3g %9.3g %9.2g\n", sys.name, length(C.x), length(C.u), BR.height(S), o.factor / 1e6, 1e3ta, 1e3 * (median(fa) - ta),
                sv / 1e6, terms / 1e6, 1e3 * median(pa), 1e3p1, 1e3ts, 1e9ts / sv, 2 * length(S.Li) * MB, tables, (pl.offw[end] + pl.offd[end]) * MB, 1e3 * median(ga)); flush(stdout)
    end
end
