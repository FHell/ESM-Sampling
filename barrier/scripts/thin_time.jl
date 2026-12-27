# Seconds per round of two arms on one node, in turn (E78, X34 "Next": the nodes of a campaign differ by a third): each arm goes on from its own record with its own blocks, thin and kw.
#   julia --project=. -t 32 barrier/scripts/thin_time.jl PROBLEM.jls RECORD1.jls RECORD2.jls [rounds=50] [turn=10] [zones=16] [solver=record|now]
# solver=now: with all that stage_c.jl has on by itself for new hourly runs (tiny, anew, soft, sums, split, zsums, forces) in both arms, in place of what the records have.
# One round of each arm first, not counted (compilation); then turns of `turn` rounds, the order changing from turn to turn, until each has `rounds`. Last lines: per arm mean and median seconds, iterations; the ratio 2 / 1 of the means.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function arm(lp, sys, PM, s, seed, zones, now)
    g = s.gauss; x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, x0; k=s.k, seed, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, g.thin, g.kw, cg=(; g.cg.tol, region=g.cg.chosen.blocks, zones, tiny=now || get(g.cg, :tiny, false), anew=now ? 5 : get(g.cg, :anew, 0), soft=now || get(g.cg, :soft, false), sums=now || get(g.cg, :sums, false), zsums=now || get(g.cg, :zsums, false), forces=now || get(g.cg, :forces, false), split=now || get(g.cg, :split, false), few=get(g.cg, :few, 16))); G.z .= g.z; G.cg.ref .= g.cg.ref; G
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); num(k, v) = parse(Int, get(o, k, v)); N, turn, zones = num("rounds", "50"), num("turn", "10"), num("zones", "16"); d = deserialize(a[1])
    R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); S = deserialize.(a[2:3]); G = [arm(lp, sys, PM, S[j], 2, zones, get(o, "solver", "record") == "now") for j in 1:2]
    ts = [Float64[], Float64[]]; its = [Int[], Int[]]; ok = [0, 0]; foreach(BR.step!, G)
    for q in 1:cld(N, turn), j in (isodd(q) ? (1, 2) : (2, 1)); GC.gc(); for _ in 1:turn; push!(ts[j], @elapsed BR.step!(G[j])); push!(its[j], G[j].cg.its); ok[j] += G[j].last.ok; end; @printf("turn %d, arm %d: %.2f s per round\n", q, j, mean(ts[j][end-turn+1:end])); flush(stdout); end
    for j in 1:2; @printf("arm %d (thin %g kw %g, record of %d rounds): %d rounds, %.3f s per round, median %.3f; iterations %.1f; accepted %.2f\n", j, S[j].gauss.thin, S[j].gauss.kw, S[j].passes, length(ts[j]), mean(ts[j]), median(ts[j]), mean(its[j]), ok[j] / length(ts[j])); end
    @printf("ratio of the means, arm 2 / arm 1: %.3f; threads %d, node %s\n", mean(ts[2]) / mean(ts[1]), Threads.nthreads(), gethostname())
end
main(ARGS)
