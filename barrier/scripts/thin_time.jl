# Seconds per round of two arms on one node, in turn (E78, X34 "Next": the nodes of a campaign differ by a third): each arm goes on from its own record with its own blocks, thin and kw.
#   julia --project=. -t 32 barrier/scripts/thin_time.jl PROBLEM.jls RECORD1.jls RECORD2.jls [rounds=50] [turn=10] [zones=16] [solver=record|now] [blocks=record|new] [thin=Z,KW]
# thin=Z,KW: arm 2 with these in place of its own; RECORD2 may then be RECORD1 again (X39c).
# blocks=new: the blocks are chosen again from each record's state, with its own `most` and `least` (`choose_blocks`, every = :pick).
# solver=now: with all that stage_c.jl has on by itself for new hourly runs (tiny, anew, soft, sums, split, zsums, forces) in both arms, in place of what the records have.
# One round of each arm first, not counted (compilation); then turns of `turn` rounds, the order changing from turn to turn, until each has `rounds`. Last lines: per arm mean and median seconds, iterations, the seconds by part; the ratio 2 / 1 of the means.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function arm(lp, sys, PM, s, seed, zones, now, new, thin=nothing)
    g = s.gauss; x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, x0; k=s.k, seed, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    cg(region) = (; g.cg.tol, region, zones, tiny=now || get(g.cg, :tiny, false), anew=now ? 5 : get(g.cg, :anew, 0), soft=now || get(g.cg, :soft, false), sums=now || get(g.cg, :sums, false), zsums=now || get(g.cg, :zsums, false), forces=now || get(g.cg, :forces, false), split=now || get(g.cg, :split, false), few=get(g.cg, :few, 16))
    q = g.cg.chosen; G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=thin === nothing ? g.thin : thin[1], kw=thin === nothing ? g.kw : thin[2], cg=cg(q.blocks)); G.z .= g.z; G.cg.ref .= g.cg.ref
    if new                                                 # the choice moves the chain: back to the record after it
        b = (copy(C.x), copy(C.u), copy(G.z), C.round, copy(C.r), copy(G.t), G.done); bl = BR.choose_blocks(G, q.most; every=:pick, least=get(q, :least, 0.02), sys)
        C.x .= b[1]; C.u .= b[2]; G.z .= b[3]; C.round = b[4]; C.r .= b[5]; G.t .= b[6]; G.done = b[7]; G.cg = BR.CG(C, G.W, sys; cg(bl)...); G.cg.ref .= g.cg.ref
    end
    G
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); num(k, v) = parse(Int, get(o, k, v)); N, turn, zones = num("rounds", "50"), num("turn", "10"), num("zones", "16"); d = deserialize(a[1])
    R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); S = deserialize.(a[2:3]); G = [arm(lp, sys, PM, S[j], 2, zones, get(o, "solver", "record") == "now", get(o, "blocks", "record") == "new", j == 2 && haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : nothing) for j in 1:2]
    ts = [Float64[], Float64[]]; its = [Int[], Int[]]; ok = [0, 0]; foreach(BR.step!, G); parts = zeros(11, 2); lost = zeros(3, 2)
    clock(H) = [H.time[1]; H.cg.time[1:4]]; at = clock.(G)      # the times of the preconditioner itself are those of one round
    for q in 1:cld(N, turn), j in (isodd(q) ? (1, 2) : (2, 1)); GC.gc(); for _ in 1:turn; push!(ts[j], @elapsed BR.step!(G[j])); push!(its[j], G[j].cg.its); ok[j] += G[j].last.ok; parts[6:8, j] .+= G[j].cg.P.time[1:3]; G[j].cg.P.coarse === nothing || (parts[9:10, j] .+= G[j].cg.P.coarse.time[1:2]; n_ = length(G[j].cg.P.coarse.lost); lost[1:n_, j] .+= G[j].cg.P.coarse.lost); end; @printf("turn %d, arm %d: %.2f s per round\n", q, j, mean(ts[j][end-turn+1:end])); flush(stdout); end
    for j in 1:2; @printf("arm %d (thin %g kw %g, record of %d rounds): %d rounds, %.3f s per round, median %.3f; iterations %.1f; accepted %.2f\n", j, (j == 2 && haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (S[j].gauss.thin, S[j].gauss.kw))..., S[j].passes, length(ts[j]), mean(ts[j]), median(ts[j]), mean(its[j]), ok[j] / length(ts[j])); end
    for j in 1:2; parts[1:5, j] .= clock(G[j]) .- at[j]; p = parts[:, j] ./ length(ts[j]); m = mean(its[j]); n = sort(length.(G[j].cg.P.regions .|> (q -> 1:q.tree.b)); rev=true)
        @printf("arm %d, seconds per round: limits, shifts and draws of the auxiliaries %.3f | set-up %.3f (steps' factors %.3f, blocks' energies %.3f, blocks' factors %.3f, coarse chain %.3f) | products %.3f, %.2f ms per iteration | preconditioner %.3f, %.2f ms per iteration (coarse chain %.3f) | noise and test %.3f | rest %.3f\n", j, p[1], p[2], p[6], p[7], p[8], p[9], p[3], 1e3p[3] / m, p[4], 1e3p[4] / m, p[10], p[5], mean(ts[j]) - sum(p[1:5]))
        @printf("arm %d, coarse chain per round: pivots that lost digits %.1f, stiff steps %.1f, steps with full products %.1f of %d\n", j, (lost[:, j] ./ length(ts[j]))..., d.T)
        @printf("arm %d: %d blocks, the largest %s; %d vectors of the coarse chain per step\n", j, length(n), join(first(n, 12), " "), G[j].cg.P.coarse === nothing ? 0 : G[j].cg.P.coarse.r); end
    @printf("ratio of the means, arm 2 / arm 1: %.3f; threads %d, node %s\n", mean(ts[2]) / mean(ts[1]), Threads.nthreads(), gethostname())
end
main(ARGS)
