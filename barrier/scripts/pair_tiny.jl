# Two ways to solve every round, from the same states (X36, second test: theory/NEXT_EXPERIMENTS.md): the option tiny of the conjugate gradients off and on. Which one goes first alternates from round to round, for the times.
#   julia --project=. -t 57 barrier/scripts/pair_tiny.jl PROBLEM.jls RECORD.jls BLOCKS.jls ROUNDS follow=on|off seed=N [zones=16] [dump=DIR: the state before each solve that breaks off, at most 6]
# follow: the way whose result the chain goes on with. RECORD: a record of stage_c.jl. One round of each before the count, so that no compilation is timed.
# Last lines: per way the sums that the rule needs, and the stretches of rounds with broken solves (breaks at most 5 rounds apart belong together).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
stretches(fin; gap=5) = (n = 0; last = -gap - 1; for i in findall(!, fin); i - last > gap && (n += 1); last = i; end; n)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[5:end]); N = parse(Int, a[4]); follow = o["follow"] == "on" ? 2 : o["follow"] == "off" ? 1 : error("follow"); zones = parse(Int, get(o, "zones", "16"))
    d, s = deserialize(a[1]), deserialize(a[2]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; PM = BR.PairMoves(lp.pl, sys.lines); region = deserialize(a[3]); println("state of round ", s.passes)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, o["seed"]), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=s.gauss.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; s.gauss.cg.tol, region, zones)); G.z .= s.gauss.z; G.cg.ref .= s.gauss.cg.ref
    S = [G.cg, BR.CG(C, G.W, sys; s.gauss.cg.tol, region, zones, tiny=true)]; S[2].ref .= S[1].ref; its = zeros(Int, N, 2); fin = trues(N, 2); ok = falses(N, 2); ts = zeros(N, 2); kept = 0
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done)
    b = keep(); for j in 1:2; G.cg = S[j]; BR.step!(G); back!(b); end
    for i in 1:N
        b = keep(); after = b; for j in (isodd(i) ? (1, 2) : (2, 1)); back!(b); G.cg = S[j]; f = G.cg.fails; GC.gc(false); ts[i, j] = @elapsed BR.step!(G); its[i, j] = G.cg.its; fin[i, j] = G.cg.fails == f; ok[i, j] = G.last.ok; j == follow && (after = keep()); end; back!(after)
        all(fin[i, :]) || (@printf("round %d: off %d %s, on %d %s\n", i, its[i, 1], fin[i, 1] ? "" : "BROKE", its[i, 2], fin[i, 2] ? "" : "BROKE"); kept < 6 && haskey(o, "dump") && (kept += 1; serialize(joinpath(o["dump"], "pair_$(o["follow"])_$i.jls"), b)))
        i % 25 == 0 && (println("round $i"); flush(stdout))
    end
    for j in 1:2; @printf("%s: iterations %d, accepted %d, not finished %d in %d stretches, seconds %.1f; per accepted round %.2f iterations, %.3f s\n", ("off", "on")[j], sum(its[:, j]), count(ok[:, j]), count(!, fin[:, j]), stretches(fin[:, j]), sum(ts[:, j]), sum(its[:, j]) / count(ok[:, j]), sum(ts[:, j]) / count(ok[:, j])); end
    for j in 1:2; println(("off", "on")[j], " iterations: ", join(its[:, j], " ")); println(("off", "on")[j], " accepted: ", join(Int.(ok[:, j]), "")); end
end
main(ARGS)
