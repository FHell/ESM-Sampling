# Two ways to solve every round, from the same states (X38: theory/NEXT_EXPERIMENTS.md): the option split of the conjugate gradients (coarse vectors per block and zone) off and on. Which one goes first alternates from round to round, for the times.
#   julia --project=. -t 57 barrier/scripts/pair_split.jl PROBLEM.jls RECORD.jls BLOCKS.jls ROUNDS follow=on|off seed=N [tiny=off|on, for both] [zones=16] [few=16] [wide=N] [dump=DIR: the state before each solve that breaks off, at most 6]
# way=weight: instead of that, the threshold of tiny by weight (`soft` in cg.jl, X40) off and on, both with tiny and with split=off|on. dump: also states before a solve whose log factor is beyond 1.
# way=anew: at the stop of a solve on from f, if what was carried along has parted from it (`anew` in cg.jl, X41), off and at most 5 times; tiny and split as for weight.
# way=sums: row sums in the ring of a block of stores (`DenseRing`, X42) off and on; blocks of at least `dense` stores have one. soft=on, anew=on, sums=on: these options in both ways.
# way=zsums: row sums in the chain of the coarse vectors (X43) off and on, with split=on. way=forces: the energies of that chain by the forces off and on, both with row sums.
# follow: the way whose result the chain goes on with. RECORD: a record of stage_c.jl, whose tol, thin and kw are used. few: blocks of at least so many stores have vectors of their own; wide: so many vectors are factored by the dense ring.
# BLOCKS: a list of blocks, or "record": those of the record. One round of each before the count, so that no compilation is timed.
# Last lines: per way the sums that the rule needs, the stretches of rounds with broken solves (breaks at most 5 rounds apart belong together), the seconds by part, and the memory. Of the memory only the coarse space differs between the ways; the peak is the process's, with both.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
stretches(fin; gap=5) = (n = 0; last = -gap - 1; for i in findall(!, fin); i - last > gap && (n += 1); last = i; end; n)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[5:end]); all(in(("follow", "seed", "tiny", "zones", "few", "wide", "dump", "way", "split", "soft", "anew", "sums", "dense")), keys(o)) || error("options: $(join(keys(o), " "))"); choice(k, z) = (v = get(o, k, z); v == "on" ? true : v == "off" ? false : error("$k: on or off")); int(k, v) = parse(Int, get(o, k, "$v"))
    N = parse(Int, a[4]); follow = choice("follow", "") ? 2 : 1; tiny = choice("tiny", "off"); way = get(o, "way", "split"); way in ("split", "weight", "anew", "sums", "zsums", "forces") || error("way"); base = way != "split" && choice("split", "off"); soft, anew, sums = choice("soft", "off"), choice("anew", "off") ? 5 : 0, choice("sums", "off"); way in ("zsums", "forces") && !base && error("way=$way: split=on"); both = way == "forces"; dense = int("dense", 48); way == "split" || tiny || error("way=$way: tiny=on"); zones, few, wide = int("zones", 16), int("few", 16), int("wide", BR.WIDE)
    d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; PM = BR.PairMoves(lp.pl, sys.lines); region = a[3] == "record" ? g.cg.chosen.blocks : deserialize(a[3])
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, o["seed"]), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=get(g, :thin, 0.0), kw=get(g, :kw, 50.0), cg=(; g.cg.tol, region, zones, tiny, soft, anew, sums, zsums=both, split=base, few, wide, dense)); G.z .= g.z; G.cg.ref .= g.cg.ref
    S = [G.cg, BR.CG(C, G.W, sys; g.cg.tol, region, zones, tiny, soft=soft || way == "weight", sums=sums || way == "sums", zsums=both || way == "zsums", forces=both, dense, split=base || way == "split", few, wide, anew=way == "anew" ? 5 : anew)]; wrong = zeros(N, 2); steps = zeros(Int, 2); S[2].ref .= S[1].ref; its = zeros(Int, N, 2); fin = trues(N, 2); ok = falses(N, 2); ts = zeros(N, 2); parts = zeros(6, 2); kept = 0; b0 = 0
    println("state of round $(s.passes); $(length(region)) blocks, the largest $(join(first(sort(length.(region); rev=true), 8), " ")); tiny $tiny, thin $(get(g, :thin, 0.0)); coarse vectors per step $(S[1].P.coarse.r) and $(S[2].P.coarse.r)$(S[2].P.coarse.ring === nothing ? "" : ", dense ring"); $(C.ntask) threads"); flush(stdout)
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done)
    b = keep(); for j in 1:2; G.cg = S[j]; BR.step!(G); back!(b); end; foreach(q -> q.time .= 0, S)
    for i in 1:N
        b = keep(); after = b
        for j in (isodd(i) ? (1, 2) : (2, 1))
            back!(b); G.cg = S[j]; f = G.cg.fails; GC.gc(false); ts[i, j] = @elapsed BR.step!(G); its[i, j] = G.cg.its; fin[i, j] = G.cg.fails == f; ok[i, j] = G.last.ok; wrong[i, j] = G.last.fix; steps[j] += G.cg.P.again[1]; parts[5:6, j] .+= G.cg.P.coarse.time; j == follow && (after = keep())
        end; back!(after)
        all(fin[i, :]) && all(<=(1), abs.(wrong[i, :])) || (@printf("round %d: off %d %s log factor %.3g, on %d %s log factor %.3g\n", i, its[i, 1], fin[i, 1] ? "" : "BROKE", wrong[i, 1], its[i, 2], fin[i, 2] ? "" : "BROKE", wrong[i, 2]); kept < 6 && haskey(o, "dump") && (kept += 1; serialize(joinpath(o["dump"], "pair_$(o["follow"])_$i.jls"), b)))
        i % 25 == 0 && (println("round $i"); flush(stdout))
    end
    for j in 1:2; @printf("%s: iterations %d, accepted %d, |log factor| > 1 in %d (largest of the others %.3g), steps factored again per round %.1f, not finished %d in %d stretches, seconds %.1f; per accepted round %.2f iterations, %.3f s\n", ("off", "on")[j], sum(its[:, j]), count(ok[:, j]), count(>(1), abs.(wrong[:, j])), maximum(z -> z > 1 ? 0.0 : z, abs.(wrong[:, j])), steps[j] / N, count(!, fin[:, j]), stretches(fin[:, j]), sum(ts[:, j]), sum(its[:, j]) / count(ok[:, j]), sum(ts[:, j]) / count(ok[:, j])); end
    for j in 1:2; p = S[j].time ./ N; q = parts[5:6, j] ./ N; @printf("%s, seconds per round: set-up %.3f (of these the coarse space %.3f), products %.3f, preconditioner %.3f (of these the coarse space %.3f), noise and test %.3f; memory of the coarse space %.2f GB\n", ("off", "on")[j], p[1], q[1], p[2], p[3], q[2], p[4], Base.summarysize(S[j].P.coarse) / 1e9); end
    @printf("peak memory of the process %.1f GB\n", Sys.maxrss() / 1e9)
    println("forces: steps with the full products in the last round: ", S[1].P.coarse.lost[3], " and ", S[2].P.coarse.lost[3], " of ", lp.T)
    println("starts from f in all: ", S[1].turns, " and ", S[2].turns)
    for j in 1:2; println(("off", "on")[j], " iterations: ", join(its[:, j], " ")); println(("off", "on")[j], " accepted: ", join(Int.(ok[:, j]), "")); end
end
main(ARGS)
