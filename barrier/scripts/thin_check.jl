# The margin of the rule for implied store limits, tried from the last state of a run (E77, theory/NEXT_EXPERIMENTS.md, end of X34): ROUNDS further rounds with the blocks of the run and thin, kw as given.
#   julia --project=. -t 32 barrier/scripts/thin_check.jl PROBLEM.jls RECORD.jls ROUNDS THIN KW [seed=2] [zones=16] [tiny=off: on = few limits with tiny rooms as a correction (X36)] [dump=DIR: the state before each solve that breaks off, at most 8]
# Per round: accepted, limits outside, iterations, log of the residual's factor, solve finished. Missed: the solve finished and 1 to 5 limits outside.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf; const BR = Barrier; BLAS.set_num_threads(1)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[6:end]); d, s = deserialize(a[1]), deserialize(a[2]); N, thin, kw = parse(Int, a[3]), parse(Float64, a[4]), parse(Float64, a[5]); g = s.gauss
    R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; PM = BR.PairMoves(lp.pl, sys.lines)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=(; g.cg.tol, region=g.cg.chosen.blocks, zones=parse(Int, get(o, "zones", "16")), tiny=get(o, "tiny", "off") == "on")); G.z .= g.z; G.cg.ref .= g.cg.ref
    log = NamedTuple[]; caps = again = 0; share = zeros(length(G.thin.count)); kept = 0; t0 = time()
    for i in 1:N
        x, z = copy(C.x), copy(G.z); before = G.cg.fails; BR.step!(G); l = G.last; fin = G.cg.fails == before; push!(log, (; l.ok, l.outside, its=G.cg.its, l.fix, fin)); share .+= G.thin.count; caps += BR.capped(G.cg.P); again += G.cg.P.again[1]
        fin || @printf("round %d: solve broke off, %d iterations, fix %.3g, outside %d; again %s\n", i, G.cg.its, l.fix, l.outside, G.cg.P.again)
        fin || kept >= 8 || !haskey(o, "dump") || (kept += 1; serialize(joinpath(o["dump"], "broke_z$(a[4])_$i.jls"), (; x, z, u=copy(C.u), round=i, thin, kw, G.cg.its, l.fix, ref=copy(G.cg.ref))))
        i % 20 == 0 && (@printf("round %d, %.2f s per round\n", i, (time() - t0) / i); flush(stdout))
    end
    fin = filter(l -> l.fin, log); sh(f, L) = count(f, L) / length(L)
    @printf("thin %s kw %s, %d rounds: refused %.3f; solves broken off %.3f, of these after at most 5 iterations %d; finished and 1 to 5 limits outside %.3f of all rounds; iterations of finished solves, mean %.1f\n", a[4], a[5], N, sh(l -> !l.ok, log), 1 - length(fin) / N, count(l -> !l.fin && l.its <= 5, log), count(l -> 1 <= l.outside <= 5, fin) / N, sum(l -> l.its, fin) / length(fin))
    get(o, "tiny", "off") == "on" && @printf("per round %.1f steps with capped limits, %.1f limits in all\n", again / N, caps / N)
    @printf("level limits with a variable: %.4f of all\n", sum(share) / N / (2lp.T * length(share)))
end
main(ARGS)
