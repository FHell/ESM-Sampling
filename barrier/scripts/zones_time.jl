# The coarse space of the conjugate gradients settled by time: the same rounds solved with several settings from the same states and random numbers, on one node, order rotating from round to round.
#   julia --project=. -t 32 barrier/scripts/zones_time.jl PROBLEM.jls RECORD.jls ROUNDS seed=N [blocks=OUT.jls] ZONES[:FEW[:MOST[:FORCES]]]...        RECORD: of stage_c.jl, whose blocks, tol, thin, kw and options of the solver are used; the chain goes on with the first setting
# FEW: blocks of at least so many stores have vectors of their own (16). MOST: blocks of at most so many stores, chosen from the state (`choose_blocks`, every = :pick, least of the record); 0: those of the record. FORCES: 1: the energies of the coarse chain by the forces (`forces` in cg.jl). blocks: the chosen ones are kept there, per MOST (blocks, steps). One round of each before the count. Per setting: vectors per step, iterations (median, largest), seconds per round and by part, lost rounds (unfinished or |log factor| > 1), accepted, memory of the coarse space and the blocks. Last lines: per round, for paired differences.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function main(a)
    seed = parse(Int, split(only(filter(startswith("seed="), a)), "=")[2]); N = parse(Int, a[3]); cases = [(z = parse.(Int, split(c, ":")); (z[1], get(z, 2, 16), get(z, 3, 0), get(z, 4, 0))) for c in a[4:end] if !occursin("=", c)]; keepb = filter(startswith("blocks="), a)
    d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; c = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x = similar(s.x); x[lp.pl.S.perm] .= s.x
    C = BR.Chain(lp, x; k=s.k, seed, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); lists = Dict{Int,Any}(0 => (; c.chosen.blocks, c.chosen.steps)); kw(z, few, most, forces=0) = (; forces=forces == 1, c.tol, region=lists[most].blocks, c.tiny, c.anew, c.soft, c.sums, zsums=c.split, c.split, zones=z, few)
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, g.thin, g.kw, cg=kw(cases[1][1], cases[1][2], 0));      # the blocks of the record first, to choose the others with
    G.z .= g.z; G.cg.ref .= c.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done)
    b = keep(); for most in sort(unique(getindex.(cases, 3))); most == 0 && continue; steps = Int[]; t = @elapsed (q = BR.choose_blocks(G, most; every=:pick, c.chosen.least, sys, steps)); back!(b); lists[most] = (; blocks=q, steps); @printf("most %d (%.0f s): %d blocks, the largest %s\n", most, t, length(q), join(first(sort(length.(q); rev=true), 12), " ")); flush(stdout); end
    isempty(keepb) || serialize(split(keepb[1], "="; limit=2)[2], lists)
    S = [i == 1 && q[3] == 0 ? G.cg : BR.CG(C, G.W, sys; kw(q...)...) for (i, q) in enumerate(cases)]; foreach(q -> q.ref .= c.ref, S); n = length(S)
    b = keep(); for q in S; G.cg = q; BR.step!(G); back!(b); end; foreach(q -> (q.time .= 0; q.P.coarse.time .= 0), S); its, ts, ok, lost, coarse = zeros(Int, N, n), zeros(N, n), falses(N, n), falses(N, n), zeros(2, n)
    println("$(basename(a[2])): $(length(C.x)) coordinates, $(C.ntask) threads, $N rounds"); flush(stdout)
    for i in 1:N
        b = keep(); after = b
        for j in circshift(1:n, i); back!(b); G.cg = S[j]; f = S[j].fails; GC.gc(false); ts[i, j] = @elapsed BR.step!(G); its[i, j] = S[j].its; ok[i, j] = G.last.ok; lost[i, j] = S[j].fails > f || abs(G.last.fix) > 1; coarse[:, j] .+= S[j].P.coarse.time; j == 1 && (after = keep()); end; back!(after)
    end
    for j in 1:n; p = S[j].time ./ N; q = coarse[:, j] ./ N; @printf("zones %3d few %2d most %3d forces %d: %3d vectors | iterations median %5.1f mean %5.1f largest %3d | %.2f s per round (error of the mean %.2f): set-up %.2f (coarse %.2f), products %.2f, preconditioner %.2f (coarse %.2f) | lost %d, accepted %d | %.2f GB\n", cases[j]..., S[j].P.coarse.r, median(its[:, j]), mean(its[:, j]), maximum(its[:, j]), mean(ts[:, j]), std(ts[:, j]) / sqrt(N), p[1], q[1], p[2], p[3], q[2], count(lost[:, j]), count(ok[:, j]), (Base.summarysize(S[j].P.coarse) + Base.summarysize(S[j].P.regions)) / 1e9); end; @printf("peak memory of the process %.1f GB\n", Sys.maxrss() / 1e9)
    for j in 1:n; println("zones:few:most ", join(cases[j], ":"), " iterations: ", join(its[:, j], " "), " | seconds: ", join(round.(ts[:, j]; digits=2), " "), " | lost: ", join(findall(lost[:, j]), " ")); end
end
main(ARGS)
