# Every round solved from the same state with the same random numbers by several coarse spaces of the solver: labels of their own for the first M of `slow_stores` (src/cg.jl; theory/NEXT_EXPERIMENTS.md, X48), other numbers of zones.
#   julia --project=. -t 32 barrier/scripts/pair_own.jl PROBLEM.jls RECORD.jls ROUNDS ways=16:0,16:16,16:32,4:64 [seed=2] [blocks=record|new] [thin=Z,KW] [learn=4]
# ways: zones:M; the first is today's, by whose result the chain goes on. The stores are learned in `learn` rounds for every number of zones in use, without own labels, from which the state goes back. The order of the ways turns by one from round to round. One round of each first, not counted.
# The other options as in the chains at 3 hours and finer (tiny=on).
# Per round and way: iterations, seconds, accepted (1 or 0), log factor. "*": started again, "!": left to today's solver on all coordinates.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("ways", "seed", "blocks", "thin", "learn")), keys(o)) || error("options: $(join(keys(o), " "))"); N = parse(Int, a[3]); ways = [Tuple(parse.(Int, split(w, ":"))) for w in split(o["ways"], ",")]; ways[1][2] == 0 || error("ways: first today's, ZONES:0")
    d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (Float64(get(g, :thin, 0.0)), Float64(get(g, :kw, 50.0))); fine = d.dt <= 3
    cg(region, zones, alone=Int[]) = (; q.tol, region, zones, tiny=true, anew=5, soft=true, sums=true, zsums=fine || !isempty(alone), forces=fine || !isempty(alone), split=fine || !isempty(alone), few=get(q, :few, 16), levels=true, alone)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); blocks = haskey(q, :chosen) ? q.chosen.blocks : q.region
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks, ways[1][1])); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    get(o, "blocks", "record") == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks, ways[1][1])...); G.cg.ref .= q.ref)
    println("state of round $(s.passes); $(BR.block_line(blocks isa Vector ? blocks : [1:X.tree.b for X in G.cg.P.regions])); thin $thin kw $kw; tol $(q.tol); options $(cg(0, ways[1][1])); $(C.ntask) threads, node $(gethostname())"); flush(stdout)
    real_ = findall(>(1e-6), d.ks); first_ = G.cg; learned = Dict{Int,Any}(); BR.step!(G); back!(b)      # real_: numbers of the problem's stores with a size
    for z in unique(w[1] for w in ways if w[2] > 0)      # with fewer zones other stores are slow: learned with the zones they are used with
        z == ways[1][1] || (G.cg = BR.CG(C, G.W, sys; cg(blocks, z)...); G.cg.ref .= q.ref); t = @elapsed Q = learned[z] = BR.slow_stores(G; rounds=parse(Int, get(o, "learn", "4"))); back!(b); G.cg = first_
        @printf("%d zones, learned in %.0f s: %d slow directions, smallest value %.2g; share of the first %s\n", z, t, Q.seen, Q.least, join((@sprintf("%d: %.2f", m, sum(Q.shares[1:min(m, end)])) for m in (4, 8, 16, 32, 64, 96, 128)), ", ")); Q.seen == 0 && return println("no slow directions")
        length(real_) == length(sys.lines) && println("   stores (node, hours, share): ", join((@sprintf("%d, %.0f, %.3f", d.snode[real_[Q.stores[j]]], d.h[real_[Q.stores[j]]], Q.shares[j]) for j in 1:min(16, length(Q.stores))), "; ")); flush(stdout)
    end
    X = [first_; [BR.CG(C, G.W, sys; cg(blocks, z, m == 0 ? Int[] : learned[z].stores[1:min(m, end)])...) for (z, m) in ways[2:end]]]; n = length(X); foreach(x -> x.ref .= q.ref, X); name(j) = "$(ways[j][1]):$(ways[j][2])"
    for x in X; G.cg = x; BR.step!(G); back!(b); x.time .= 0; x.fails = 0; x.levels.again = x.levels.more = 0; for k in keys(x.levels.falls); x.levels.falls[k] = 0; end; end; its = zeros(Int, N, n); ts = zeros(N, n); ok = falses(N, n); fix = zeros(N, n); parts = zeros(5, n)
    for i in 1:N
        b = keep(); after = b; marks = fill("", n)
        for l in 1:n
            j = mod1(l + i, n); back!(b); x = G.cg = X[j]; L = x.levels; again = L.again; GC.gc(false); ts[i, j] = @elapsed BR.step!(G); its[i, j] = x.its; ok[i, j] = G.last.ok; fix[i, j] = G.last.fix; parts[:, j] .+= L.time; j == 1 && (after = keep()); marks[j] = (L.again > again ? "*" : "") * (L.why === :none ? "" : "!")
        end
        back!(after); println("round $i: ", join((@sprintf("%s %d%s, %.2f, %d, %.2g", name(j), its[i, j], marks[j], ts[i, j], ok[i, j], fix[i, j]) for j in 1:n), "; ")); flush(stdout)
    end
    for j in 1:n
        x = X[j]; @printf("%-7s: %d coarse vectors, iterations %.1f (largest %d), over the first %.3f; %.3f s per round, over the first %.3f; refused %d of %d, |log factor| > 1 in %d, median %.2g; started again %d, fell back %d; s per round: set-up %.3f, blocks %.3f, coarse chain %.3f, products with S %.3f, vectors %.3f, start and end %.3f\n", name(j), x.P.coarse.r,
            mean(its[:, j]), maximum(its[:, j]), sum(its[:, j]) / sum(its[:, 1]), mean(ts[:, j]), sum(ts[:, j]) / sum(ts[:, 1]), count(!, ok[:, j]), N, count(>(1), abs.(fix[:, j])), median(abs.(fix[:, j])), x.levels.again, sum(values(x.levels.falls)), x.time[1] / N, (parts[:, j] ./ N)...)
    end
    @printf("peak of the process %.1f GB\n", Sys.maxrss() / 1e9)
end
main(ARGS)
