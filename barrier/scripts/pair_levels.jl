# Every round solved twice from the same state with the same random numbers: today's conjugate gradients and those on the levels alone (`levels` in src/cg.jl; E80, rule in docs/barrier_test.md). Which goes first alternates.
#   julia --project=. -t 32 barrier/scripts/pair_levels.jl PROBLEM.jls RECORD.jls ROUNDS [follow=off|on] [seed=2] [zones=16] [blocks=record|new|FILE] [solver=record|now|daily] [thin=Z,KW]
# follow: the way whose result the chain goes on with. solver=now: tiny, anew, soft, sums, split, zsums, forces as stage_c.jl has them for new hourly runs; daily: as there from 1 000 nodes on at steps above 3 hours (the same without split, zsums, forces); else as in the record. blocks, thin: as in thin_time.jl; FILE: a list of blocks.
# One round of each first, not counted (compilation). Per round: iterations, what was refused, and the size of the error of f left (sqrt of z.R / c in units of tol, z one more use of the preconditioner on the true residual),
# and the distance of the two f in the norm of M, in units of tol; both outside the clock. Last lines: what the rule needs, and the seconds by part.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
const WAYS = ("today", "levels")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("follow", "seed", "zones", "blocks", "solver", "thin")), keys(o)) || error("options: $(join(keys(o), " "))"); N = parse(Int, a[3]); follow = Dict("off" => 1, "on" => 2)[get(o, "follow", "off")]; way = get(o, "solver", "record"); way in ("record", "now", "daily") || error("solver"); now = way != "record"; fine = way != "daily"; zones = parse(Int, get(o, "zones", "16"))
    d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (Float64(get(g, :thin, 0.0)), Float64(get(g, :kw, 50.0))); on(k) = now || get(q, k, false)
    cg(region, levels=false) = (; q.tol, region, zones, tiny=on(:tiny), anew=now ? 5 : get(q, :anew, 0), soft=on(:soft), sums=on(:sums), zsums=fine && on(:zsums), forces=fine && on(:forces), split=fine && on(:split), few=get(q, :few, 16), levels)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); bl = get(o, "blocks", "record"); blocks = bl in ("record", "new") ? (haskey(q, :chosen) ? q.chosen.blocks : q.region) : deserialize(bl)
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks)); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    bl == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks)...)); S = [G.cg, BR.CG(C, G.W, sys; cg(blocks, true)...)]; foreach(X -> X.ref .= q.ref, S); L = S[2].levels; B = S[1].P.coarse
    println("state of round $(s.passes); $(BR.block_line(blocks isa Vector ? blocks : [1:X.tree.b for X in S[1].P.regions])); coarse vectors $(B === nothing ? 0 : B.r); thin $thin kw $kw; tol $(q.tol); options $(cg(0)); $(C.ntask) threads, node $(gethostname())"); flush(stdout)
    for j in 1:2; G.cg = S[j]; BR.step!(G); back!(b); end; for X in S; X.time .= 0; X.fails = X.turns = 0; end; L.again = L.more = 0; for k in keys(L.falls); L.falls[k] = 0; end
    its = zeros(Int, N, 2); fin = trues(N, 2); ok = falses(N, 2); ts = zeros(N, 2); fix = zeros(N, 2); err = zeros(N, 2); seen = zeros(N); apart = zeros(N); parts = zeros(5); start = zeros(2); bytes = zeros(2); secs = Vector{Float64}[]; line = ""; c = 1 + (1 - G.alpha) / (1 + G.alpha)
    for i in 1:N
        b = keep(); after = b; again = L.again
        for j in (isodd(i) ? (1, 2) : (2, 1))
            back!(b); X = G.cg = S[j]; f = X.fails; GC.gc(false); ts[i, j] = @elapsed BR.step!(G); its[i, j] = X.its; fin[i, j] = X.fails == f; ok[i, j] = G.last.ok; fix[i, j] = G.last.fix; j == follow && (after = keep()); j == 2 && (parts .+= L.time; seen[i] = sqrt(max(L.error, 0.0)) / X.tol)
            j == 1 && B !== nothing && (start .+= B.time); BR.precondition!(X.z, X.P, C, X.R); err[i, j] = sqrt(max(dot(X.z, X.R) / c, 0.0)) / X.tol
        end
        X = S[2]; X.z .= S[1].f .- X.f; BR.rowsw!(X.d, X, G.W, X.z, C.ntask); apart[i] = sqrt(c * BR.energy(X, C.r, C.q, X.d, C.ntask)) / X.tol; i == N && (secs = [copy(X.time) for X in S]; line = BR.levels_line(L)); i == N && for j in 1:2; bytes[j] = @allocated(BR.answer!(S[j], C, G.W, G.S.k, 1 / (c - 1))) / S[j].its; end; back!(after)
        @printf("round %d: iterations %d %d, seconds %.2f %.2f, accepted %d %d, log factor %.3g %.3g, error left / tol %.2g %.2g (at the last repair step %.2g), apart / tol %.2g%s%s\n", i, its[i, :]..., ts[i, :]..., ok[i, :]..., fix[i, :]..., err[i, :]..., seen[i], apart[i], all(fin[i, :]) ? "" : ", NOT FINISHED $(join(WAYS[.!fin[i, :]], " and "))", (L.again > again ? ", started again $(L.again - again)" : "") * (L.why === :none ? "" : ", FELL BACK: $(L.why)")); flush(stdout)
    end
    for j in 1:2; p = secs[j] ./ N; @printf("%-6s: iterations %.1f (largest %d), refused %d of %d, not finished %d, |log factor| > 1 in %d; %.3f s per round, median %.3f; set-up %.3f, products and vectors %.3f, preconditioner %.3f, noise and test %.3f, rest %.3f; error left / tol: median %.2g, largest %.2g\n", WAYS[j], mean(its[:, j]), maximum(its[:, j]), count(!, ok[:, j]), N, count(!, fin[:, j]), count(>(1), abs.(fix[:, j])), mean(ts[:, j]), median(ts[:, j]), p..., mean(ts[:, j]) - sum(p), median(err[:, j]), maximum(err[:, j])); end
    println("levels: ", line); @printf("levels, seconds per round: blocks %.3f, coarse chain %.3f, products with S %.3f, vectors %.3f, start and end %.3f | today: coarse chain in the solve %.3f\n", (parts ./ N)..., start[2] / N)
    p = [sum(secs[j][2:3]) for j in 1:2]; ne = xor.(ok[:, 1], ok[:, 2]); @printf("ratios levels / today: iterations %.3f, seconds per round %.3f, of the solves %.3f; refused %+.1f points, rounds judged differently %d (levels alone refused %d); apart / tol: median %.2g, largest %.2g\n", sum(its[:, 2]) / sum(its[:, 1]), sum(ts[:, 2]) / sum(ts[:, 1]), p[2] / p[1], 100 * (count(ok[:, 1]) - count(ok[:, 2])) / N, count(ne), count(ok[:, 1] .& .!ok[:, 2]), median(apart), maximum(apart))
    @printf("allocated by a solve, per iteration (last round once more): %.0f and %.0f kB on %d threads\n", (bytes ./ 1e3)..., C.ntask)
    @printf("memory of the levels' arrays %.2f GB; peak of the process %.1f GB\n", Base.summarysize(L) / 1e9, Sys.maxrss() / 1e9)
end
main(ARGS)
