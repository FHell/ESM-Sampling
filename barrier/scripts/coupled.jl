# E62 (X15 of theory/NEXT_EXPERIMENTS.md, theory/25): do two chains of the Gaussian rounds from the starts A and B meet, in every coordinate, when both use the same random
# numbers? Real 40 nodes x 24 h, form without burning. After a warm-up of its own for each chain (its rounds are not in the 400) both get the same seed and round counter.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/coupled.jl SEED [k=34] [alpha=0.85] [rounds=400] [warm=tilt:20|damped:N|line:N] [every=10] [form=net|burn] [data=FILE] [dir=DIR]
#                                                               [spread=FILE.states.f32,FILE.states.f32] [solver=full|cg] [tol=0.1] [region=4] [starts=A,B] [pairs=N]
# solver=cg: the rounds without the factor of the year (src/cg.jl, E64); the warm-up keeps the old factor. Both chains are then made anew from their states, with the same first
# scores and ONE fixed state `ref` for the start of all solves, the middle of the two; it is saved. starts=A,A: a check, the chains must stay equal bit by bit, else an error.
# warm: damped:N: N damped rounds (`damped!`, src/gauss.jl) from the far starts themselves, the same N for both; at 40 nodes 300 are not enough (E61). tilt:N: the same from the
# centres of two costs tilted in opposite directions (`tilted`, `centre!`), as in theory/25. line:N: N rounds of line draws, k = 4, as in H40.
# Equal numbers: every generator is keyed by seed, round and what it is for (t, noise, test, walls, each shift), so its numbers do not depend on what others used. Within a
# generator the count is fixed, except where a draw is repeated or left out because of round-off or an empty interval; the pairs therefore get a generator each
# (`own`, src/pairs.jl), otherwise one such case would shift all later pairs of the node in that round.
# pairs=N: the pairs in time only in the first N rounds, a test whether they keep the chains apart; the shift of whole levels stays.
# Distance: difference over the spread (standard deviation) of the coordinate, or of the limit's distance, in the recorded states of H36 (form=burn: of H35; both starts, every 6th state).
# Every `every` rounds: root mean square and median per kind, the largest, the ten largest with kind, node, step. Written to DIR/coupled_s<seed>.jls, the text to stdout.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
const RUNS = "/p/tmp/hellmann/esm/runs/"; const SPREAD = Dict(true => "H36/H36-n40_t24-4144707_%i/snapshot_C_%s_k4_np1_s1netL99", false => "H35/H35-n40_t24-4144282_%i/snapshot_C_%s_k4_np1_s1L99")      # net or not
"kind, node and step of every coordinate"
function coordinate_names(R)
    d = R.d; n = BR.ncoord(R.sys.P); kind = fill("", n); node = zeros(Int, n); step = zeros(Int, n)
    put(M, k, w) = for t in axes(M, 2), i in axes(M, 1); j = M[i, t]; j > 0 && (kind[j] = k(i); node[j] = w(i); step[j] = t); end
    put(R.idx.theta, i -> "angle", identity); put(R.idx.link, i -> "link flow", i -> d.lbus0[i]); put(R.idx.shed, i -> "shed", identity); put(R.idx.unit, i -> "output $(d.ucar[R.units[i]])", i -> d.unode[R.units[i]])
    put(R.idx.lev, i -> "level $(d.scar[R.stores[i]])", i -> d.snode[R.stores[i]]); put(R.idx.ch, i -> "charge $(d.scar[R.stores[i]])", i -> d.snode[R.stores[i]])
    return kind, node, step
end
"the same of every limit: the c-th limit of a kind in a step belongs to the c-th line (link, unit, store) of that kind; dump branches: node 0"
function limit_names(R)
    d = R.d; K = string.(R.sys.kind); ms = length(K) ÷ d.T; seen = Dict{String,Int}(); node = zeros(Int, ms)
    for a in 1:ms
        c = seen[K[a]] = get(seen, K[a], 0) + 1; q = split(K[a], "_")
        node[a] = K[a] == "line" ? d.bus0[cld(c, 2)] : K[a] == "link" ? d.lbus0[cld(c, 2)] : K[a] in ("shed", "dump") ? c : K[a] == "dump_branch" ? 0 :
                  q[1] in ("level", "charge", "release") ? d.snode[[s for s in R.stores if d.scar[s] == q[2]][c]] : d.unode[[u for u in R.units if d.ucar[u] == q[1]][c]]
    end
    return K, repeat(node, d.T), repeat(1:d.T; inner=ms)
end
"standard deviations of all coordinates and all distances over kept states"
function spreads(P, files, stride)
    n = BR.ncoord(P); m = 0; sx, qx = zeros(n), zeros(n); su, qu = zeros(BR.nlimit(P)), zeros(BR.nlimit(P)); y = zeros(Float32, n); x0 = zeros(0); u0 = zeros(0)
    for f in files
        filesize(f) % 4n == 0 || error("$f: states of another system")
        open(f) do io
            for i in 0:stride:filesize(f)÷4n-1
                seek(io, 4n * i); read!(io, y); x = Float64.(y); u = BR.slacks(P, x); m == 0 && (x0 = x; u0 = u); x -= x0; u -= u0      # differences from the first: less round-off
                sx .+= x; qx .+= x .^ 2; su .+= u; qu .+= u .^ 2; m += 1
            end
        end
    end
    return sqrt.(max.(qx ./ m .- (sx ./ m) .^ 2, 0)), sqrt.(max.(qu ./ m .- (su ./ m) .^ 2, 0)), m
end
function report(io, r, what, D, kinds, node, step, groups)
    o = partialsortperm(D, 1:10; rev=true); rows = [(k, sqrt(mean(abs2, @view D[g])), median(@view D[g]), maximum(@view D[g])) for (k, g) in groups]
    @printf(io, "round %4d %-12s rms %.3g median %.3g largest %.3g | per kind rms/median: %s\n", r, what, sqrt(mean(abs2, D)), median(D), D[o[1]], join((@sprintf("%s %.2g/%.2g", a, b, c) for (a, b, c, _) in rows), ", "))
    println(io, "      ten largest: ", join((@sprintf("%s node %d step %d: %.2g", kinds[i], node[i], step[i], D[i]) for i in o), "; ")); flush(io)
    return (; round=r, what, rms=sqrt(mean(abs2, D)), median=median(D), largest=D[o[1]], rows, top=[(kinds[i], node[i], step[i], D[i]) for i in o])
end
function main(args)
    args = filter(z -> !endswith(z, ".toml"), args)          # hpc/run.sh puts the configuration first
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); seed = parse(Int, args[1]); k, al = parse.(Float64, (opt("k", "34"), opt("alpha", "0.85"))); n, every = parse.(Int, (opt("rounds", "400"), opt("every", "10")))
    way, nw = split(opt("warm", "tilt:20"), ":"); nw = parse(Int, nw); way in ("line", "damped", "tilt") || error("warm"); net = opt("form", "net") == "net"; dir = opt("dir", "/p/tmp/hellmann/esm/runs/E62"); mkpath(dir)
    cgs = opt("solver", "full") == "cg"; opt("solver", "full") in ("full", "cg") || error("solver"); tol, region = parse(Float64, opt("tol", "0.1")), parse(Int, opt("region", "4")); starts = split(opt("starts", "A,B"), ","); same = starts[1] == starts[2]
    d = deserialize(opt("data", "/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls")); R = BR.real_system(d; burn=!net); sys = R.sys; P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys)
    sx, su, ns = spreads(P, split(opt("spread", join((RUNS * replace(SPREAD[net], "%i" => i, "%s" => s) * "_n40_t24.states.f32" for (i, s) in ((1, "A"), (2, "B"))), ",")), ","), 6)
    X, U = coordinate_names(R), limit_names(R); by(K) = [(q, findall(==(q), K)) for q in unique(K)]; gx, gu = by(X[1]), by(U[1]); @printf("spread from %d states; smallest: coordinate %.2g, distance %.2g\n", ns, minimum(sx), minimum(su)); all(>(0), sx) && all(>(0), su) || error("a coordinate without spread")
    G = map(Tuple(starts)) do s
        c = s == "A" ? 1 : s == "B" ? 3 : error("start $s"); x0 = BR.from_device(R, d.states[1], c; inner=0.02); t0 = time()
        if way == "line"                                   # line draws, k = 4, as H40; the numbers of A and B differ here
            lp = BR.LocalPlan(sys, P); W = BR.Chain(lp, x0; k=4, seed=100seed + c + 50, shifts=sh); PW = BR.PairMoves(lp.pl, sys.lines); for _ in 1:nw; BR.pairs!(W, PW); BR.step!(W, 1); end; x0 = BR.coordinates(W)
        end
        G = BR.Gauss(BR.Chain(pl, x0; k, seed=1000 + seed, shifts=sh); alpha=al, lines=reduce(vcat, PM.groups)); way == "tilt" && @printf("centre of the tilted cost: %d Newton steps, decrement^2 %.1e\n", BR.centre!(G.C, BR.tilted(R, s == "A" ? 1 : -1))...)
        calm = way != "line" ? [BR.damped!(G).calm for _ in 1:nw] : Bool[]
        @printf("start %s: warm-up %s, %d rounds, %.0f s%s\n", s, way, nw, time() - t0, isempty(calm) ? "" : @sprintf("; the last 5 without shortening: %s", all(calm[max(1, end - 4):end]))); flush(stdout); G
    end
    ref = Float64[]
    if cgs
        lp = BR.LocalPlan(sys, P); PM = BR.PairMoves(lp.pl, sys.lines); xs = [BR.coordinates(g.C) for g in G]; ref = (xs[1] .+ xs[2]) ./ 2
        G = map(x -> BR.Gauss(BR.Chain(lp, x; k, seed=1000 + seed, shifts=sh); alpha=al, lines=reduce(vcat, PM.groups), sys, cg=(; tol, region)), Tuple(xs)); foreach(g -> g.cg.ref .= ref[lp.pl.S.perm], G)
    end
    its = zeros(Int, 2, cgs ? n : 0); fix = zeros(2, cgs ? n : 0); outside = zeros(Int, 2, n)
    A, B = G; hist = NamedTuple[]; acc = zeros(Bool, 2, n)
    look(r) = (push!(hist, report(stdout, r, "coordinates", abs.(BR.coordinates(A.C) .- BR.coordinates(B.C)) ./ sx, X..., gx)); push!(hist, report(stdout, r, "distances", abs.(BR.distances(A.C) .- BR.distances(B.C)) ./ su, U..., gu)))
    save_() = serialize(joinpath(dir, "coupled_s$seed.jls"), (; seed, k, alpha=al, way, nw, hist, acc, solver=cgs ? "cg" : "full", tol, region, ref, its, fix, outside, x=(BR.coordinates(A.C), BR.coordinates(B.C)), sx, su))
    npairs = parse(Int, opt("pairs", "$n")); look(0); t0 = time()
    for r in 1:n
        for (i, g) in enumerate(G); r <= npairs && BR.pairs!(g.C, PM; own=true); acc[i, r] = BR.step!(g); outside[i, r] = g.last.outside; cgs && (its[i, r] = g.cg.its; fix[i, r] = g.last.fix); end
        A.C.round == B.C.round || error("the counters differ"); same && !(A.C.x == B.C.x && A.C.u == B.C.u && A.t == B.t && A.z == B.z) && error("round $r: chains from one start differ"); r % every == 0 && look(r); r % 100 == 0 && save_()
    end
    save_(); one = findall(r -> acc[1, r] != acc[2, r], 1:n)
    @printf("%d rounds, %.2f s per round of both; accepted A %.3f, B %.3f; only one of the two accepted in %d rounds: %s\n", n, (time() - t0) / n, mean(acc[1, :]), mean(acc[2, :]), length(one), join(one, " "))
    @printf("refused with a limit below 0: A %d, B %d; for another reason: A %d, B %d\n", (count(r -> !acc[i, r] && outside[i, r] > 0, 1:n) for i in 1:2)..., (count(r -> !acc[i, r] && outside[i, r] == 0, 1:n) for i in 1:2)...)
    cgs && @printf("iterations %.1f, largest %d, gave up %d; |log of the residual's factor|, 99 %%: %.2g\n", mean(its), maximum(its), A.cg.fails + B.cg.fails, quantile(vec(abs.(fix)), 0.99))
    same && println("chains from one start: equal bit by bit after $n rounds")
end
main(ARGS)
