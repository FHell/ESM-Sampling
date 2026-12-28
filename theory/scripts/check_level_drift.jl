# X46 (theory/NEXT_EXPERIMENTS.md): where the solve on the levels loses digits. The chain of a pair of E80 is followed with the solve on the levels (follow=on; the other solve does not enter it), and in the rounds named by at=
# the same system is solved in several ways, each from the same state with the same numbers, the noise perturbed by 1e-13 of itself. Arguments as barrier/scripts/pair_levels.jl, then at=5,6 tries=3 chain=recursion|direct (the form the chain goes on with).
# BARRIER_CODE: a copy of the code whose cg.jl has the switches REFINE (more solves with the step's factor in a product), DIRECT (the second product of the whole direction), REPLACE (residual made of f every n-th iteration), FLUX = 2 (own part and flows of the residual apart), TWO (today's solver with two solves in place of three). BELOW (a further solve only in steps with a pivot below it). ways=1,8,9: only these. dump=PREFIX: the state before each round of at= is kept; load=FILE: start there. coarse=double: the coarse chain in double in all these ways (DOUBLE); as built it is in single.
include(joinpath(ENV["BARRIER_CODE"], "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("follow", "seed", "zones", "blocks", "solver", "thin", "at", "tries", "chain", "ways", "dump", "load", "coarse")), keys(o)) || error("options: $(join(keys(o), " "))"); N = parse(Int, a[3]); follow = Dict("off" => 1, "on" => 2)[get(o, "follow", "off")]; way = get(o, "solver", "record"); way in ("record", "now", "daily") || error("solver"); now = way != "record"; fine = way != "daily"; zones = parse(Int, get(o, "zones", "16"))
    d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (Float64(get(g, :thin, 0.0)), Float64(get(g, :kw, 50.0))); on(k) = now || get(q, k, false)
    cg(region, levels=false) = (; q.tol, region, zones, tiny=on(:tiny), anew=now ? 5 : get(q, :anew, 0), soft=on(:soft), sums=on(:sums), zsums=fine && on(:zsums), forces=fine && on(:forces), split=fine && on(:split), few=get(q, :few, 16), levels)
    C = BR.Chain(lp, x0; k=s.k, seed=parse(Int, get(o, "seed", "2")), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); bl = get(o, "blocks", "record"); blocks = bl in ("record", "new") ? (haskey(q, :chosen) ? q.chosen.blocks : q.region) : deserialize(bl)
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=cg(blocks)); G.z .= g.z; G.cg.ref .= q.ref
    keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep()
    bl == "new" && (blocks = BR.choose_blocks(G, q.chosen.most; every=:pick, least=get(q.chosen, :least, 0.02), sys); back!(b); G.cg = BR.CG(C, G.W, sys; cg(blocks)...)); S = [G.cg, BR.CG(C, G.W, sys; cg(blocks, true)...)]; foreach(X -> X.ref .= q.ref, S); L = S[2].levels; B = S[1].P.coarse
    println("state of round $(s.passes); $(BR.block_line(blocks isa Vector ? blocks : [1:X.tree.b for X in S[1].P.regions])); coarse vectors $(B === nothing ? 0 : B.r); thin $thin kw $kw; tol $(q.tol); options $(cg(0)); $(C.ntask) threads, node $(gethostname())"); flush(stdout)
    for j in 1:2; G.cg = S[j]; BR.step!(G); back!(b); end; for X in S; X.time .= 0; X.fails = X.turns = 0; end; L.again = L.more = 0; for k in keys(L.falls); L.falls[k] = 0; end
    at = parse.(Int, split(get(o, "at", "5"), ",")); tries = parse(Int, get(o, "tries", "3")); X = G.cg = S[2]; c = 1 + (1 - G.alpha) / (1 + G.alpha); kap = (1 + G.alpha) / (1 - G.alpha)
    BR.ON[] = BitSet(L.on)
    set(d, r, n, x=0, v=0.0) = (isdefined(BR, :BELOW) && (BR.BELOW[] = v); BR.DIRECT[] = d; BR.REFINE[] = r; BR.REPLACE[] = n; isdefined(BR, :FLUX) && (BR.FLUX[] = x))
    gap(f, g, Y) = (Y.z .= f .- g; BR.rowsw!(Y.d, Y, G.W, Y.z, C.ntask); sqrt(c * BR.energy(Y, C.r, C.q, Y.d, C.ntask)) / Y.tol)
    ways = ["recursion" => (false, 0, 0), "direct" => (true, 0, 0), "recursion, refined" => (false, 1, 0), "direct, refined" => (true, 1, 0), "recursion, residual from f every 10" => (false, 0, 10), "every 25" => (false, 0, 25), "refined, every 25" => (false, 1, 25), "flows apart" => (false, 0, 0, 2), "flows apart, refined" => (false, 1, 0, 2), "today with two solves" => (false, 0, 0, 3), ("flows apart, refined where a pivot is below $v" => (false, 0, 0, 2, v) for v in (1e-8, 1e-7, 1e-6, 1e-5))...]
    get(o, "coarse", "single") == "double" && (BR.DOUBLE[] = true)
    haskey(o, "ways") && (ways = ways[parse.(Int, split(o["ways"], ","))])
    from = haskey(o, "load") ? (b = deserialize(o["load"]); back!(b.b); b.i) : 1
    for i in from:maximum(at)
        i in at && haskey(o, "dump") && serialize("$(o["dump"])_$i.jls", (; b=keep(), i))
        set(get(o, "chain", "recursion") == "direct", 0, 0); b = keep(); BR.step!(G); after = keep(); @printf("round %d: %d iterations, again %d, accepted %d\n", i, X.its, L.again, G.last.ok); flush(stdout); i in at || continue
        back!(b); Y = G.cg = S[1]; BR.step!(G); n0 = Y.its; s0 = copy(Y.s); @printf("  today: %d iterations\n", n0); its0 = Int[]; Y.s .= s0; old = Y.tol; Y.tol = old / 100; BR.answer!(Y, C, G.W, G.S.k, kap); exact = copy(Y.f); Y.tol = old; @printf("  a hundred times more exactly: %d iterations\n", Y.its)
        for k in 1:tries; Y.s .= s0 .* (1 .+ 1e-13 .* randn(Xoshiro(k), length(s0))); BR.answer!(Y, C, G.W, G.S.k, kap); push!(its0, Y.its); end; println("  today, perturbed: ", its0, @sprintf("; error / tol %.2g", gap(Y.f, exact, Y)))
        back!(b); G.cg = X; BR.step!(G)                   # the factors and weights of this round in X as well
        for (name, w) in ways
            set(w...); n = Int[]; e = Float64[]; again = L.again; why = Symbol[]; BR.FOLDS[] = 0; tm = 0.0
            for k in 1:tries; X.s .= s0 .* (1 .+ 1e-13 .* randn(Xoshiro(k), length(s0))); tm += @elapsed (r = length(w) == 4 && w[4] == 3 ? (BR.TWO[] = true; g = BR.solve!(X, C, G.W, G.S.k, kap); BR.TWO[] = false; g ? :none : :number) : BR.solve_levels!(X, L, C, G.W, G.S.k, kap)); push!(why, r); push!(n, X.its); push!(e, gap(X.f, exact, X)); end
            name == "flows apart" && @printf("  (flows: the residual made of them differs by %.1e at most, largest %.1e)\n", BR.SEEN[1], BR.SEEN[2])
            @printf("  %-36s iterations %s, error / tol %s, again %d, ended %s, %.1f s\n", name, string(n), join((@sprintf("%.2g", v) for v in e), " "), L.again - again, join(why, " "), tm); flush(stdout)
        end
        if isdefined(BR, :pivot_of); v = [BR.pivot_of(X.P, C, t) for t in 1:X.P.lp.T]; capped = [!(isempty(X.P.tiny) || X.P.tiny[t] === nothing) for t in eachindex(v)]
            println("  steps with their lowest pivot below 1e-8, -7, -6, -5, -4 of its diagonal, %: ", join((@sprintf("%.1f", 100 * count(<(10.0^-k), v) / length(v)) for k in 8:-1:4), " "), @sprintf("; capped %.1f, their median pivot %.1e, that of the others %.1e", 100 * count(capped) / length(v), median(v[capped]), median(v[.!capped]))); end
        errors(X, L, C, G); back!(after); G.cg = X
    end
end
"the product F_t d against the same with 256 bits, in sampled steps: d the last direction of the solve; the capped steps singly"
function errors(X, L, C, G)
    K = X.P; lp = K.lp; st = lp.step; T, nx, m0 = lp.T, lp.nx, length(st.a0); ns = length(K.stores); p = L.p; hw = X.walls; res = Tuple{Int,Bool,Float64,Float64,Float64,Float64}[]; isempty(hw) || println("  (walls left out of the comparison)")
    A = zeros(BigFloat, m0, nx); for a in 1:m0, i in st.Ap[a]:st.Ap[a+1]-1; A[a, st.Ai[i]] = st.Av[i]; end
    steps = sort(randperm(Xoshiro(1), T)[1:48]); out = Vector{Any}(nothing, length(steps))
    Threads.@threads :dynamic for j in eachindex(steps)
        setprecision(BigFloat, 256) do
        t = steps[j]; o = (t - 1) * lp.mx; v = t == T ? 1 : t + 1; w = [big(C.r[o+a])^2 / big(C.q[o+a]) for a in 1:m0]; d = [big(p[q, t]) - big(p[q, v]) for q in 1:ns]; g = zeros(BigFloat, m0); own = zeros(BigFloat, ns)
        for q in 1:ns, (a, z) in K.g[q]; a <= m0 && (g[a] += big(z) * d[q]); end
        H = A' * (w .* A); x = -(cholesky(Symmetric(H)) \ (A' * (w .* g))); u = w .* (g .+ A * x)
        for q in 1:ns, (a, z) in K.g[q]; own[q] += a <= m0 ? big(z) * u[a] : big(z)^2 * big(C.r[o+a])^2 / big(C.q[o+a]) * d[q]; end
        r = zeros(4); for (k, n) in enumerate((0, 1, 2)); h = zeros(ns); lock(LOCK) do; BR.REFINE[] = n; BR.stiffness!(h, L.on, p, K, C, t, 1, nothing); end; r[k] = Float64(maximum(abs.(h .- own))); end; r[4] = Float64(maximum(abs.(own)))
        out[j] = (t, !(isempty(K.tiny) || K.tiny[t] === nothing), r...); end
    end
    BR.REFINE[] = 0; for capped in (false, true); R = [q for q in out if q[2] == capped]; isempty(R) && continue; m(k) = (v = sort([q[k] / q[6] for q in R]); @sprintf("%.1e / %.1e", v[cld(end, 2)], v[end])); m2(k) = @sprintf("%.1e", maximum(q[k] for q in R))
        println("  $(capped ? "capped" : "plain") steps ($(length(R)) of $(length(out))): error of F d, part of the largest force, median / largest: as is $(m(3)), one solve more $(m(4)), two $(m(5)); largest error itself $(m2(3)) $(m2(4)) $(m2(5)); largest force $(m2(6))"); end
    b = L.b; @printf("  residual on the levels at the end: largest %.1e; stiffest and softest F d seen above\n", maximum(abs, b))
end
const LOCK = ReentrantLock()
main(ARGS)
