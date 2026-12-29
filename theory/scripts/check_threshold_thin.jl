# theory/33 par. 33.17: from which pivot on a limit is capped (31 par. 31.20: below eps g sqrt(d / tau) of its diagonal d). As built tau = 1 % of the softest store's own LEVEL energy, mean over the year; with skipped level limits (`thin`) that is next to nothing.
# Here also tau = 1 % of the smallest energy that a store's own POWER limits give to a unit of its change, over all stores and steps (Lemma 121), and the floor 1e-9 alone. Same state, same variables, same noise for every way.
#   julia --project=. -t 8 theory/scripts/check_threshold_thin.jl PROBLEM.jls RECORD.jls [rounds=3] [first=900] [KEPT.jls...]        (40 nodes hourly: about 2 minutes; KEPT: rounds of 1 730 nodes daily kept with their variables, as in check_weight_threshold.jl: 3 minutes and 1 per round)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
Core.eval(BR, :(const WAY = Ref((:level, 1.0)); const ALONE = Vector{Vector{Tuple{Int,Float64}}}(); const TAU = Ref(0.0)))      # per store: limits that no coordinate of the step changes, change^2
Core.eval(BR, quote
    function threshold(K::Cheap, C::Chain)
        way, digits = WAY[]; way == :none && (TAU[] = NaN; return 0.0); T, mx = K.lp.T, K.lp.mx; g = maximum(abs(h) for G in K.g for (_, h) in G); w(a) = C.r[a]^2 / C.q[a]
        tau = way == :level ? minimum(filter(>(0), [sum(t -> (a = limit_at(K.lp, q, t); w(a) + w(a + 1)), 1:T) / T for q in K.stores])) : minimum(sum(h2 * w((t - 1) * mx + a) for (a, h2) in G) for G in ALONE, t in 1:T)
        TAU[] = tau / 100; return digits * eps() / 2 * g / sqrt(tau / 100)
    end
end)
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); g = s.gauss; c = g.cg; perm = lp.pl.S.perm; x0 = similar(s.x); x0[perm] .= s.x
    C = BR.Chain(lp, x0; k=s.k, seed=361, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); one = haskey(c.chosen, :single) ? c.chosen.single.stores : Int[]
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=get(g, :thin, 0.0), kw=get(g, :kw, 50.0), cg=(; c.tol, region=c.chosen.blocks, zones=opt("zones", 16), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true, alone=one)); S = G.cg; S.ref .= c.ref; K = S.P
    A = R.sys.P.A[lp.pl.lperm, perm]; mx, nx = lp.mx, lp.nx; I = findall(a -> !any(j -> 1 <= j <= nx, rowvals_(A, a)), 1:mx); on = Set(I); for G_ in K.g; push!(BR.ALONE, [(a, h^2) for (a, h) in G_ if a in on]); end
    @printf("%s: ready %.0f s; %d stores, %d steps, k %.0f, thin %.0f; own power limits per store %d to %d\n", basename(ARGS[2]), time() - t0, length(K.g), lp.T, s.k, get(g, :thin, 0.0), extrema(length.(BR.ALONE))...); flush(stdout); x, u, z, t = copy(C.x), copy(C.u), copy(g.z), copy(G.t)
    kept = filter(endswith(".jls"), ARGS[3:end])
    for r in 1:(isempty(kept) ? opt("rounds", 3) : length(kept)), way in ((:level, 1.0), (:level, 0.1), (:power, 1.0), (:power, 0.1), (:none, 0.0))
        C.x .= x; C.u .= u; G.z .= z; G.t .= t; C.round = opt("first", 900) + r; BR.WAY[] = way
        isempty(kept) || (b = r == at[] ? held[] : (held[] = deserialize(kept[r])); at[] = r; C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = 1; way[1] == :level && way[2] == 1 && println(kept[r])); S.time .= 0; fa = S.fails; t1 = time(); BR.step!(G)
        @printf("round %d  %-6s digits %-4g tau %-8.2g need %-8.2g | %4d iterations %s, log factor %9.3g, accepted %-5s | %5d steps with %6d capped limits, most %3d | set-up %.1f s, all %.1f s\n", r, way..., BR.TAU[], K.need[], S.its, S.fails == fa ? "finished" : "BROKE   ", G.last.fix, G.last.ok, count(!isnothing, K.tiny), BR.capped(K), maximum(X -> X === nothing ? 0 : length(X.a), K.tiny), S.time[1], time() - t1); flush(stdout)
    end
end
rowvals_(A, a) = (ROWS[] === nothing && (ROWS[] = copy(transpose(A))); B = ROWS[]; @view B.rowval[B.colptr[a]:B.colptr[a+1]-1]); const ROWS = Ref{Any}(nothing); const held, at = Ref{Any}(nothing), Ref(0)
main()
