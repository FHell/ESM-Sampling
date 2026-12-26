# theory/31 par. 31.20, NEXT_EXPERIMENTS X40: when a limit has to enter the step's factor as a correction (Lemma 55). As built: a pivot below AIM = 1e-9 of its diagonal d. Here: below max(AIM, eps g sqrt(d / tau)),
# g the largest change of a limit per unit of a level, tau 1 % of the softest store's level energy (mean over the year). Kept rounds (pair_*.jls, before_*.jls) solved both ways. The patch works in memory: `patch!()`, then BR.NEED[] = threshold(...).
#   julia --project=. -t 8 theory/scripts/check_weight_threshold.jl PROBLEM.jls RECORD.jls [seed=361] [split=0] STATE.jls...          (1 730 nodes daily: 3 minutes and 15 s per state, 25 GB)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
function patch!()
    src = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String); cut_(h) = (i = findfirst(h, src)[1]; src[i:findnext("\nend\n", src, i)[end]]); rep(s, p) = (occursin(p[1], s) || error("the code has changed: " * p[1]); replace(s, p))
    f1 = rep(cut_("function cap_step!("), "low[j] < AIM || continue; for i in S.first[j]:j; low[i] < aim && (mark[i] = true); end" => "low[j] < need(S, D, j) || continue; for i in S.first[j]:j; low[i] < aim / AIM * need(S, D, i) && (mark[i] = true); end")
    f1 = rep(f1, "lowest_pivot(S, D) < AIM || break" => "short(S, D) || break"); f2 = rep(cut_("function setup!(K::Cheap"), "(small < AIM && (n1[t] = 1;" => "(short(st.S, D) && (n1[t] = 1;")
    for q in ("const NEED = Ref(0.0)", "need(S, D, j) = max(AIM, NEED[] * sqrt(D.Mx[S.Lp[j]]))", "short(S, D) = any(j -> low_pivot(S, D, j) < need(S, D, j), eachindex(D.dropped))", f1, f2); Core.eval(BR, Meta.parse(q)); end
end
patch!()
"eps g / sqrt(tau), from this round's variables: K the preconditioner, C the chain"
function threshold(K, C)
    T = K.lp.T; l = [mean((a = BR.limit_at(K.lp, q, t); C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]) for t in 1:T) for q in K.stores]; g = maximum(abs(h) for q in K.g for (a, h) in q); return eps() / 2 * g / sqrt(0.01 * minimum(filter(>(0), l)))
end
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); g = s.gauss; x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    C = BR.Chain(lp, x0; k=s.k, seed=opt("seed", 361), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=get(g, :thin, 0.0), kw=get(g, :kw, 50.0), cg=(; g.cg.tol, region=g.cg.chosen.blocks, zones=16, tiny=true, split=opt("split", 0) == 1)); S = G.cg; S.ref .= g.cg.ref; @printf("ready %.0f s\n", time() - t0)
    for f in filter(a -> endswith(a, ".jls"), ARGS[3:end]); b = deserialize(f); println(f)
        for new in (false, true)
            C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = 1; S.time .= 0; BR.NEED[] = new ? threshold(S.P, C) : 0.0; fa = S.fails; t1 = time(); BR.step!(G)
            @printf("   %-10s %3d iterations %s, log factor %10.4g, accepted %s | %d steps with %d capped limits, set-up %.2f s, round %.1f s\n", new ? "by weight" : "1e-9", S.its, S.fails == fa ? "finished" : "BROKE", G.last.fix, G.last.ok, count(!isnothing, S.P.tiny), BR.capped(S.P), S.time[1], time() - t1); flush(stdout)
        end
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main()
