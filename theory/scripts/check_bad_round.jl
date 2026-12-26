# theory/31 par. 31.17, X38: a round that no version of the solver solves, repeated from its exact state (pair_*.jls of barrier/scripts/pair_split.jl). Which limits carry the log factor of the residual in the accept test,
# is that residual real or round-off (computed again with twice the digits from the same f), does more solving help. Prints rooms, weights and residuals of these limits.
#   julia --project=. -t 8 theory/scripts/check_bad_round.jl PROBLEM.jls RECORD.jls STATE.jls [split=0] [more=50]          (1 730 nodes daily: 3 minutes, 25 GB)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, SparseArrays, Printf, Statistics; const BR = Barrier; const Tw = BR.Twice; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
function main()
    t0 = time(); d, s, b = deserialize(ARGS[1]), deserialize(ARGS[2]), deserialize(ARGS[3]); R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); perm = lp.pl.S.perm; x0 = similar(b.x); x0[perm] .= s.x; PM = BR.PairMoves(lp.pl, sys.lines); g = s.gauss
    C = BR.Chain(lp, x0; k=s.k, seed=opt("seed", 381), ntask=Threads.nthreads(), shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; g.cg.tol, region=g.cg.chosen.blocks, zones=16, tiny=true, split=opt("split", 0) == 1)); G.cg.ref .= g.cg.ref; S = G.cg; W = G.W
    C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done; BR.step!(G); x, u = copy(b.x), copy(b.u)
    @printf("ready %.0f s; %d iterations, accepted %s, log factor %.4g, walls %d; steps again %s\n", time() - t0, S.its, G.last.ok, G.last.fix, G.last.walls, string(S.P.again)); flush(stdout); G.last.ok && return
    T, nx, mx = lp.T, lp.nx, lp.mx; m = length(u); n = length(x); A = sparse(R.sys.P.A[lp.pl.lperm, perm]'); kc = String.(sys.kind)[lp.pl.lperm]; a0 = lp.pl.a0; kap = (1 + G.alpha) / (1 - G.alpha); c = 1 + 1 / kap; stp(a) = a <= T * mx ? (a - 1) ÷ mx + 1 : 0
    row(a, f) = (v = Tw(2a0[a]); for p in nzrange(A, a); v += Tw(A.nzval[p]) * Tw(f[A.rowval[p]]); end; v)      # 2 a0 + A f with twice the digits
    function look(name)
        f = S.f; w = f .- 2 .* x; dl = [sum(A.nzval[p] * w[A.rowval[p]] for p in nzrange(A, a); init=0.0) for a in 1:m]; part = dl .* @view(S.e[1:m]) ./ 2; q = sortperm(abs.(part); rev=true)[1:12]
        U2 = Vector{Float64}(undef, m); e2 = similar(U2); Threads.@threads for a in 1:m; v = row(a, f); U2[a] = v.hi; h = C.r[a] / sqrt(C.q[a]); e2[a] = h * (2sqrt(C.q[a]) + 2S.s[a] / kap - c * h * U2[a]); end; p2 = dl .* e2 ./ 2
        by = zeros(T + 1); for a in 1:m; by[stp(a) == 0 ? T + 1 : stp(a)] += part[a]; end; o = sortperm(abs.(by); rev=true)[1:4]; lin = sum(lp.pl.bc .* w)
        @printf("%s: sum over limits %.6g, with twice the digits %.6g, linear part %.6g; error of U at most %.1e; largest steps %s\n", name, sum(part), sum(p2), -lin, maximum(abs.(U2 .- @view S.U[1:m])), join([@sprintf("%d: %.3g", t, by[t]) for t in o], ", "))
        for a in q; @printf("   %-13s step %3d  room %.2e  weight %.1e  coordinates %d  change %.2e  residual %.3e, twice the digits %.3e  part %.3g | U %.6e, %.6e; u against x %.1e\n", kc[a], stp(a), u[a], C.r[a]^2 / C.q[a], length(nzrange(A, a)), dl[a], S.e[a], e2[a], part[a], S.U[a], U2[a], (row(a, 2 .* x).hi - 2u[a]) / 2); end; flush(stdout); return o[1]
    end
    t = look("the solve"); small = [a for a in (t-1)*mx+1:t*mx if u[a] < 1e-4]; sort!(small; by=a -> u[a]); println("limits of step $t with a room below 1e-4: ", join([@sprintf("%s %.1e", kc[a], u[a]) for a in first(small, 20)], ", "))
    S.ref .= S.f ./ 2; S.fixed = opt("more", 50); C.x .= x; C.u .= u; BR.solve!(S, C, W, G.S.k, kap); @printf("%d more iterations: gains %s\n", S.its, join([@sprintf("%.0e", v) for v in S.gains[1:min(end, 60)]], " ")); look("after them"); @printf("%.0f s\n", time() - t0)
end
main()
