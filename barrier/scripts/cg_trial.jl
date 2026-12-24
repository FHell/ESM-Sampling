# E64: rounds solved by conjugate gradients (src/cg.jl) from an arrived state: iterations, acceptance, the residual's factor in the test, seconds by part, memory. One line per setting.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/cg_trial.jl STATE [form=net|burn] [k=34] [alpha=0.85] [rounds=40] [data=FILE] SETTING ...
# SETTING: cg:tol:region:thin[:lag], yearly chains with `region` store nodes in a block (1 one chain per store node, 0 per store, 999 all: the exact factor of the year), or
# exact:0:0:thin (the round of src/gauss.jl). Every setting starts from STATE (a C_*.jls of stage_c.jl) with the same random numbers; 2 rounds first, not counted. K=1: K_t, p_t of all steps in the last round.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); a = filter(z -> !occursin("=", z), args); net = opt("form", "net") == "net"; n = parse(Int, opt("rounds", "40")); k, al = parse(Float64, opt("k", "34")), parse(Float64, opt("alpha", "0.85"))
    d = deserialize(opt("data", "/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls")); R = BR.real_system(d; burn=!net); sys = R.sys; P = BR.weigh(sys, "zero"); sh = BR.level_shifts(sys); lp = BR.LocalPlan(sys, P); r = deserialize(a[1]); full = Ref{Any}(nothing)
    x0 = similar(r.x); x0[(get(r, :gauss, nothing) === nothing || get(r.gauss, :solver, "full") == "cg" ? lp.pl : BR.Plan(P; order=sys.order)).S.perm] .= r.x
    @printf("%s, form %s: n %d, limits %d, stores %d, entries of a step's factor %d, k %g alpha %g, threads %d, %d rounds per setting\n", basename(a[1]), net ? "net" : "burn", length(x0), BR.nlimit(P), length(sys.lines), length(lp.step.S.Li), k, al, Threads.nthreads(), n)
    for w in a[2:end]
        q = split(w, ":"); pre = q[1]; tol, region, thin = parse(Float64, q[2]), parse(Int, q[3]), parse(Float64, q[4]); cg = pre == "exact" ? nothing : length(q) > 4 ? (; tol, region, lag=parse(Int, q[5])) : (; tol, region)
        pre == "cg" || full[] !== nothing || (full[] = BR.Plan(P; order=sys.order)); D = pre == "cg" ? lp : full[]; pl = pre == "cg" ? lp.pl : D; PM = BR.PairMoves(pl, sys.lines)
        C = BR.Chain(D, x0; k, seed=11, shifts=sh); G = BR.Gauss(C; alpha=al, lines=reduce(vcat, PM.groups), thin, sys, cg); S = G.cg; its = Int[]; L = NamedTuple[]; T = zeros(6); K = zeros(3); ag = zeros(4); wall = 0.0; pairs = 0.0
        for i in 1:n+2
            ep = @elapsed BR.pairs!(C, PM); e = ep + @elapsed BR.step!(G); i <= 2 && (G.time .= 0; S === nothing || (S.time .= 0; S.fails = 0); continue); wall += e; pairs += ep; push!(L, G.last); S === nothing || (push!(its, S.its); K .+= S.P.time; ag .+= S.P.again)
        end
        T = S === nothing ? 1e3 .* [G.time[2], G.time[3], G.time[1], G.time[4]] ./ n : 1e3 .* vcat(S.time, G.time[1]) ./ n; f = [l.fix for l in L if l.outside == 0]
        @printf("%-22s accepted %.3f; below 0 in %d rounds; pivots lost %.1f; log of the residual's factor: median |.| %.2g, 90 %% %.2g, largest %.2g", w, mean(l.ok for l in L), count(l -> l.outside > 0, L), mean(l.lost for l in L), quantile(abs.(f), [0.5, 0.9, 1])...)
        S === nothing ? @printf("; %.0f ms per round: factor %.0f, solves %.0f, t and shifts %.0f, products and test %.0f\n", 1e3wall / n, T...) :
            @printf("; iterations %.1f (largest %d, not ended %d); %.0f ms per round: set-up %.0f%s, products %.0f, preconditioner %.0f, noise and test %.0f, t and shifts %.0f, pairs %.0f\n", mean(its), maximum(its), S.fails, 1e3wall / n, T[1], @sprintf(" (steps %.0f, answers %.0f, chains %.0f)", 1e3 .* K ./ n...), T[2:5]..., 1e3pairs / n)
        for (i, l) in enumerate(L); l.ok || @printf("      refused in round %d: limits below 0 %d, log w(y)/w(x) %.3g, %s %.3g, pivots lost %d\n", i, l.outside, l.logw, S === nothing ? "factor" : "residual", l.fix, l.lost); end
        pre == "cg" && @printf("      per round: steps factored again %.1f, chain pivots repaired %.1f, steps with refined answers %.1f, blocks from full answers %.1f of %d; arrays: plan %.2f GB, chain and solver %.2f GB\n", ag ./ n..., lp.T * length(S.P.regions), Base.summarysize(lp) / 2^30, (Base.summarysize((lp, G)) - Base.summarysize(lp)) / 2^30)
        if opt("K", "0") == "1" && pre == "cg"; N = BR.step_numbers(S.P, C, S.walls, 1:lp.T); @printf("      blocks of %s stores; K_t median %.3g, 90 %% %.3g, 99 %% %.3g, largest %.3g; p_t %.3g, %.3g, %.3g, %.3g\n", join((R.tree.b for R in S.P.regions), " "), quantile(N[1, :], [0.5, 0.9, 0.99, 1])..., quantile(N[2, :], [0.5, 0.9, 0.99, 1])...); end
        flush(stdout)
    end
    @printf("process %.2f GB\n", Sys.maxrss() / 2^30)
end
main(ARGS)
