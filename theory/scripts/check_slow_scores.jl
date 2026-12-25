# Are the slowest single scores slow, or are they spikes (theory/30 par. 30.4)? tau of every score of two runs as scores_c.jl estimates it (window=5: correlations from lag differences, variance pooled),
# the same with the largest 2 % of the states cut to the 98 % quantile, and the usual estimate per run about its own mean. A spike in the first or last states of a run enters the lag differences
# once instead of twice, so the correlation seems to stay near 1/2 for ever.
#   julia --project=. check_slow_scores.jl PROBLEM(fixed_40_t24) RUN_A.jls RUN_B.jls [DATA_DIR]      (states next to the runs; values come from the cache of scores_c.jl)
root = normpath(joinpath(@__DIR__, "..", "..")); src = read(joinpath(root, "barrier/scripts/scores_c.jl"), String); cut = first(findfirst("q90(v) =", src)) - 1
include_string(Main, replace(src[1:cut], "@__DIR__" => repr(joinpath(root, "barrier/scripts"))))
DATA[] = length(ARGS) > 3 ? ARGS[4] : "/p/projects/coen/esm/campaigns/H58/data"; EVERY[] = 5; WINDOW[] = 5
function usual(x); y = x .- mean(x); n = length(y); v = sum(abs2, y) / n; s = 1.0; v > 0 || return 5.0; for l in 1:n÷4; s += 2sum(y[t] * y[t+l] for t in 1:n-l) / (n - l) / v; l >= 5max(s, 1) && break; end; return 5max(s, 1); end
function run(size, fa, fb)
    P = problem(size, "net"); (G, nm, A), (_, _, B) = quantities(P, values_of(P, fa)), quantities(P, values_of(P, fb)); keep = [i for i in eachindex(nm) if std(A[i, :]) > 0 && !startswith(G[i], "contrast")]
    est(YA, YB) = [stat([YA[i, :]], [YB[i, :]]).τ for i in keep]; CA, CB = copy(A), copy(B); for i in keep; q = quantile([A[i, :]; B[i, :]], 0.98); CA[i, :] .= min.(A[i, :], q); CB[i, :] .= min.(B[i, :], q); end
    t, c, u = est(A, B), est(CA, CB), [(usual(A[i, :]) + usual(B[i, :])) / 2 for i in keep]; pr(n, v) = @printf("  %-34s median %.1f, 90 %% %.1f, 99 %% %.1f, largest %.0f; above 60: %d of %d\n", n, median(v), quantile(v, 0.9), quantile(v, 0.99), maximum(v), count(>(60), v), length(v))
    println(size); pr("as scores_c.jl", t); pr("the same, top 2 % of states cut", c); pr("usual estimate, mean of both runs", u)
    for j in sortperm(t, rev=true)[1:10]
        i = keep[j]; r = [A[i, :]; B[i, :]]; k = argmax(r); n1 = length(A[i, :]); kk = k <= n1 ? k : k - n1; @printf("    %-16s %-10s tau %4.0f, cut %3.0f, usual %3.0f | largest value %.1f times the median, state %d of %d in run %s, its share of the variance %.2f\n", G[i], nm[i], t[j], c[j], u[j], r[k] / median(r), kk, k <= n1 ? n1 : length(r) - n1, k <= n1 ? "A" : "B", (r[k] - mean(r))^2 / sum(abs2, r .- mean(r)))
    end
    println("  slowest once cut: ", join(["$(G[keep[j]]) $(nm[keep[j]]) $(round(Int, c[j]))" for j in sortperm(c, rev=true)[1:8]], ", "))
end
run(ARGS[1], ARGS[2], ARGS[3])
