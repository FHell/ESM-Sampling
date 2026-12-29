# The rule of X50 (theory/NEXT_EXPERIMENTS.md).   julia --project=. campaigns/H93/rule.jl OLD NEW       folders of judge.sbatch: ends.jls, lag.jls, the records
using Serialization, Printf, Statistics
rec(d, s) = deserialize(joinpath(d, only(filter(f -> startswith(f, "C_$(s)_") && endswith(f, ".jls"), readdir(d)))))
function main(old, new)
    for t in ("ends", "lag")
        a, b = deserialize(joinpath(old, "$t.jls")), deserialize(joinpath(new, "$t.jls")); at = Dict((q.group, q.name) => q for q in a); k = [(at[(q.group, q.name)], q) for q in b if haskey(at, (q.group, q.name))]; sc = filter(q -> !startswith(q[1].group, "contrast"), k)
        m = median(q[2].tau / q[1].tau for q in sc); j = [median(q[2].less[i] / q[1].less[i] for q in sc) for i in 1:5]; e = sqrt(4 / 5 * sum(abs2, j .- mean(j))); q9(f) = quantile([f(q) for q in sc], 0.9)
        @printf("tau=%s%s: median over %d scores of new / old %.3f ± %.3f; 90 %% quantile of tau %.1f, before %.1f: %s\n", t, t == "ends" ? " (decides)" : "", length(sc), m, e, q9(q -> q[2].tau), q9(q -> q[1].tau), m <= 0.95 ? "at most 0.95" : m <= 1.05 ? "between: a second size decides" : "above 1.05")
        @printf("   the two starts at the new k: %.1f %% beyond 3 errors, largest %.1f; at the old: %.1f %%, %.1f\n", 100mean(abs(q[2].gap) > 3 for q in k), maximum(abs(q[2].gap) for q in k), 100mean(abs(q[1].gap) > 3 for q in k), maximum(abs(q[1].gap) for q in k))
    end
    R = [(rec(old, s), rec(new, s)) for s in "AB"]; its = Float64[]
    for (s, p) in zip("AB", R), (n, r) in zip(("old", "new"), p)
        g = r.gauss.gpu; k = g.first+1:r.passes; T = r.gauss.tests[k]; i = mean(r.gauss.cg.its[k]); push!(its, i); @printf("%s, k %g (%s), %d rounds: refused %.2f %%, a limit below 0 in %.2f %%; iterations %.1f; %.3f s per round; unfinished %d\n", s, r.k, n, length(k), 100mean(q -> q[1] == 0, T), 100mean(q -> q[2] > 0, T), i, median(filter(!isnan, g.wall[k])), count(!=(:none), g.why[k]))
    end
    @printf("iterations new / old: %.3f (at most 1.05)\n", (its[2] + its[4]) / (its[1] + its[3]))
    # means of the scores, both starts of each k together: against the errors of both
    a, b = deserialize(joinpath(old, "ends.jls")), deserialize(joinpath(new, "ends.jls")); at = Dict((q.group, q.name) => q for q in a); haskey(first(a), :se) || return; z = [(q.mean - at[(q.group, q.name)].mean) / hypot(q.se, at[(q.group, q.name)].se) for q in b if haskey(at, (q.group, q.name))]; @printf("means, new against old: %.1f %% of %d beyond 3 errors, largest %.1f\n", 100mean(abs.(z) .> 3), length(z), maximum(abs.(z)))
end
main(ARGS...)
