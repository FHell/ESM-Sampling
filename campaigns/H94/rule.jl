# The rule of X50 (theory/NEXT_EXPERIMENTS.md) at the second size, stated before the data.   julia --project=. campaigns/H94/rule.jl OLD NEW CONTROL       folders of judge.sbatch: ends.jls, lag.jls, the records; CONTROL: record of A with the old k on the card
# Median of the ratios of correlation times (tau=ends, against H80) at most 0.95: the gain is confirmed; up to 1.05: the larger k all the same, since 40 nodes met the rule; above: back to the theory session, the old k stays. Besides: the two starts agree (at most 2 % beyond 3 errors, none beyond 5), means as H80's within 3 errors (at most 2 % beyond),
# iterations at most 1.05 times those of CONTROL over the same rounds after the burn-in: H80 ran on the CPU with another solver, its iterations and seconds say nothing here.
using Serialization, Printf, Statistics
rec(d, s) = deserialize(joinpath(d, only(filter(f -> startswith(f, "C_$(s)_") && endswith(f, ".jls"), readdir(d)))))
function main(old, new, control)
    for t in ("ends", "lag")
        a, b = deserialize(joinpath(old, "$t.jls")), deserialize(joinpath(new, "$t.jls")); at = Dict((q.group, q.name) => q for q in a); k = [(at[(q.group, q.name)], q) for q in b if haskey(at, (q.group, q.name))]; sc = filter(q -> !startswith(q[1].group, "contrast"), k)
        m = median(q[2].tau / q[1].tau for q in sc); j = [median(q[2].less[i] / q[1].less[i] for q in sc) for i in 1:5]; e = sqrt(4 / 5 * sum(abs2, j .- mean(j))); q9(f) = quantile([f(q) for q in sc], 0.9)
        @printf("tau=%s%s: median over %d scores of new / old %.3f ± %.3f; 90 %% quantile of tau %.1f, before %.1f: %s\n", t, t == "ends" ? " (decides)" : "", length(sc), m, e, q9(q -> q[2].tau), q9(q -> q[1].tau), m <= 0.95 ? "at most 0.95" : m <= 1.05 ? "between: the larger k all the same" : "above 1.05")
        @printf("   the two starts at the new k: %.1f %% beyond 3 errors, largest %.1f; at the old: %.1f %%, %.1f\n", 100mean(abs(q[2].gap) > 3 for q in k), maximum(abs(q[2].gap) for q in k), 100mean(abs(q[1].gap) > 3 for q in k), maximum(abs(q[1].gap) for q in k))
    end
    c = deserialize(control); R = [("A, H80", rec(old, "A")), ("B, H80", rec(old, "B")), ("A, new", rec(new, "A")), ("B, new", rec(new, "B")), ("A, control", c)]
    for (n, r) in R; k = r.burn+1:r.passes; T = r.gauss.tests[k]; @printf("%s, k %g, rounds %d to %d: refused %.2f %%, a limit below 0 in %.2f %%; iterations %.1f\n", n, r.k, first(k), last(k), 100mean(q -> q[1] == 0, T), 100mean(q -> q[2] > 0, T), mean(r.gauss.cg.its[k])); haskey(r.gauss, :gpu) && @printf("     %.3f s per round; unfinished %d\n", median(filter(!isnan, r.gauss.gpu.wall[k])), count(!=(:none), r.gauss.gpu.why[k])); end
    k = c.burn+1:c.passes; @printf("iterations new / control, rounds %d to %d of A: %.3f (at most 1.05)\n", first(k), last(k), mean(R[3][2].gauss.cg.its[k]) / mean(c.gauss.cg.its[k]))
    # means of the scores, both starts of each k together: against the errors of both
    a, b = deserialize(joinpath(old, "ends.jls")), deserialize(joinpath(new, "ends.jls")); at = Dict((q.group, q.name) => q for q in a); haskey(first(a), :se) || return; z = [(q.mean - at[(q.group, q.name)].mean) / hypot(q.se, at[(q.group, q.name)].se) for q in b if haskey(at, (q.group, q.name))]; @printf("means, new against old: %.1f %% of %d beyond 3 errors, largest %.1f\n", 100mean(abs.(z) .> 3), length(z), maximum(abs.(z)))
end
main(ARGS...)
