# The rule of docs/gpu_sampler.md, G3, from what judge.sbatch made and from the records.   julia --project=. campaigns/H88/rule.jl CHAINS JUDGED H72        CHAINS: folder with A and B; JUDGED: folder with h88_gpu, h88_h72_A, h88_h72_B
using Serialization, Printf, Statistics
"lines of a table of scores_c.jl: the verdict; 90 % quantile of the times of all scores and its error"
function read_scores(f)
    l = readlines(f); v = l[findfirst(contains("verdict seed"), l)]; a = l[findfirst(startswith("  all scores"), l)]; t = match(r"([\d.]+)±([\d.]+)", a); m = match(r"scores beyond 3: ([\d.]+) % of (\d+), contrasts beyond 3: (\d+) of (\d+), beyond 5: (\d+)", v); x = parse.(Float64, (m[1], m[3], m[5]))
    return (; verdict=strip(split(v, ":"; limit=2)[2]), ok=x[1] <= 2 && x[2] == 0 && x[3] == 0, tau=parse(Float64, t[1]), err=parse(Float64, t[2]))
end
record(dir, s) = (f = only(filter(z -> startswith(z, "C_$(s)_") && endswith(z, "_n40_t1.jls"), readdir(dir))); deserialize(joinpath(dir, f)))
says(ok) = ok ? "MET" : "NOT MET"
function main(chains, judged, h72)
    J = Dict(k => read_scores(joinpath(judged, k, "scores_ends.txt")) for k in ("h88_gpu", "h88_h72_A", "h88_h72_B")); old = read_scores(joinpath(h72, "scores", "scores_ends.txt"))
    println("1. the starts agree: ", J["h88_gpu"].verdict, ": ", says(J["h88_gpu"].ok)); for s in "AB"; q = J["h88_h72_$s"]; println("2. GPU $s and H72 $s: ", q.verdict, ": ", says(q.ok)); end
    g = J["h88_gpu"]; e = hypot(g.err, old.err); @printf("3. 90 %% quantile of the times of the scores, rounds: GPU %.1f ± %.1f, H72 %.1f ± %.1f: %+.1f joint errors, %.2f times: %s\n", g.tau, g.err, old.tau, old.err, (g.tau - old.tau) / e, g.tau / old.tau, says(abs(g.tau - old.tau) <= 2e || g.tau <= 1.2old.tau))
    for (s, d) in (("A", joinpath(h72, "A1")), ("B", joinpath(h72, "H72-t1-4165275_2")))
        r, o = record(joinpath(chains, s), s), record(d, s); p = r.gauss.gpu; k = p.first+1:r.passes; no(t) = 100 * count(q -> q[1] == 0, t) / length(t); a, b = no(r.gauss.tests[k]), no(o.gauss.tests); un = count(!=(:none), p.why[k]); w = filter(!isnan, p.wall[k]); its = r.gauss.cg.its[k]
        @printf("4. start %s, %d rounds: refused %.1f ± %.1f %% (error without the correlation of the rounds), H72 %.1f, at most 2 points more: %s. Unfinished solves %d, at most 5: %s\n", s, length(k), a, 100sqrt(a / 100 * (1 - a / 100) / length(k)), b, says(a <= b + 2), un, says(un <= 5))
        @printf("   seconds per round: median %.3f, mean %.3f (H72 on 32 cores %.1f); iterations %.1f, largest %d; refused for a limit below 0 %.1f %% (H72 %.1f), with one without a variable in %d rounds; states kept %d; GB on the card %.1f\n", median(w), mean(w), mean(o.tpass), mean(its), maximum(its),
            100mean(q -> q[2] > 0, r.gauss.tests[k]), 100mean(q -> q[2] > 0, o.gauss.tests), count(>(0), r.gauss.unseen[k]), (r.passes - r.burn) ÷ r.keep, p.memory)
        println("   share of the level limits with a variable: ", join((@sprintf("%s %.3f (H72 %.3f)", c, mean(r.gauss.share[j, k]), mean(o.gauss.share[j, :])) for (j, c) in enumerate(r.gauss.sharekind)), ", "))
    end
    println("5. the same bits after a restart: barrier/gpu/test/chain.sh (docs/gpu_sampler.md)")
end
main(ARGS...)
