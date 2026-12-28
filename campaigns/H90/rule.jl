# The rule of docs/gpu_sampler.md, H90.   julia --project=. campaigns/H90/rule.jl FOLDER NAME       FOLDER: of judge.sbatch, with scores_ends.txt and the records C_A_NAME.jls, C_B_NAME.jls
using Serialization, Printf, Statistics
says(ok) = ok ? "MET" : "NOT MET"
function main(dir, name)
    l = readlines(joinpath(dir, "scores_ends.txt")); v = l[findfirst(contains("verdict seed"), l)]; a = l[findfirst(startswith("  all scores"), l)]
    m = match(r"scores beyond 3: ([\d.]+) % of (\d+), contrasts beyond 3: (\d+) of (\d+), beyond 5: (\d+)", v); x = parse.(Float64, (m[1], m[3], m[5])); t = match(r"([\d.]+)±([\d.]+)", a); tau, err = parse.(Float64, (t[1], t[2]))
    println("1. the starts agree: ", strip(split(v, ":"; limit=2)[2]), ": ", says(x[1] <= 2 && x[2] == 0 && x[3] == 0))
    @printf("2. 90 %% quantile of the times of the scores: %.1f ± %.1f rounds: %s\n", tau, err, tau <= 40 ? "compatible with no more than logarithmic growth" : tau > 66 ? "FAILS" : "undecided")
    for s in "AB"
        r = deserialize(joinpath(dir, "C_$(s)_$name.jls")); p = r.gauss.gpu; k = p.first+1:r.passes; its = r.gauss.cg.its; T = r.gauss.tests; w = filter(!isnan, p.wall[k]); no = mean(q -> q[1] == 0, T[k]); un = count(!=(:none), p.why[k]); f, g, e = mean(its[k[1:100]]), mean(its[k[101:200]]), mean(its[k[end-99:end]])
        @printf("3. start %s: iterations %.1f in the first 100 rounds, %.1f in the second, %.1f in the last (%.2f of the first): %s\n4. start %s: unfinished solves %d of %d: %s\n", s, f, g, e, e / f, says(e <= 1.15f), s, un, length(k), says(un <= 5))
        @printf("   refused %.3f (a limit below 0: %.3f); iterations %.1f, largest %d; seconds per round: median %.2f, mean %.2f, per accepted round %.2f; %.1f GB on the card; %d states kept\n", no, mean(q -> q[2] > 0, T[k]), mean(its[k]), maximum(its[k]), median(w), mean(w), mean(w) / (1 - no), p.memory, (r.passes - r.burn) ÷ r.keep)
    end
end
main(ARGS...)
