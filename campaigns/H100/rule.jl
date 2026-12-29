# The rule of X52 (theory/NEXT_EXPERIMENTS.md), written before chain B has a round and before any score of chain A is seen.   julia --project=. campaigns/H100/rule.jl FOLDER NAME       FOLDER: of judge.sbatch, with scores_ends.txt and the records C_A_NAME.jls, C_B_NAME.jls
using Serialization, Printf, Statistics
says(ok) = ok ? "MET" : "NOT MET"
function main(dir, name)
    l = readlines(joinpath(dir, "scores_ends.txt")); v = l[findfirst(contains("verdict seed"), l)]; a = l[findfirst(startswith("  all scores"), l)]
    m = match(r"scores beyond 3: ([\d.]+) % of (\d+), contrasts beyond 3: (\d+) of (\d+), beyond 5: (\d+)", v); x = parse.(Float64, (m[1], m[3], m[5])); t = match(r"([\d.]+)±([\d.]+)", a); tau, err = parse.(Float64, (t[1], t[2]))
    println("1. the starts agree: ", strip(split(v, ":"; limit=2)[2]), ": ", says(x[1] <= 2 && x[2] == 0 && x[3] == 0))
    @printf("2. 90 %% quantile of the times of the scores: %.1f ± %.1f rounds, %.2f times the control's 15.5 (40 nodes hourly, H99): %s\n", tau, err, tau / 15.5, tau <= 23.3 ? "compatible with no more than logarithmic growth" : tau > 38.8 ? "FAILS" : "undecided")
    for s in "AB"
        r = deserialize(joinpath(dir, "C_$(s)_$name.jls")); p = r.gauss.gpu; n = r.passes; its = r.gauss.cg.its; T = r.gauss.tests; k = r.burn+1:n; n == 2500 && r.burn == 300 || error("start $s: $n rounds, burn-in $(r.burn)")
        b, e = median(its[301:800]), median(its[n-499:n]); no = [q[1] == 0 for q in T[k]]; low = [q[2] > 0 for q in T[k]]; plain = mean(no .& .!low); w = [i > p.first ? p.wall[i] : NaN for i in k]; w = filter(!isnan, w); un = count(!in((:none, Symbol(""))), p.why[k])
        @printf("3. start %s: median iterations %.0f in rounds 301 to 800, %.0f in the last 500 (%.2f): %s\n4. start %s: refused with no limit below 0: %.2f %%: %s\n", s, b, e, e / b, says(e <= 1.15b), s, 100plain, says(plain <= 0.04))
        @printf("5. start %s: refused %.3f; iterations %.1f, largest %d; unfinished solves %d of %d; seconds per round: median %.2f, mean %.2f; per independent draw of the slowest tenth %.0f s; %.1f GB on the card; %d states kept; medians per 100 rounds: %s\n", s, mean(no), mean(its[k]), maximum(its[k]), un, length(k), median(w), mean(w), tau * mean(w), p.memory, (n - r.burn) ÷ r.keep, join((Int(round(median(its[i:i+99]))) for i in 1:100:n-99), " "))
    end
end
main(ARGS...)
