# H104: is rounds in one step of ten (X58) the same law as rounds in every step? Pairs by seed, limits in spreads; rule of the theory session of 29 December, before the data (campaign.toml).   julia campaigns/H104/judge.jl RUNS       RUNS: the folder of the runs H101, H103, H104
using Serialization, Statistics, Printf
R = ARGS[1]; P = [(101, "H103/run/K_big.jls", "H101/run/K_E68_e0.15_s1.jls"), (202, "H103/run/K_E68.jls", "H101/run/K_big_e0.15_s2.jls"), (505, "H104/run/share_505.jls", "H104/run/every_505.jls"), (606, "H104/run/share_606.jls", "H104/run/every_606.jls")]
Q = [(deserialize(joinpath(R, a)), deserialize(joinpath(R, b))) for (_, a, b) in P]; car = [z.carrier for z in Q[1][1].caps]; kinds = unique(car); all(size(q.kap, 2) == 1501 for x in Q for q in x) || error("not all runs have 1 500 steps"); all(q.set.seed == p[1] for (p, x) in zip(P, Q) for q in x) || error("seeds")
s(q, k) = vec(sum(q.kap[car.==k, 202:1501]; dims=1)) ./ 1e3; block(x; k=length(x) ÷ 50) = (l = length(x) ÷ k; std([mean(@view x[(j-1)*l+1:j*l]) for j in 1:k]) / sqrt(k)); passed = true; open_ = String[]; small = String[]
for k in kinds
    sd = mean(std(s(Q[i][2], k)) for i in 1:2); S = [s(x[a], k) for x in Q, a in 1:2]; m = mean.(S); d = (m[:, 1] .- m[:, 2]) ./ sd; e = std(d) / 2; D, N = mean(d), mean(d[3:4]); ratio = [var(m[:, a]) / mean(abs2, block.(S[:, a])) for a in 1:2]; ok = abs(D) <= 0.25 && abs(N) <= 0.35
    @printf("%-8s GW, share %s, every step %s | difference in spreads: all four pairs %+.3f (0.25), the two new %+.3f (0.35), error %.3f (0.12) %s | variance of the seeds over that of the blocks: share %.1f, every step %.1f (3.8)\n", k, join((@sprintf("%.2f", x) for x in m[:, 1]), " "), join((@sprintf("%.2f", x) for x in m[:, 2]), " "), D, N, e, e > 0.12 ? "NOT DECIDED" : ok ? "holds" : "MISSED", ratio...)
    e > 0.12 ? push!(open_, k) : (global passed &= ok); any(>(3.8), ratio) && push!(small, k)
end
for (p, x) in zip(P, Q); println("seed $(p[1]): squared velocity ", [round(mean(abs2, q.vel[:, 202:1501]); digits=3) for q in x]); end
println(!passed ? "X58 is NOT taken" : isempty(open_) ? "X58 is taken" : "open, two more seeds for " * join(open_, ", ")); println("block errors too small: ", isempty(small) ? "no kind" : join(small, ", "))
