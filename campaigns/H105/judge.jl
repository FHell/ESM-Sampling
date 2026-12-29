# H105: which method does H104's hydrogen shift belong to? Rounds in every step with calm 20 against the two arms of H104 by seed; rule in campaign.toml, before the data.   julia campaigns/H105/judge.jl RUNS
using Serialization, Statistics, Printf
R = ARGS[1]; seeds = (505, 606); arms = ("H104/run/every_", "H104/run/share_", "H105/run/every_"); Q = [deserialize(joinpath(R, a * "$s.jls")) for s in seeds, a in arms]; W = [deserialize(joinpath(R, f)) for f in ("H101/run/K_E68_e0.15_s1.jls", "H101/run/K_big_e0.15_s2.jls")]
all(size(q.kap, 2) == 1501 for q in Q) || error("not all runs have 1 500 steps"); all(Q[i, a].set.seed == seeds[i] for i in 1:2, a in 1:3) || error("seeds"); all(q.set.calm == 20 && q.set.relax == 5 for q in Q[:, 3]) || error("calm, relax")
car = [z.carrier for z in Q[1].caps]; s(q, k) = vec(sum(q.kap[car.==k, 202:1501]; dims=1)) ./ 1e3
for k in unique(car)
    sd = mean(std(s(w, k)) for w in W); m = [mean(s(q, k)) for q in Q] ./ sd; share, new = m[:, 2] .- m[:, 1], m[:, 3] .- m[:, 1]
    @printf("%-8s in spreads, less rounds in every step with calm 9: share 0.1 %+.3f (%+.3f %+.3f), every step with calm 20 %+.3f (%+.3f %+.3f)\n", k, mean(share), share..., mean(new), new...)
    k == "H2" && println("H2 is nearer to ", abs(mean(new) - mean(share)) < abs(mean(new)) ? "the share arm: calm 9 was off, X58 goes on with share 0.1" : "the arm with calm 9: the coin does it, the full grid starts with share 0.2")
end
println("squared velocity with calm 20: ", [round(mean(abs2, q.vel[:, 202:1501]); digits=3) for q in Q[:, 3]])
