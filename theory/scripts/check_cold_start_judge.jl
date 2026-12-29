# 27 §27.15: reads the files of check_cold_start.jl (same state, several M). The settled prices: rounds from the 41st on, all files together. By blocks of rounds: how far a kind's price sum is off, % of its capital cost (error of the mean over the seeds), and the root mean square over the capacities in units of the widths.
using Serialization, Printf, Statistics
Q = deserialize.(ARGS); q0 = Q[1]; late = 41:size(q0.S, 2); ref = mean(mean(q.S[:, late, :]; dims=(2, 3))[:] for q in Q); kinds = unique(q0.carrier); at(K) = findall(==(K), q0.carrier); cap(K) = sum(q0.cost[at(K)] .* q0.kap[at(K)])
@printf("settled prices from %d rounds\n", length(Q) * length(late) * size(q0.S, 3))
for q in Q
    @printf("M %g: accepted in rounds 1 to 10 %.2f, 11 to 40 %.2f, later %.2f\n", q.M, mean(q.ok[1:10, :]), mean(q.ok[11:40, :]), mean(q.ok[late, :])); line(name, X, e) = println("   ", rpad(name, 14), join([@sprintf("%s %+.1f (%.1f)", K, 100sum(X[at(K)] .* q.kap[at(K)]) / cap(K), 100e(K) / cap(K)) for K in kinds], ", "), @sprintf("; all capacities %.2f", sqrt(max(mean(abs2, q.r .* q.D .* X), 0))))
    line("centre", q.centre .- ref, K -> 0.0)
    for b in (1:3, 4:6, 7:9, 10:12, 13:15, 16:20, 21:30, 31:40); X = mean(q.S[:, b, :]; dims=2)[:, 1, :] .- ref; line("rounds $(first(b))-$(last(b))", mean(X; dims=2)[:], K -> std([sum(X[at(K), j] .* q.kap[at(K)]) for j in axes(X, 2)]) / sqrt(size(X, 2))); end
end
