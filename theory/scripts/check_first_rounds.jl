# The first rounds of a chain from the centre: refused in a row, in turn, and how often a limit falls below 0 (33 §33.22). Solver data only.
#   julia --project=. theory/scripts/check_first_rounds.jl RECORD.jls...
using Serialization, Printf, Statistics
rate(x) = isempty(x) ? NaN : mean(x)
for f in ARGS
    s = deserialize(f); T = s.gauss.tests; ok = [Bool(t[1]) for t in T]; low = [Int(t[2]) for t in T]; n = length(T)
    println(basename(f), ": ", n, " rounds, k ", s.k); println("   first 80, A accepted, 1 to 9: refused with so many limits below 0, r: refused by the numbers, u: below 0 and still accepted:\n   ", join((ok[i] ? (low[i] > 0 ? 'u' : 'A') : low[i] == 0 ? 'r' : Char('0' + min(low[i], 9)) for i in 1:min(80, n))))
    for I in (1:30, 31:60, 61:100, 101:200, 201:500, 501:n); J = intersect(I, 1:n); isempty(J) && continue
        K = filter(i -> i > 1, J); after_no = filter(i -> !ok[i-1], K); after_yes = filter(i -> ok[i-1], K)
        @printf("   rounds %4d to %4d: refused %.3f, below 0 %.3f; refused after a refusal %.2f, after an acceptance %.2f\n", first(J), last(J), rate(.!ok[J]), rate(low[J] .> 0), rate(.!ok[after_no]), rate(.!ok[after_yes])); end
end
