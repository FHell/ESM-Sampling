# theory/31 par. 31.12: refused rounds of the real runs. Refusals read off as in barrier/scripts/refusals.jl (series that no level shift touches stay equal). Printed: P(refused | refused h rounds before) for h = 1..4, and for h = 2, 3
# only if a round between was accepted (does it hang on the state or on the variables carried over by the reflection?); hazard P(refused | j refusals in a row so far); share of rounds in rows of >= 3 and >= 5; worst window of 50 rounds.
#   julia --project=. theory/scripts/check_refusal_rows.jl RECORD.jls ...        15 s
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, Printf
tot = zeros(Int, 12, 2); lag = zeros(Int, 6, 2); via = zeros(Int, 4, 2); all_ = [0, 0]
for p in ARGS
    s = deserialize(p); X = s.X; W = [abs.(diff(X[i, :])) .<= 1e-7 * (std(X[i, :]) + 1e-300) for i in axes(X, 1)]; sh = mean.(W); good = [i for i in axes(X, 1) if std(X[i, :]) > 0 && 0.02 < sh[i] < 0.3]; r = vec(mean(reduce(hcat, W[good]); dims=2)) .> 0.5; n = length(r); q = mean(r); all_ .+= [sum(r), n]
    for h in 1:6, t in 1:n-h; r[t] && (lag[h, 1] += r[t+h]; lag[h, 2] += 1); end
    for h in 2:4, t in 1:n-h; r[t] && !all(r[t+1:t+h-1]) && (via[h, 1] += r[t+h]; via[h, 2] += 1); end
    c = 0; rows = Int[]; for t in 1:n; c > 0 && (tot[min(c, 12), 2] += 1; r[t] && (tot[min(c, 12), 1] += 1)); c = r[t] ? c + 1 : (c > 0 && push!(rows, c); 0); end; w = maximum(mean(r[t:t+49]) for t in 1:n-49)
    @printf("%-28s rounds %d refused %.3f | share of rounds in rows >= 3: %.4f, >= 5: %.4f | accepted steps per round %.3f | worst 50 rounds: %.2f refused\n", basename(dirname(p)), n, q, sum(rows[rows .>= 3]; init=0) / n, sum(rows[rows .>= 5]; init=0) / n, 1 - q, w)
end
q = all_[1] / all_[2]; f(v) = @sprintf("%.3f +- %.3f (%d)", v[1] / v[2], sqrt(q * (1 - q) / v[2]), v[2]); println("pooled, refused ", round(q; digits=4)); for h in 1:6; println("  refused ", h, " rounds before: ", f(lag[h, :]), h in 2:4 ? "   with an accepted round between: " * f(via[h, :]) : ""); end
for j in 1:12; tot[j, 2] > 0 && println("  after a row of ", j, " so far: ", tot[j, 1], " of ", tot[j, 2]); end
