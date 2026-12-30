# H112: point (a) of the arrival (X65, theory/NEXT_EXPERIMENTS.md), written after step 121 and before any later step was looked at. For every block of 100 steps: the mean of each kind's sum over its last 50 steps against the mean over the 50 before, in spreads of the model law of H109's 224 products (campaigns/H112/spread.py); at most 2 for every kind. The limit was 1 and a point (b) asked for 64 new products until 19:30 (theory/NEXT_EXPERIMENTS.md, X65, "Point 1 changed": chains long arrived fail both); changed before any step after 160 was looked at.
#   julia campaigns/H112/arrival.jl spread.txt K_E68.jls K_big.jls
using Serialization, Statistics, Printf
spread = Dict(p[1] => parse(Float64, p[2]) for p in split.(readlines(ARGS[1])))
for f in ARGS[2:end]
    q = deserialize(f); car = [c.carrier for c in q.caps]; n = findlast(>(0), vec(sum(q.its; dims=1))) - 1; kinds = unique(car); println(f, ": $n steps, eps $(q.set.eps), centre open: ", q.state.open)
    for e in 100:100:n
        m(t) = [mean(sum(q.kap[car.==k, t.+1]; dims=1)) / 1e3 for k in kinds]; a, b = m(e-99:e-50), m(e-49:e); z = (b .- a) ./ [spread[k] for k in kinds]
        println("  steps $(e-99) to $e: ", all(abs.(z) .<= 2) ? "standing" : "moving", "; ", join([@sprintf("%s %.2f to %.2f GW (%+.2f)", k, a[j], b[j], z[j]) for (j, k) in enumerate(kinds)], ", "), @sprintf("; squared velocity %.3f", mean(abs2, q.vel[:, e-48:e+1])))
    end
end
