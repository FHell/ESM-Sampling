# Is a point settled (limits of the theory session, 2027-01-01, set after point 19)? The halves of the last 700 steps, sums of every kind: they may differ by 5 % of the sum or by so many spreads of it: three standard errors with the correlation times of H118. Spread of a sum: H118's times sqrt((sum of m / mean K) here over there).   exit 0: settled, 3: not
#   julia settled.jl REF.jls RECORD.jls [OTHER.jls N]     with OTHER: the means of the last N steps of both instead, within 2 spreads
using Serialization, Statistics, Printf
const S = Dict("onwind" => 6.8, "solar" => 14.4, "offwind" => 2.0, "gas" => 1.9, "battery" => 4.8, "H2" => 0.56); const LIMIT = Dict("onwind" => 1.0, "solar" => 0.7, "offwind" => 1.7, "gas" => 1.25, "battery" => 0.9, "H2" => 1.25)
function main(a)
    slack = parse(Float64, get(ENV, "SLACK", "1"))      # r here over that of REF: the spreads are smaller by its root
    r, q = deserialize.(a[1:2]); car = [z.carrier for z in q.caps]; two = length(a) > 2; two && (o = deserialize(a[3]); n = parse(Int, a[4])); ok = true; sums(q, k) = vec(sum(q.kap[car.==k, :]; dims=1)) ./ 1e3; size_(q, k, J) = mean(sums(q, k)[J]) / mean(q.K[car.==k])
    for k in unique(car)
        s = sums(q, k); x, y = two ? (mean(s[end-n+1:end]), mean(sums(o, k)[end-n+1:end])) : (mean(s[end-699:end-350]), mean(s[end-349:end])); sp = S[k] * sqrt(size_(q, k, length(s)-(two ? n : 700)+1:length(s)) / size_(r, k, 502:size(r.kap, 2)) / slack); m = (x + y) / 2; good = two ? abs(y - x) <= 2sp : abs(y - x) <= max(0.05m, LIMIT[k] * sp); ok &= good
        @printf("%-8s %s %.2f, %s %.2f GW, difference %.1f %% of the sum, %.2f spreads (spread %.2f)%s\n", k, two ? "this" : "first half", x, two ? "other" : "second", y, 100(y - x) / m, (y - x) / sp, sp, good ? "" : "  BEYOND"); end
    println(ok ? "within the limits" : "NOT within the limits"); ok || exit(3)
end
main(ARGS)
