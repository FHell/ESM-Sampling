# Independent look at stored runs: autocorrelation time by batch means (no lag sum), B batches per start after the burn-in; the mean cost.
#   julia --project=. -t 1 barrier/scripts/batch_tau.jl [B] FILE...
using Serialization, Statistics, Printf
let a = copy(ARGS); B = tryparse(Int, a[1]) === nothing ? 12 : parse(Int, popfirst!(a))
    for f in a
        r = deserialize(f); X = [Float64.(x[:, 1001:end]) for x in r.X]; L = minimum(size(x, 2) for x in X) ÷ B
        tau = map(eachindex(r.names)) do i
            v = [x[i, :] for x in X]; m = mean(mean.(v)); s2 = mean(mean(abs2, y .- m) for y in v)
            L * mean(mean(abs2, [mean(y[(b-1)*L+1:b*L]) for b in 1:B] .- m) for y in v) / s2
        end
        nm = tau[1:r.nobs]; se = std(reduce(vcat, [[mean(x[1, (b-1)*L+1:b*L]) for b in 1:B] for x in X])) / sqrt(2B)
        @printf("%-40s batch %5d | cost %5.1f | %s | random: median %5.1f max %5.1f | log u max %5.1f | mean cost %.4f ± %.4f\n", replace(basename(f), ".jls" => ""), L, nm[1],
                join([@sprintf("%s %.0f", first(split(r.names[i], " TWh")), nm[i]) for i in 2:r.nobs], ", "),
                (rd = [tau[i] for i in eachindex(r.names) if startswith(r.names[i], "random")]; median(rd)), maximum(rd), maximum([tau[i] for i in eachindex(r.names) if startswith(r.names[i], "log")]; init=NaN),
                mean(mean(x[1, :]) for x in X), se)
    end
end
