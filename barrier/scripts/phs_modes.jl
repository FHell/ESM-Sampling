# Is the slow pumped storage contrast a joint movement of all stores or an exchange between them (E65)? Half-year level contrasts "K PHS n" of the single stores from the recorded
# rounds of stage_c.jl: tau of their sum, of the single stores, and of 20 random differences (each store divided by its standard deviation, the part along the sum's weights removed).
#   nice -n 19 julia --project=. -t 1 barrier/scripts/phs_modes.jl DIR [name=REGEX] [burn=300] [carrier=PHS]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, Random
const BR = Barrier
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); want = Regex(get(o, "name", ".")); burn = parse(Int, get(o, "burn", "300")); car = get(o, "carrier", "PHS"); runs = Dict{String,Dict{Char,String}}()
    for (p, _, q) in walkdir(args[1]), f in q; m = match(r"^C_([AB])_(.*)\.jls$", f); m === nothing || !occursin(want, m[2]) || (get!(runs, m[2], Dict{Char,String}())[m[1][1]] = joinpath(p, f)); end
    for (name, r) in sort!(collect(runs); by=first)
        length(r) == 2 || continue; s = [deserialize(r[c]) for c in "AB"]; id = findall(startswith("K $car "), s[1].names); Y = [Float64.(z.X[id, burn+2:end]) for z in s]
        sd = [sqrt(mean(var(y[i, :]) for y in Y)) for i in eachindex(id)]; ok = findall(>(0), sd); T(w) = BR.tau_of([vec(w' * y) for y in Y]); t = T(ones(length(id))); one = [T(1.0 .* (eachindex(id) .== i)).τ for i in ok]
        rng = Xoshiro(5); dif = map(1:20) do _                                    # weights g/sd with g orthogonal to sd: the sum's own direction in units of the spreads
            g = zeros(length(id)); g[ok] = randn(rng, length(ok)); g .-= sd .* (dot(g, sd) / dot(sd, sd)); T([i in ok ? g[i] / sd[i] : 0.0 for i in eachindex(id)]).τ end
        big = ok[argmax(sd[ok])]; joint = mean(var(vec(sum(y; dims=1))) for y in Y) / sum(abs2, sd)
        @printf("%-34s rounds %5d  sum %5.1f±%.1f%-2s  differences median %5.1f, largest %5.1f  single stores (%d) median %5.1f, largest %5.1f, biggest spread %5.1f  var(sum)/sum of var %.2f\n", name, size(Y[1], 2), t.τ, t.se, t.flag, median(dif), maximum(dif), length(ok), median(one), maximum(one), one[findfirst(==(big), ok)], joint)
    end
end
main(ARGS)
