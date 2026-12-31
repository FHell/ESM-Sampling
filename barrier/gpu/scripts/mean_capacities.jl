# The mean capacities of capacity runs as a near= file (caps, c) of scripts/prepare_first.jl for another data file of the same grid: what a screening of weather years stands on (screen_years.jl; X82).
#   julia mean_capacities.jl DATA.jls OUT.jls FROM RECORD.jls ...       DATA: of extract_series.jl; FROM: the steps after it count. Matched by carrier and node; the bounds are DATA's, a mean beyond them is an error.
include("cpu_side.jl")
function main(a)
    d = deserialize(a[1]); caps = BR.free_caps(d); key(z) = (z.carrier, z.node); means = map(a[4:end]) do f; q = deserialize(f); allunique(key.(q.caps)) || error("two capacities of a kind at a node"); m = vec(mean(q.kap[:, parse(Int, a[3])+2:end]; dims=2)); Dict(key(z) => x for (z, x) in zip(q.caps, m)); end      # column 1 is step 0
    all(m -> keys(m) == Set(key.(caps)), means) || error("other capacities"); c = [mean(m[key(z)] for m in means) for z in caps]; all(z.lo <= x <= z.hi for (z, x) in zip(caps, c)) || error("beyond the bounds: $([(key(z), x, z.hi) for (z, x) in zip(caps, c) if !(z.lo <= x <= z.hi)])")
    serialize(a[2], (; caps, c, from=abspath.(a[4:end]), after=parse(Int, a[3]))); for k in unique(z.carrier for z in caps); i = [z.carrier == k for z in caps]; @printf("%-8s %9.1f GW; runs %s\n", k, sum(c[i]) / 1e3, join((@sprintf("%.1f", sum(m[key(z)] for z in caps if z.carrier == k) / 1e3) for m in means), " ")); end
end
main(ARGS)
