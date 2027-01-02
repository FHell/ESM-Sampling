# X85: capacities to start from, as near= of prepare_first.jl (centre=inside).   julia start.jl HIDDEN.jls RECORD.jls OUT.jls 0|DRAW       0: their mean, n: the start of draw n; RECORD: for the capacities' limits
using Serialization, Printf
h, s = deserialize.(ARGS[1:2]); n = parse(Int, ARGS[4]); [(String(z.carrier), z.node) for z in h.caps] == [(String(z.carrier), z.node) for z in s.caps] || error("other capacities")
c = n == 0 ? copy(h.mean) : h.start[:, n]; all(z -> z[1].lo <= z[2] <= z[1].hi, zip(s.caps, c)) || error("outside the limits"); serialize(ARGS[3], (; s.caps, c)); car = [String(z.carrier) for z in s.caps]
println("start $n, GW: ", join((@sprintf("%s %.1f", k, sum(c[car.==k]) / 1e3) for k in unique(car)), ", "))
