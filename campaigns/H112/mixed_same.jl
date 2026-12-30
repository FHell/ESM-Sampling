# X71: the chain stopped and gone on has the bits of the one that ran through; beside them the chain without a mixed year.   julia mixed_same.jl DIR
using Serialization, Statistics
a, b, c = (deserialize(joinpath(ARGS[1], x, "K_E68.jls")) for x in ("one", "two", "none")); println("same bits after a restart: ", a.kap == b.kap && a.force == b.force && a.state.mixed.B == b.state.mixed.B); D = a.widths[end][2]
for j in (2, 5, 10, 20, 24, 44, 46); println("after step ", j - 1, ": capacities apart by ", round(sqrt(mean(abs2, (a.kap[:, j] .- c.kap[:, j]) ./ D)); digits=4), " widths, forces by ", round(sqrt(mean(abs2, D .* (a.force[:, j] .- c.force[:, j]))); digits=4)); end
