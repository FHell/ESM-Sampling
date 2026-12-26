# the state before a round, kept by a replay (runs/H71/stretch/replay.jl), as a record that pair_split.jl reads:   state.jl RECORD.jls STATE.jls OUT.jls
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization
s, b = deserialize(ARGS[1]), deserialize(ARGS[2]); serialize(ARGS[3], merge(s, (; b.x, b.u, b.round, passes=b.round, gauss=merge(s.gauss, (; b.z)))))
