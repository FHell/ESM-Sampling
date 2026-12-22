"""
The move ladder (E48, docs/move_ladder.md): standalone test systems and moves for rungs R0-R4.
Include this file (`include("ladder/src/MoveLadder.jl")`) under `julia --project=.`.
"""
module MoveLadder

using Random, Statistics, Printf
import TOML
using JuMP, HiGHS

include("system.jl")
include("tilt.jl")
include("local.jl")
include("windows.jl")
include("nested.jl")
include("traj.jl")
include("rungs.jl")
include("lp.jl")
include("run.jl")

end
