# The HEAD of theory/scripts/check_large_law.py from prepare_curvature.jl's file.   julia head.jl DATA.jls HEAD
using Serialization; d = deserialize(ARGS[1]); open(io -> write(io, Int64(length(d.c)), Int64(0), d.own, d.c, d.lo, d.hi, d.cost), ARGS[2], "w"); open(io -> foreach(x -> println(io, x), d.names), ARGS[2] * ".txt", "w")
