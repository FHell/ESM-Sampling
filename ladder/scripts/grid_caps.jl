# Line limits of R5 (about 5 % and 20 % of the lines binding at the LP optimum), written to results/ladder/caps/.
#   julia --project=. ladder/scripts/grid_caps.jl [N...]
include(joinpath(@__DIR__, "..", "src", "MoveLadder.jl"))
using .MoveLadder
import TOML
for a in (isempty(ARGS) ? ["16", "64", "256", "1024", "4096"] : ARGS), v in ("b05", "b20")
    t = @elapsed r = MoveLadder.make_rung("R5", parse(Int, a), v)
    d = TOML.parsefile(joinpath("results", "ladder", "caps", "L$(r.sys.L)_seed1_$(v).toml"))
    println("N=", a, " ", v, " F=", r.sys.F, " binding ", d["binding"], " (", round(t; digits=1), " s)")
    flush(stdout)
end
