# included by the scripts of this folder: the package, the systems and the recorded runs
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Random; include(joinpath(@__DIR__, "blocks.jl")); BLAS.set_num_threads(1)
const DATA = "/p/projects/coen/esm/campaigns/H58/data"; const RUNS = "/p/tmp/hellmann/esm/runs"; const OUT = "/p/tmp/hellmann/esm/theory/prototype_weeks"
"problem, coldness, record of a run at this problem"
cases() = (; d40=("$RUNS/E68/free_n40_t24.jls", 0.0, "$RUNS/H67/H67-n40_t24-4160851_1/K_E68_e0.1_s4.jls"), h40=("$RUNS/H69/input/free_40_t1.jls", 95.28, "$RUNS/H108/run/K_big.jls"), d256=("$DATA/free_256_t24.jls", 20.9, first(p for p in readdir(only(filter(endswith("_1"), readdir("$RUNS/H86"; join=true))); join=true) if startswith(basename(p), "K_"))))
"40 nodes daily as in check_capacity_curvature.jl, at capacities of the end of a run at hourly steps (the same system)"
small_case() = (d = deserialize("$DATA/free_40_t24.jls"); q = deserialize("$RUNS/H108/run/K_big.jls"); (merge(d, (; beta=3.97 .* d.beta)), max.(q.kap[:, end], 1.0)))
