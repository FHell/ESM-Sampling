# Experiment E51 (docs/barrier_test.md): dispatch with a density that vanishes at the limits, sampled in rounds.
#   core.jl   the sampler; knows a polytope only        order.jl  elimination orders and symbolic analysis
#   line.jl   the exact draw on a line                  build.jl  the test systems B1-B4
#   lp.jl     LP optimum and interior starts (HiGHS)    run.jl    runs, observables, the equilibrium identity
#   exact.jl  exact mean cost at b = 0 of B1 and B2
module Barrier
using LinearAlgebra, SparseArrays, Random, Statistics, Printf, Serialization
import JuMP, HiGHS
include("order.jl")
include("line.jl")
include("core.jl")
include("build.jl")
include("lp.jl")
include("run.jl")
include("exact.jl")
end
