# Experiment E51 (docs/barrier_test.md): dispatch with a density that vanishes at the limits, sampled in rounds.
#   core.jl   the sampler; knows a polytope only        order.jl  elimination orders and symbolic analysis
#   line.jl   the exact draw on a line                  build.jl  the test systems B1-B4
#   lp.jl     LP optimum and interior starts (HiGHS)    run.jl    runs, observables, the equilibrium identity
#   exact.jl  exact mean cost at b = 0 of B1 and B2       pairs.jl  energy of a store moved between two steps (b = 0)
#   local.jl  directions of single steps and of one chain over the year per store node, instead of the full tree
#   gauss.jl  the other round: all coordinates in one Gaussian draw, given one variable per limit (b = 0)
#   thin.jl   which level limits need no variable there
#   cg.jl     its solve without the factor of the year
#   volumetric.jl  means of the dispatch from one convex problem, and draws from centres with random weights
#   capacity.jl  the same solver with free capacities (after real.jl)
#   longstep.jl  capacities that move at their own temperature, the dispatch brought along
#   real.jl   stage C: the 40 nodes x 24 h of campaign H32
module Barrier
using LinearAlgebra, SparseArrays, Random, Statistics, Printf, Serialization
import JuMP, HiGHS
import SpecialFunctions: erf, erfcinv
include("order.jl")
include("line.jl")
include("core.jl")
include("pairs.jl")
include("build.jl")
include("local.jl")
include("thin.jl")
include("cg.jl")
include("gauss.jl")
include("volumetric.jl")
include("real.jl")
include("capacity.jl")
include("longstep.jl")
include("lp.jl")
include("run.jl")
include("exact.jl")
end
