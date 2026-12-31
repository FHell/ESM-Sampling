# The Gaussian round (`step!` of a `Gauss` in barrier/src/gauss.jl, with the solve of cg.jl on the levels alone) on one GPU. The state stays there between the rounds. The CPU code is the reference; everything here equals
# it to round-off, but for the ways named below. Layout: matrices with the time step as the last index; levels in the order of `Cheap.stores`.
#   passes.jl   the order of the work with a step's factor: tables, made once on the CPU
#   problem.jl  the fixed data of a problem on the GPU, the state of a round, vectors between the CPU's order and this one
#   steps.jl    factors of the steps with capped limits (`Tiny`), and what one right-hand side per step needs: the parts of an iteration
#   energies.jl answers of the steps to many right-hand sides: energies of the blocks and of the coarse vectors
#   rings.jl    cyclic chains with row sums: factorisation and solve
#   levels.jl   `setup!`, `solve!`
#   numbers.jl  random numbers from (seed, round, stream, index)
#   thin.jl     which level limits get a variable
#   round.jl    the round: `round!`
#   centre.jl   the search for the centre with the same set-up and solve
#   record.jl   what a chain leaves on disk: observables of every round, kept states, the record from which it goes on
#   walls.jl    the thickness of the wall at zero in the coordinate of the capacities
#   shares.jl   rounds in a share of the capacity steps: the coin, the learned correction, the watch
#   capacity.jl capacities that move at their own temperature: a step of them, the search and the rounds one after the other on one solver
#   split.jl    one weather year split over several cards: what the tasks of the cards tell each other
#   years.jl    a list of weather years in place of one: their mean force, in turns on one card or side by side on several
# Other ways than the CPU's, same matrices: the energies of the coarse vectors from the forward half of the solves, tested by random vectors, and from full answers, as sums of squares, where the test fails or that is cheaper (there: the forces where the digits allow it); small blocks as rings with row sums (there: sparse factors); rings by
# inverses of their blocks.
module BarrierGPU
using CUDA, LinearAlgebra, Printf, Random, Serialization, SparseArrays, Statistics
include("passes.jl")
include("split.jl")
include("problem.jl")
include("steps.jl")
include("energies.jl")
include("rings.jl")
include("levels.jl")
include("window.jl")
include("numbers.jl")
include("thin.jl")
include("round.jl")
include("centre.jl")
include("record.jl")
include("shares.jl")
include("walls.jl")
include("mixed.jl")
include("capacity.jl")
include("years.jl")
end
