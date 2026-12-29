# The thicker wall (src/walls.jl), without a card: the force on the coordinate against differences of the potential, a force carried over from another wall, the law of c the same for every wall, w = W the old thing itself. Deterministic.   julia test/walls.jl
using Test, Random, LinearAlgebra; include("../src/walls.jl"); include("../scripts/pick.jl"); module Moves; using LinearAlgebra; end
pick!(Moves, joinpath(@__DIR__, "..", "..", "src", "longstep.jl"), (:place, :capacity, :on_place))
@testset "walls" begin
    rng = Xoshiro(2); n = 40; w = 10 .^ (3 .* rand(rng, n)); D = w .* 25 .^ rand(rng, n); D[1:5] .= 0.5 .* w[1:5]; W = walls(w, D, 0.25); @test walls(w, D, 0.0) === w && all(W .>= w) && all(D ./ W .<= 4 + 1e-12) && W[1:5] == w[1:5] && any(W .> 2 .* w); @test_throws ErrorException walls(w, D, -1.0)
    for near in (1e-3, 0.1, 1.0, 8.0)
        c = max.(0.1, near .* W .* (0.5 .+ rand(rng, n))); a, m = 1 ./ D, 2 .* D .* rand(rng, n); f(x) = -a .* (x .- m) ./ D       # a bell per capacity: log law -(x - m)^2 / 2 D^2
        for v in (w, W)
            V(z) = (x = Moves.capacity(v, z); -a .* (x .- m) .^ 2 ./ 2D .+ log.(-expm1.(-x ./ v)))      # with log dc/dz
            z = Moves.place(v, big.(c)); vb = v; e = big.(v) .* big"1e-15"; fd = (V(z .+ e) .- V(z .- e)) ./ 2e; @test Moves.on_place(v, c, f(c)) ≈ Float64.(fd) rtol = 1e-7; @test Moves.capacity(v, Moves.place(v, c)) ≈ c rtol = 1e-8
        end
        F = Moves.on_place(w, c, f(c)); @test rewalled(w, W, c, F) ≈ Moves.on_place(W, c, f(c)) rtol = 1e-7; @test rewalled(w, w, c, F) === F; @test rewalled(W, w, c, rewalled(w, W, c, F)) ≈ F rtol = 1e-7
    end
end
