# Rounds in a share of the capacity steps (src/shares.jl), without a card: the coin, the learned correction, the force's mean over the coin, the watch, the restart. Deterministic.   julia test/shares.jl
using Test, Random; include("../src/shares.jl")
"what the text of X58 says d is before a step: the mean of all differences so far, the first 10 left out once there are 20 later ones"
plain_mean(D) = isempty(D) ? zeros(4) : (k = length(D) >= 30 ? D[11:end] : D; reduce(+, k) ./ length(k))
@testset "shares, learned as force $form" for form in (true, false)
    rng = Xoshiro(1); Q = Shares(0.1, 30, 100, 4; force=form); D = Vector{Float64}[]; w = [1.0, 2, 3, 4]; local g; force(s) = g .* (3e-4 .* (s .- 7.0)) .+ (1 .- g) ./ w; r = 0
    for step in 101:220
        c = exp.(3 .* randn(rng, 4)); g = -expm1.(-c ./ w); d = form ? plain_mean(D) ./ g : plain_mean(D); @test learned(Q, g) ≈ d; q = chance(Q, step); @test q == (step <= 130 ? 1.0 : 0.1) && due(Q, step, 0.0) && !due(Q, step, prevfloat(1.0)) == (q < 1) && due(Q, step, 0.0999) && due(Q, step, 0.1) == (q == 1)
        sc, s = 100 .* rand(rng, 4), 100 .* rand(rng, 4); base = sc .+ learned(Q, g); with, without = force(priced_(Q, step, base, s .- base)), force(priced_(Q, step, base, nothing)); @test q .* with .+ (1 - q) .* without ≈ force(s) rtol = 1e-12
        before = deepcopy(kept(Q)); step <= 130 || step % 7 == 0 || continue; y = learn!(Q, step, g, s .- sc, fill(0.5, 4)); r += 1; push!(D, form ? g .* (s .- sc) : s .- sc); @test Q.n == length(D) == r && !y.doubled && isnan(y.beyond) == (step < 130) && before.p == Q.p
    end; println("$r steps with rounds of 120")
    Q = Shares(0.1, 30, 0, 200; force=form); one_ = ones(200); big(n, x) = (v = zeros(200); v[1:n] .= x; v); for i in 1:29; @test !learn!(Q, i, one_, zeros(200), big(200, 9.0)).doubled; end      # never before the first steps are over
    Q.last .= 0; for i in 1:20; @test !learn!(Q, 30 + i, one_, zeros(200), big(2, 9.0)).doubled; end      # 1 % is not more than 1 %
    y = nothing; for i in 1:20; y = learn!(Q, 60 + i, one_, zeros(200), big(3, 0.99)); y.doubled && break; end; @test !y.doubled && Q.p == 0.1
    Q.last .= 0; y = learn!(Q, 90, one_, zeros(200), big(3, 4.4)); @test !y.doubled; y = learn!(Q, 91, one_, zeros(200), big(3, 4.4)); @test y.doubled && y.beyond == 0.015 && Q.p == 0.2 && chance(Q, 92) == 0.2      # 2 x 4.4^2 / 20 > 1
    Q.last .= big(3, 1.1); y = learn!(Q, 95, one_, zeros(200), big(3, 1.1)); @test y.doubled && y.scatter == 0 && Q.p == 0.4; for _ in 1:5; learn!(Q, 99, one_, zeros(200), big(3, 1.1)); end; @test Q.p == 1.0; learn!(Q, 99, one_, zeros(200), zeros(200)); @test Q.p == 1.0
    Z = Shares(kept(Q)); a, b = [(learn!(z, 100, one_, big(5, 2.0), big(5, 0.3)); kept(z)) for z in (Q, Z)]; @test isequal(a, b); @test_throws ErrorException Shares(0.0, 30, 0, 4)
end
