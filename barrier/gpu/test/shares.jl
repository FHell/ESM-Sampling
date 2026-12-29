# Rounds in a share of the capacity steps (src/shares.jl), without a card: the coin, the learned correction, the force's mean over the coin, the watch, the restart. Deterministic.   julia test/shares.jl
using Test, Random; include("../src/shares.jl")
"what the text of X58 says is expected at z before a step, from all differences so far, the first 10 left out once there are 20 later ones"
function plainly(Z, Y, z, slope)
    isempty(Z) && return zero(z); k = length(Z) >= 30 ? (11:length(Z)) : eachindex(Z); m(f) = [sum(f(Z[i][j], Y[i][j]) for i in k) / length(k) for j in eachindex(z)]; a, b = m((z, y) -> z), m((z, y) -> y)
    return b .+ (slope ? [sum((Z[i][j] - a[j]) * (Y[i][j] - b[j]) for i in k) / length(k) / (sum((Z[i][j] - a[j])^2 for i in k) / length(k) + 0.1) for j in eachindex(z)] : 0.0) .* (z .- a)
end
@testset "shares, slope $slope" for slope in (true, false)
    rng = Xoshiro(1); Q = Shares(0.1, 30, 100, 4; slope); Y, Z = Vector{Float64}[], Vector{Float64}[]; w, D, r = [1.0, 2, 3, 4], [2.0, 3, 1, 9], 3e-4; force(s, g) = g .* (r .* (s .- 7.0)) .+ (1 .- g) ./ w
    for step in 101:220
        c = exp.(3 .* randn(rng, 4)); g = -expm1.(-c ./ w); u = r .* g .* D; z = (c .+ w .* log.(g)) ./ D; y = expected(Q, z); @test y ≈ plainly(Z, Y, z, slope) rtol = 1e-9; q = chance(Q, step); @test q == (step <= 130 ? 1.0 : 0.1) && due(Q, step, 0.0) && !due(Q, step, prevfloat(1.0)) == (q < 1) && due(Q, step, 0.0999) && due(Q, step, 0.1) == (q == 1)
        sc, s = 100 .* rand(rng, 4), 100 .* rand(rng, 4); base = sc .+ y ./ u; with, without = force(priced_(Q, step, base, s .- base), g), force(priced_(Q, step, base, nothing), g); @test q .* with .+ (1 - q) .* without ≈ force(s, g) rtol = 1e-12
        before = deepcopy(kept(Q)); step <= 130 || step % 7 == 0 || continue; x = learn!(Q, step, z, u .* (s .- sc), fill(0.5, 4)); push!(Y, u .* (s .- sc)); push!(Z, z); @test Q.n == length(Y) && !x.doubled && isnan(x.beyond) == (step < 130) && before.p == Q.p
    end; println("$(Q.n) steps with rounds of 120")
    # y exactly linear in z: the slope comes out as variance / (variance + 0.1) of the true one, whatever the first ten steps were
    Q = Shares(0.1, 30, 0, 3; slope); a, b = [0.3, -2.0, 0.0], [-0.4, 0.05, 1.5]; zs = [[3.0 + sin(i), -50 + 4cos(2i), 0.01i] for i in 1:40]; for i in 1:40; learn!(Q, i, zs[i], i <= 10 ? fill(1e3, 3) : a .+ b .* zs[i], zeros(3)); end
    m = sum(zs[11:40]) ./ 30; v = sum(z -> (z .- m) .^ 2, zs[11:40]) ./ 30; z = m .+ [2.0, -7.0, 0.5]; @test expected(Q, z) ≈ a .+ b .* m .+ (slope ? b .* v ./ (v .+ 0.1) .* (z .- m) : 0.0) rtol = 1e-9
    Q = Shares(0.1, 30, 0, 200; slope); none = zeros(200); big(n, x) = (v = zeros(200); v[1:n] .= x; v); for i in 1:29; @test !learn!(Q, i, none, none, big(200, 9.0)).doubled; end      # never before the first steps are over
    Q.last .= 0; for i in 1:20; @test !learn!(Q, 30 + i, none, none, big(2, 9.0)).doubled; end      # 1 % is not more than 1 %
    y = nothing; for i in 1:20; y = learn!(Q, 60 + i, none, none, big(3, 0.99)); y.doubled && break; end; @test !y.doubled && Q.p == 0.1
    Q.last .= 0; y = learn!(Q, 90, none, none, big(3, 4.4)); @test !y.doubled; y = learn!(Q, 91, none, none, big(3, 4.4)); @test y.doubled && y.beyond == 0.015 && Q.p == 0.2 && chance(Q, 92) == 0.2      # 2 x 4.4^2 / 20 > 1
    Q.last .= big(3, 1.1); y = learn!(Q, 95, none, none, big(3, 1.1)); @test y.doubled && y.scatter == 0 && Q.p == 0.4; for _ in 1:5; learn!(Q, 99, none, none, big(3, 1.1)); end; @test Q.p == 1.0; learn!(Q, 99, none, none, none); @test Q.p == 1.0
    X = Shares(kept(Q)); a, b = [(learn!(x, 100, big(9, 1.5), big(5, 2.0), big(5, 0.3)); (kept(x), expected(x, big(9, 2.0)))) for x in (Q, X)]; @test isequal(a, b); @test_throws ErrorException Shares(0.0, 30, 0, 4)
end
