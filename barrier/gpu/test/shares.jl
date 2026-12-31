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

@testset "held, slope $slope" for slope in (true, false)
    rng = Xoshiro(2); M = 7; Q = holding(M, 30, 100, 4; slope); Y, Z, ran = Vector{Float64}[], Vector{Float64}[], Int[]; g, u = [0.2, 0.9, 1, 0.5], [0.3, 2, 1, 0.7]; h = zeros(4); base_ = nothing
    for step in 101:220
        z = [3.0, -50, 0.1, 7] .+ randn(rng, 4); d = plainly(Z, Y, z, slope); @test expected(Q, z) ≈ d .+ h rtol = 1e-9; sc = 100 .* rand(rng, 4); base = sc .+ expected(Q, z) ./ u; @test priced_(Q, step, base, nothing) == base
        x = rand(rng); on = due(Q, step, x); @test on == due(Q, step, 0.0) == (step <= 130 || (step - 130) % M == 0) && chance(Q, step) == (step <= 130 ? 1.0 : 1 / M); on || continue
        s = sc .+ rand(rng, 4) ./ u ./ 10; y = u .* (s .- sc); @test priced_(Q, step, base, s .- base) ≈ s rtol = 1e-12; q = learn!(Q, step, z, y, u .* (s .- base)); @test !q.doubled
        @test Q.last[:, mod1(Q.n, 20)] ≈ (y .- d) .- h atol = 1e-9; push!(Y, y); push!(Z, z); push!(ran, step); h = y .- plainly(Z, Y, z, slope); @test Q.h ≈ h atol = 1e-9; @test expected(Q, z) ≈ y rtol = 1e-9      # at the same place what was measured
    end; @test ran == [101:130; 137:M:220]
    X = Shares(kept(Q)); z = randn(rng, 4); a, b = [(learn!(x, 300, z, z, z ./ 9); (kept(x), expected(x, z .+ 1), due(x, 306, 0.0), due(x, 307, 1.0))) for x in (Q, X)]; @test isequal(a, b) && !a[3] && a[4]
    old = Base.structdiff(kept(Shares(0.2, 30, 5, 4)), (; every=0, h=0, at=0)); @test isequal(kept(Shares(old)), kept(Shares(0.2, 30, 5, 4)))      # records from before
    Q = holding(5, 30, 0, 200; slope); none = zeros(200); big(n, x) = (v = zeros(200); v[1:n] .= x; v); for i in 1:29; @test !learn!(Q, i, none, none, big(200, 9.0)).doubled; end; Q.last .= big(3, 0.49); y = learn!(Q, 30, none, none, big(3, 0.49)); @test !y.doubled && Q.every == 5
    Q.last .= big(2, 9.0); @test !learn!(Q, 31, none, none, big(2, 9.0)).doubled; Q.last .= big(3, 0.51); y = learn!(Q, 35, none, none, big(3, 0.51)); @test y.doubled && Q.every == 2 && Q.p == 0.5 && !due(Q, 36, 0.0) && due(Q, 37, 0.0); for _ in 1:4; learn!(Q, 40, none, none, big(3, 0.6)); end; @test Q.every == 1 && Q.p == 1.0
    # one first step (always = 1; H112): the first residuals, made with nothing learned, never halve M; the same ones later do
    Q = holding(20, 1, 400, 200; slope); for n in 1:40; step = 401 + 20 * (n - 1); y = learn!(Q, step, none, none, big(27, n <= 5 ? 3.0 : 0.1)); @test !y.doubled && isnan(y.beyond) == (n < 25) && Q.every == 20; end
    y = learn!(Q, 1201, none, none, big(27, 3.0)); @test y.doubled && Q.every == 10
    @test_throws ErrorException holding(0, 30, 0, 4)
end

@testset "level: the line in log(1 + kappa / w)" begin
    rng = Xoshiro(3); w = [1.0, 2, 3, 4]; Q = holding(5, 30, 0, 4; w); P, Y = Vector{Float64}[], Vector{Float64}[]; h = zeros(4)
    "as the text of X64 says, the first 10 left out once there are 20 later ones"
    function plain(p); isempty(P) && return zero(p); k = length(P) >= 30 ? (11:length(P)) : eachindex(P); m(f) = sum(f(P[i], Y[i]) for i in k) ./ length(k); a, b = m((p, y) -> p), m((p, y) -> y); V = m((p, y) -> (p .- a) .^ 2); C = m((p, y) -> (p .- a) .* (y .- b)); return length(k) == 1 ? b : b .+ C ./ (V .+ 0.01 .* (V .+ sum(V) / 4)) .* (p .- a); end
    for step in 1:150
        c = exp.(3 .* randn(rng, 4)); p = abscissa(Q, c, nothing); @test p == log1p.(c ./ w); @test expected(Q, p) ≈ plain(p) .+ h rtol = 1e-7; due(Q, step, 0.0) || continue
        y = randn(rng, 4); learn!(Q, step, p, y, zeros(4)); push!(P, p); push!(Y, y); h = y .- plain(p); @test Q.h ≈ h atol = 1e-7; @test expected(Q, p) ≈ y rtol = 1e-7
    end
    X = Shares(kept(Q)); @test X.w == w && isequal(kept(X), kept(Q)) && expected(X, ones(4)) == expected(Q, ones(4)); z = ones(4); @test abscissa(holding(5, 30, 0, 4), w, z) === z
    @test isempty(Shares(Base.structdiff(kept(holding(5, 30, 0, 4)), (; w=0))).w)      # records of X63
    Q = holding(5, 30, 0, 2; w=[1.0, 1.0]); for i in 1:3; learn!(Q, i, [1.0, 2.0], [3.0, 4.0], zeros(2)); end; @test learned(Q, [5.0, 0.0]) == [3.0, 4.0]      # nothing has moved: the constant
    # small capacities: bounded where z is not
    @test all(isfinite, learned(Q, abscissa(Q, [1e-300, 1e-300], nothing))); @test_throws ErrorException holding(5, 30, 0, 4; w=[1.0]); @test_throws ErrorException holding(5, 30, 0, 1; w=[1.0], slope=false)
end

@testset "the line alone, $(isempty(w) ? "in z" : "in log(1 + kappa / w)")" for w in (Float64[], [1.0, 2, 3, 4])
    # X80's arm F: the same as without it up to step 480; then a line of 80, 130, ..., 480 and of 680, 880, ..., 1480, nothing held, the other measurements without influence on anything but the residuals kept for the watch
    new_() = holding(50, 30, 0, 4; w); R, Q, B = new_(), alone!(new_(), 480, 200), alone!(new_(), 480, 200); rng, other = Xoshiro(5), Xoshiro(6); u = [0.2, 0.9, 1, 0.5]; P, Y, inside, blind = Vector{Float64}[], Vector{Float64}[], Int[], Int[]; same = true; X = nothing
    "the straight line through the points by least squares, its slope held back as in the text, from the matrix of the problem and not from sums"
    function fit(z); map(eachindex(z)) do i; p, y = getindex.(P, i), getindex.(Y, i); V(j) = (a = getindex.(P, j); sum(abs2, a .- sum(a) / length(a)) / length(a)); a, b = [ones(length(p)) p] \ y; m = sum(p) / length(p); return a + b * m + b * (isempty(w) ? V(i) / (V(i) + 0.1) : V(i) / (V(i) + 0.01 * (V(i) + sum(V, 1:4) / 4))) * (z[i] - m); end; end
    for step in 1:1500
        c = exp.(2 .* randn(rng, 4)); z = abscissa(Q, c, log.(c)); sc = 100 .* rand(rng, 4); d = expected(Q, z, step); base = sc .+ d ./ u; on = due(R, step, 0.0); @test on == due(Q, step, 0.0) == due(B, step, 0.0); @test lone(Q, step) == (step > 480)
        step <= 480 ? (same &= d == expected(R, z, step) == expected(R, z)) : (@test d ≈ fit(z) rtol = 1e-6; @test d == expected(B, z, step)); on || (@test priced_(Q, step, base, nothing) == base; continue)
        y = 0.1 .* z .+ randn(rng, 4) ./ 15; res = (y .- d) ./ u; @test step <= 480 ? priced_(Q, step, base, res) == priced_(R, step, base, res) : priced_(Q, step, base, res) == base      # its own prices do not count either where the line stands alone
        in_ = enters(Q, step); step > 480 && push!(in_ ? inside : blind, step); step > 30 && in_ && (push!(P, z); push!(Y, y)); before = deepcopy(kept(Q)); q = learn!(Q, step, z, y, u .* res); learn!(R, step, z, y, u .* res)
        yb = in_ ? y : 1e3 .* randn(other, 4); learn!(B, step, in_ ? z : 7 .* z, yb, step > 480 ? fill(9.0, 4) : u .* res); step <= 480 && (same &= all(isequal(getfield(kept(Q), k), getfield(kept(R), k)) for k in keys(kept(R)))); @test Q.at == step && !q.doubled
        step > 480 && @test all(k in (:n, :at, :last) || in_ && k in (:apart, :m, :entered) || isequal(getfield(before, k), getfield(kept(Q), k)) for k in keys(before)); step == 730 && (X = Shares(kept(Q)))
        X === nothing || step <= 730 || (learn!(X, step, z, y, u .* res); @test isequal(kept(X), kept(Q)) && expected(X, z, step + 1) == expected(Q, z, step + 1))      # a restart
    end
    @test same && inside == 680:200:1480 && blind == [s for s in 530:50:1480 if s ∉ inside] && length(blind) == 15 && Q.m == 14 && Q.every == 50 && B.every == 50      # residuals of 9 widths: B keeps M
    @test !haskey(kept(R), :alone) && Shares(kept(R)).alone == 0; @test_throws ErrorException alone!(new_(), 150, 200); @test_throws ErrorException alone!(new_(), 480, 20); @test_throws ErrorException alone!(Shares(0.1, 30, 0, 4), 480, 200)
    # a year that measures 25 steps later: again the first one in every stretch of 200
    Q = alone!(new_(), 480, 200); s_ = Int[]; for step in 1:1500; step == 31 && (Q.at -= 25); due(Q, step, 0.0) || continue; enters(Q, step) && step > 480 && push!(s_, step); learn!(Q, step, randn(rng, 4), randn(rng, 4), zeros(4)); end; @test s_ == [705, 905, 1105, 1305]
end

@testset "the line alone, from the later half" begin      # theory/34 par. 34.16: a measurement in 100 steps, every one enters; of m only the last max(8, half) count
    new_() = holding(100, 1, 0, 4; w=[1.0, 2, 3, 4]); half_() = alone!(new_(), 400, 100; half=true); rng = Xoshiro(7); Q, R = half_(), new_(); Z, Y = Vector{Float64}[], Vector{Float64}[]; u = [0.2, 0.9, 1, 0.5]; counts = Int[]; most = 0
    for step in 1:4000
        z = [3.0, -5, 0.1, 7] .+ randn(rng, 4) ./ 3; d = expected(Q, z, step); step <= 400 && @test d == expected(R, z, step)
        if step > 400; n = length(Z); T = max(1, n - max(8, cld(n, 2)) + 1):n; mz, my = sum(Z[T]) ./ length(T), sum(Y[T]) ./ length(T); V = sum(x -> (x .- mz) .^ 2, Z[T]) ./ length(T); b = sum(((x, y),) -> (x .- mz) .* (y .- my), zip(Z[T], Y[T])) ./ length(T) ./ (V .+ 0.01 .* (V .+ sum(V) / 4)); @test d ≈ my .+ b .* (z .- mz) rtol = 1e-6; end
        due(Q, step, 0.0) || continue; y = 0.1 .* z .+ randn(rng, 4) ./ 15; length(Z) < 5 && (y = y .+ 1e3); @test enters(Q, step); learn!(Q, step, z, y, y .- d); step <= 400 && learn!(R, step, z, y, y .- d); step > 1 && (push!(Z, z); push!(Y, y)); push!(counts, used(Q)); most = max(most, length(Q.points))
        step == 2101 && (Q = Shares(deepcopy(kept(Q))))      # a restart
        step > 400 && @test maximum(abs, expected(Q, z, step + 1)) < 5 || length(Z) < 5 + 8 || error("the early measurements are still in the line at step $step, $(length(Z)) of them")
    end
    println("of 1 to $(length(Z)) measurements count: ", counts[2:end]); @test length(Z) == 39 && counts[end] == 20 == most && Q.m == 39 && size(kept(Q).points) == (20,) && !haskey(kept(alone!(new_(), 400, 100)), :half) && !Shares(kept(alone!(new_(), 400, 100))).half
end
