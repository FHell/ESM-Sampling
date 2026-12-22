# Deterministic checks of the start-memory estimator (scripts/replicas/start_memory_lib.jl; campaign H30,
# docs/system/data.md §8): synthetic chains planted from 4 sources with a known relaxation (seeded generator).
#   julia --project=. test/test_start_memory.jl      (standalone; not part of runtests.jl; seconds)
using Test, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "scripts", "replicas", "start_memory_lib.jl"))

const T = collect(10.0:10:3800)

"""
`nr` chains from each of 4 sources, `nj` coefficients at the records `T`: x_cj(t) = μ_j + u_j (a0_js m(t) + noise),
m(t) = Σ w e^{−t/τ} (`modes`: (w, τ); weights summing to less than 1: the rest is lost before the first
record), noise an AR(1) of sd σ and time 300 steps started at 0, u_j an arbitrary unit of coefficient j.
"""
function synth(modes; nr=4, nj=8, σ=0.2, seed=1)
    rng = MersenneTwister(seed)
    a = randn(rng, nj, 4); μ = 10 .* randn(rng, nj); u = 10 .^ (2 .* rand(rng, nj))
    src = repeat(1:4, nr)
    m = [sum(w * exp(-t / τ) for (w, τ) in modes; init=0.0) for t in T]
    ρ = exp(-10 / 300)
    X = map(src) do s
        e = zeros(nj, length(T)); y = zeros(nj)
        for i in eachindex(T)
            y = ρ .* y .+ sqrt(1 - ρ^2) * σ .* randn(rng, nj); e[:, i] = y
        end
        u .* (μ .+ a[:, s] .* m' .+ e)
    end
    return X, src, u .* (μ .+ a)
end
function stats(X, src, a0; ref=100, scale=late_scale(X))
    z = chain_terms(X, src, a0, scale)
    return memory_stats(z, src, T; ref), z
end

@testset "τ of g, its inverse, the t quantile" begin
    for τ in (100.0, 1300.0, 8300.0, 1e5)
        @test tau_of_memory(memory_of_tau(τ, 3800), 3800) ≈ τ rtol = 1e-8
    end
    @test tau_of_memory(1.01, 3800) == Inf && tau_of_memory(-0.1, 3800) == 0.0
    for (df, q) in ((1, 12.706205), (4, 2.776445), (12, 2.178813), (100, 1.983972))
        @test tquantile(0.975, df) ≈ q rtol = 1e-5
    end
end

@testset "noise-free: A(t) is the memory, τ exact for one mode; the units drop out" begin
    X, src, a0 = synth([(1.0, 1300.0)]; σ=0.0)
    s, z = stats(X, src, a0)
    @test s.A ≈ exp.(-T ./ 1300) rtol = 1e-10
    @test memory_curve(z, src) ≈ s.A
    @test s.τ ≈ 1300 rtol = 2e-3                                  # reference window: second order in ref/τ
    @test stats(X, src, a0; ref=0)[1].τ ≈ 1300 rtol = 1e-4
    @test s.se < 1e-10
    ord = reverse(1:16)                                          # chain order does not matter
    @test stats(X[ord], src[ord], a0)[1].Ā ≈ s.Ā
end

@testset "one mode with noise: the mean memory within 3 jackknife errors of τ's" begin
    for (τ, seed) in ((1300.0, 1), (2600.0, 2), (8300.0, 3))
        X, src, a0 = synth([(1.0, τ)]; seed)
        s, _ = stats(X, src, a0)
        @printf("  one mode τ %.0f: %.0f [%.0f, %.0f], late %.2f\n", τ, s.τ, s.τlo, s.τhi, s.late)
        @test abs(s.Ā - memory_of_tau(τ, s.T)) < 3 * s.se && s.df == 12
        @test abs(s.τ / τ - 1) < 0.35
    end
end

@testset "a mixture: the time of the horizon's mean memory; a fast loss before the reference is left out" begin
    modes = [(0.3, 2.0), (0.35, 500.0), (0.35, 5000.0)]           # 0.3 is gone before the first record
    X, src, a0 = synth(modes; σ=0.0)
    s, _ = stats(X, src, a0)
    s0, _ = stats(X, src, a0; ref=0)
    slow = [(0.5, 500.0), (0.5, 5000.0)]
    m(t) = sum(w * exp(-t / τ) for (w, τ) in slow)
    true_τ = tau_of_memory(sum(m(t) for t in 56:1:3800) / sum(m(t) for t in 55:55) / 3745, 3745)
    @printf("  mixture: referenced %.0f (the slow part's %.0f), from the planted state %.0f, A0 %.2f\n", s.τ, true_τ, s0.τ, s.A0)
    @test s.τ ≈ true_τ rtol = 0.03
    @test 500 < s.τ < 5000 && s0.τ < 0.75 * s.τ && 0.6 < s.A0 < 0.72
end

@testset "no memory and no decay" begin
    X, src, a0 = synth(Tuple{Float64,Float64}[]; seed=4)          # forgotten before the first record
    s, _ = stats(X, src, a0)
    s0, _ = stats(X, src, a0; ref=0)
    @test s.Ā == 0 && s.τ == 0
    @test s0.τ < 100 && abs(s0.late) < 4 * s0.late_se
    X, src, a0 = synth([(1.0, Inf)]; seed=5)                      # frozen
    s, _ = stats(X, src, a0)
    @printf("  no decay: Ā %.3f ± %.3f, τ %.3g [%.3g, %.3g]\n", s.Ā, s.se, s.τ, s.τlo, s.τhi)
    @test abs(s.Ā - 1) < 4 * s.se && s.τlo > 8000 && s.τhi == Inf
end

@testset "errors: 2 chains a source suffice, 1 does not; the verdicts" begin
    X, src, a0 = synth([(1.0, 1300.0)]; nr=2)
    s, z = stats(X, src, a0)
    @test s.df == 4 && s.se > 0
    @test_throws ErrorException stats(X[1:4], src[1:4], a0)
end

@testset "weights: the mean memory over part of the horizon" begin
    A = exp.(-T ./ 1300)
    for (ref, h) in ((0, 3800.0), (0, 1234.5), (100, 3745.0), (100, 3745 / 6.4))
        w = memory_weights(T, 3800; ref, h)
        @test mean_memory(A, T, 3800; ref, h) ≈ memory_of_tau(1300, h) rtol = 2e-3
        @test w.c + sum(w.v) ≈ 1 && w.h ≈ h                       # B ≡ 1 gives 1
    end
    X, src, a0 = synth([(1.0, 1300.0)])
    z = chain_terms(X, src, a0, late_scale(X))
    j = memory_jackknife(z, src, T, 3800)
    k = jackknife((y, s) -> mean_memory(memory_curve(y, s), T, 3800; ref=100), z, src)
    @test j.value ≈ k.value && j.se ≈ k.se && j.df == k.df
end

@testset "verdicts: the stretch tests against a baseline with τ = 1 300" begin
    function run(modes; nr=4, seed=11, σ=0.2)
        X, src, a0 = synth(modes; nr, seed, σ)
        return (; z=chain_terms(X, src, a0, late_scale(X)), src, t=T, T=3800.0, ref=100)
    end
    base = run([(1.0, 1300.0)]; seed=21)
    @test verdict(run([(1.0, 1300.0)]), base, 1.5, 6.4).word == "flat"
    v = verdict(run([(1.0, 8300.0)]), base, 1.5, 6.4)
    @test v.word == "grows" && !v.below_prop
    v = verdict(run([(1.0, 3000.0)]), base, 1.5, 6.4)
    @test v.word == "grows" && v.below_prop                        # more than logarithmic, less than proportional
    @test verdict(run([(1.0, 2000.0)]; nr=2, σ=3.0), base, 1.5, 6.4).word == "undecided"
    # a mixture stretched by F is what the test of F accepts, whatever the decay's form (to the shift of the
    # reference step, t0 (1 − 1/F) ≤ 55 steps: below 0.01 here; none for one exponential)
    mix = [(0.5, 500.0), (0.5, 5000.0)]
    mbase = run(mix; seed=31, σ=0.0)
    for F in (1.5, 3.0, 6.4)
        r = run([(w, F * τ) for (w, τ) in mix]; seed=32, σ=0.0)
        @test abs(stretch_test(r, mbase, F).D) < 0.01
    end
    f = stretch_test(base, base, 0.5)                              # F < 1: the baseline over H, the rung over F H
    @test f.h_r ≈ 0.5 * 3745 && f.h_b ≈ 3745
    @test_throws ErrorException stretch_test(base, (; base..., ref=0), 1.5)
end
