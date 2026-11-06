# Joint low-frequency block moves of the level-0 weather (src/weather_blocks.jl,
# docs/system/moves/weather.md): the directions, the VAR quadratic against the log prior of
# the weather model, the line density against the global log target at α = 0, the local caches
# and the anomalies against rebuilds, the reverse move with the opposite line density, and the
# sweeps. The learned bias is retired (2026-11-06): its α = 1 checks and the chain of repeated
# moves with the Metropolis bias correction are gone with it.
# The density, reverse-move and cache checks of single block moves are also made by
# test_moves.jl (wblock, B ≤ 4); this file keeps the directions and the VAR quadratic.
using Test, Random, LinearAlgebra, Statistics
using ESMSampling
const MW = ESMSampling

if isfile(joinpath(@__DIR__, "..", "data", "processed", "model.h5"))
    cfg = MW.load_config(joinpath(@__DIR__, "..", "configs", "haar_poc.toml")); cfg.verbose = false
    cfg.use_bias = false; cfg.measure = "physical"
    P1, sL, info = MW.setup(cfg; rng=MersenneTwister(cfg.seed))
    L = sL.ℓ
    W = P1.W
    LM = MW.LocalModel(P1, L)
    T0 = W.lays[1].T
    V = MW.z0_block_directions(W)
    newblock(P, LC, B) = MW.BlockMove(MW.BlockPool(P, MW.z0_block_span(W, L, B)).wss, 0, Int[], P, LM, LC, Float64[], Float64[])

    @testset "z0 block moves: directions and VAR quadratic" begin
        @test size(V) == (MW.n0(W), 6)
        @test V' * V ≈ I
        # lengths whose window at the finest level (6 h here) fits the cap
        @test MW.z0_block_span(W, L, 365) == ((365 + 2) * W.trs[1].r + 2) * W.trs[2].r
        @test MW.z0_block_lengths(W, L, (16, 64, 365), 600) == (16, 64)
        @test MW.z0_block_lengths(W, L, (16, 64, 365), 10^6) == (16, 64, 365)
        @test isempty(MW.z0_block_lengths(W, L, (16, 64, 365), 10))
        rng = MersenneTwister(51)
        s = MW.evaluate!(P1, copy(sL))
        for trial in 1:20
            B = rand(rng, (1, 7, 30, 365))
            a = rand(rng, 1:T0); b = min(a + B - 1, T0)
            v = V[:, rand(rng, 1:size(V, 2))]
            κ, β = MW.z0_block_quad(W, s.m, s.z0, a, b, v)
            dz = MW.z0_block_delta(W, a, b, v)
            lp0 = MW.logp_z0(W, s.m, s.z0)[1]
            for t in (0.3, -1.1)
                @test isapprox(MW.logp_z0(W, s.m, s.z0 .+ t .* dz)[1] - lp0, -(0.5 * κ * t^2 + β * t); atol=1e-8 * (1 + abs(lp0)))
            end
            @test κ > 0
        end
    end

    @testset "z0 block moves (α = 0)" for P in (P1,)
        rng = MersenneTwister(53)
        s = MW.evaluate!(P, copy(sL))
        ncheck = 0
        for B in (1, 4, 16), comp in (true, false), trial in 1:2
            s1 = deepcopy(s)
            LC = MW.LocalCost(P, LM, s1); BC = MW.BiasCache(P, s1)
            a = rand(rng, 1:T0 - B + 1); b = a + B - 1
            v = V[:, rand(rng, 1:size(V, 2))]
            bm = newblock(P, LC, B)
            jac = NTuple{5,Float64}[]
            pr = MW.z0_block_prepare!(bm, P, LM, LC, s1, jac, a, b, v; comp=comp)
            pr === nothing && continue
            ch, dz, (κ, β) = pr
            t = 0.05 * randn(rng)
            ΔC = MW.mv_eval!(bm, t)
            Δb = BC === nothing ? 0.0 : MW.bias_delta_weather(BC, P.bias, P.E, bm, t)
            lj = isempty(jac) ? 0.0 : MW.logjac(jac, t, bm)
            L0, b0 = s1.L, MW.bias_term(P, s1)
            MW.z0_block_commit!(P, s1, bm, ch, dz, t; BC=BC)
            MW.evaluate!(P, s1)
            BC === nothing || MW.bias_resum!(BC, P.bias)
            # incremental against global (the log target excludes the weather prior)
            @test isapprox(s1.L - L0, -P.βv * ΔC - Δb; atol=1e-12 * abs(L0) + 1e-8 * (1 + abs(P.βv * ΔC)))
            @test isapprox(Δb, MW.bias_term(P, s1) - b0; atol=1e-9 * (1 + abs(b0)))
            # anomalies of every level against a fresh evaluation, caches against rebuilds
            @test maximum(abs.(MW.weather_at_level(W, L, s1.m, s1.z0, s1.ws) .- s1.xs[end])) < 1e-10
            LC2 = MW.LocalCost(P, LM, s1)
            @test maximum(abs.(LC.S .- LC2.S)) < 1e-6 && maximum(abs.(LC.r .- LC2.r)) < 1e-6
            @test maximum(maximum(abs.(LC.X[f] .- LC2.X[f])) for f in eachindex(LC.X)) < 1e-10
            @test maximum(maximum(abs.(LC.Y[f] .- LC2.Y[f]); init=0.0) for f in eachindex(LC.Y)) < 1e-9
            if BC !== nothing
                BC2 = MW.BiasCache(P, s1)
                @test abs(MW.bias_value(BC, P.bias) - MW.bias_term(P, s1)) <= 1e-9 * (1 + abs(b0))
                @test maximum(abs.(BC.U1x .- BC2.U1x)) < 1e-12 && maximum(abs.(BC.Dx .- BC2.Dx)) < 1e-6
                @test maximum(maximum(abs.(BC.At[g] .- BC2.At[g]); init=0.0) for g in eachindex(BC.At)) < 1e-12
            end
            # the reverse move from the moved state returns to the start with the opposite line density
            LC = MW.LocalCost(P, LM, s1); BCr = MW.BiasCache(P, s1)
            jac2 = NTuple{5,Float64}[]
            ch2, dz2, (κ2, β2) = MW.z0_block_prepare!(bm, P, LM, LC, s1, jac2, a, b, v; comp=comp)
            ΔC2 = MW.mv_eval!(bm, -t)
            lj2 = isempty(jac2) ? 0.0 : MW.logjac(jac2, -t, bm)
            ℓf = -P.βv * ΔC - (0.5 * κ * t^2 + β * t) + lj
            ℓr = -P.βv * ΔC2 - (0.5 * κ2 * t^2 - β2 * t) + lj2
            @test isapprox(ℓf, -ℓr; atol=1e-8 * (1 + abs(ℓf)))
            MW.z0_block_commit!(P, s1, bm, ch2, dz2, -t; BC=BCr)
            @test maximum(abs.(s1.z0 .- s.z0)) < 1e-12 && maximum(abs.(s1.v .- s.v)) < 1e-9
            @test maximum(abs.(s1.xs[end] .- s.xs[end])) < 1e-10
            ncheck += 1
        end
        @test ncheck >= 10
        # sweeps keep the caches consistent with a fresh evaluation
        s1 = deepcopy(s)
        LC = MW.LocalCost(P, LM, s1); BC = MW.BiasCache(P, s1)
        s1, (nm, nmoved) = MW.z0_block_sweep!(MersenneTwister(7), P, LM, s1, 6; LC=LC, BC=BC, lengths=(4, 16))
        @test nm == 6 && nmoved > 0
        @test MW.evaluate!(P, deepcopy(s1)).L ≈ s1.L
        @test maximum(abs.(LC.S .- MW.LocalCost(P, LM, s1).S)) < 1e-6
        BC === nothing || @test abs(MW.bias_value(BC, P.bias) - MW.bias_term(P, s1)) <= 1e-9 * (1 + abs(MW.bias_term(P, s1)))
        s2, st = MW.fine_weather_sweep!(MersenneTwister(8), P, LM, deepcopy(s); frac=0.005, frac0=0.005, zblocks=2.0)
        @test MW.evaluate!(P, deepcopy(s2)).L ≈ s2.L
    end
end
