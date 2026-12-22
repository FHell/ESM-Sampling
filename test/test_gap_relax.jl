# Deterministic checks of the start-pair estimator (scripts/replicas/gap_relax_lib.jl; campaign H28,
# docs/system/data.md §8): synthetic groups of chains with a known answer (seeded generator), and the script
# (scripts/replicas/gap_relax.jl: union groups, `--key`, the two sweeps conversions) on synthetic records of the
# 40-node system (data/processed/model.h5).
#   julia --project=. test/test_gap_relax.jl      (standalone; not part of runtests.jl)
using Test, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "scripts", "replicas", "gap_relax.jl"))     # with gap_relax_lib.jl

"""
Chains × records at steps t = spc, 2spc, …: group A starts at +a/2, group B at −a/2 and both relax
toward 0 as exp(−t/τ) (τ = Inf: no relaxation), plus AR(1) noise of sd σ (coefficient ρ per record) and
a fixed offset per chain of sd σc (the chain-to-chain spread).
"""
function synth(; nA=4, nB=4, n=300, spc=10, a=2.0, τ=600.0, σ=0.15, ρ=0.8, σc=0.05, seed=1)
    rng = MersenneTwister(seed)
    X = zeros(nA + nB, n); t = spc .* (1:n)
    for c in 1:nA+nB
        sgn = c <= nA ? 1.0 : -1.0
        off = σc * randn(rng); ϵ = σ * randn(rng)
        for i in 1:n
            ϵ = ρ * ϵ + sqrt(1 - ρ^2) * σ * randn(rng)
            X[c, i] = sgn * a / 2 * (isinf(τ) ? 1.0 : exp(-t[i] / τ)) + off + ϵ
        end
    end
    return X, collect(t), collect(1:nA), collect(nA+1:nA+nB)
end

@testset "a relaxing gap: τ recovered within its error, met" begin
    for (τ, seed) in ((600.0, 1), (300.0, 2), (1000.0, 3))
        X, t, A, B = synth(; τ, seed)
        r = gap_relax(X, A, B, t; rng=MersenneTwister(5))
        @printf("  τ %.0f: fit %.0f (bootstrap sd of λ %.2e; 95 %% %.0f–%.0f), n_fit %d, z_end %.2f, met %s\n",
                τ, r.τfit, r.λsd, r.τlo, r.τhi, r.nfit, r.zend, r.met)
        @test r.nfit >= 10
        @test abs(r.λ - 1 / τ) <= 3 * r.λsd                    # the truth within 3 bootstrap sd of the rate
        @test r.τlo <= τ <= r.τhi || abs(r.λ - 1 / τ) <= 3 * r.λsd
        @test r.met == (abs(r.gend) < 2 * r.spool) && r.informative
    end
    X, t, A, B = synth(; τ=300.0, n=300)                        # 3000 steps = 10 τ: the gap is gone
    r = gap_relax(X, A, B, t)
    @test r.met && r.zend < 2
end

@testset "a gap that does not decay: not met, a lower bound above the run" begin
    X, t, A, B = synth(; τ=Inf, seed=4)
    r = gap_relax(X, A, B, t; rng=MersenneTwister(6))
    @printf("  no decay: g0 %.2f, g_end %.2f, z_end %.1f, λ %.2e ± %.2e, τ_pt %.3g, τ_lb %.3g (Δt %.0f)\n",
            r.g0, r.gend, r.zend, r.λ, r.λsd, r.τpt, r.τlb, r.Δt)
    @test !r.met && r.zend > 2
    @test r.τlb > t[end]                                        # bounded far above the run
    @test r.τhi == Inf                                          # the rate's interval reaches 0
    @test isempty(r.crossed)
    # one chain of A crosses to B's side half-way: detected, and the gap falls by about a quarter
    X2 = copy(X); X2[1, 150:end] .-= 2.0
    r2 = gap_relax(X2, A, B, t; rng=MersenneTwister(6))
    @test r2.crossed == [1] && !r2.met
    @test 0.6 < r2.gend / r.gend < 0.9
end

@testset "groups and windows" begin
    X, t, A, B = synth(; τ=400.0, seed=7)
    g, se = group_gap(X, A, B)
    @test g ≈ vec(mean(X[A, :]; dims=1) .- mean(X[B, :]; dims=1)) && all(se .> 0)
    r = gap_relax(X[vcat(B, A), :], collect(5:8), collect(1:4), t)        # chain order does not matter
    r0 = gap_relax(X, A, B, t)
    @test r.λ ≈ r0.λ && r.g0 ≈ r0.g0
    rs = gap_relax(X, B, A, t)                                             # swapped groups: the gap's sign flips, the rate stays
    @test rs.g0 ≈ -r0.g0 && rs.λ ≈ r0.λ
    rw = gap_relax(X, A, B, t; win=21:300)                                  # a later window: g0 smaller, the same rate within error
    @test abs(rw.g0) < abs(r0.g0) && abs(rw.λ - r0.λ) <= 3 * max(rw.λsd, r0.λsd)
    @test_throws ErrorException gap_relax(X, A, B, t; win=1:5)
    X0, t0, A0, B0 = synth(; a=0.0, τ=Inf, seed=8)                         # no start gap: met, but uninformative
    r = gap_relax(X0, A0, B0, t0)
    @test r.met && !r.informative && r.z0 < 2
end

@testset "union groups; --key" begin
    starts = ["S1", "S2", "S3", "S4", "S1", "S2", "S3", "S4"]
    gs, A, B = group_chains(starts, ["S1+S3", "S2+S4"])
    @test gs == ["S1+S3", "S2+S4"] && A == [1, 3, 5, 7] && B == [2, 4, 6, 8]
    @test group_chains(["b", "a", "b"], nothing) == (["b", "a"], [1, 3], [2])
    @test_throws ErrorException group_chains(starts, nothing)                  # four start kinds, no union given
    @test_throws ErrorException group_chains(starts, ["S1+S2", "S2+S3"])       # shared chains
    @test_throws ErrorException group_chains(starts, ["S1", "S9"])             # an empty group
    names = ["x", "solar c2#5 nlde", "solar c1#3", "solar total"]
    base = ["x", "solar c2#5 nlde", "solar total"]
    @test add_keys(base, names, String[]) == base
    @test add_keys(base, names, ["solar c1#3", "solar c2#5", "x"]) == vcat(base, "solar c1#3")
    @test add_keys(["solar total"], names[2:end], ["solar c2#5"]) == ["solar total", "solar c2#5 nlde"]
    @test_throws ErrorException add_keys(base, names, ["solar c9#9"])
end

@testset "the script on synthetic records: observables, keys, union groups, sweeps per step" begin
    cd(joinpath(@__DIR__, "..")) do
        cfg = ML.load_config(joinpath("campaigns", "H28", "h28_s1.toml")); cfg.verbose = false
        P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
        sups = [collect(sp.B.support) for sp in P.E.kspecs]
        carriers = [ML.kcarrier(sp) for sp in P.E.kspecs]
        cfg.mlda_warmup, spc, nrec = 100, 10, 40
        rng = MersenneTwister(3)
        chs = map(["S1", "S2", "S3", "S4"]) do s
            kn = 1e3 .* (2 .+ rand(rng, sum(length, sups), nrec))
            (; start=s, ktot=1e5 .* (1 .+ rand(rng, length(sups), nrec)), knodes=kn, rsw=fill(20.0, nrec),
               inner=vcat(fill(5.0, 10), fill(s == "S1" ? 2.0 : 1.0, nrec - 10)))
        end
        obs, key = observables(P, chs, carriers)
        @test first.(obs)[1] == "x" && length(key) == 3 && endswith(key[2], " nlde")
        d = mktempdir()
        judge(d, "a", chs, cfg, spc, carriers, P; groups=["S1+S3", "S2+S4"], keys=["solar c1#3"])
        t = read(joinpath(d, "a", "gap_relax.toml"), String)
        @test occursin("chains_A = [1, 3]", t) && occursin("chains_B = [2, 4]", t) && occursin("\"solar c1#3\" = ", t)
        @test occursin("sweeps_per_step = 2\n", t) && occursin("chain_sweeps_per_step = 1.25\n", t)
        csv = readlines(joinpath(d, "a", "gap_relax.csv"))
        @test endswith(csv[1], "crossed,chain_sweeps_per_step,tau_fit_chain_sweeps,tau_lb_chain_sweeps")
        @test occursin("\"g solar c1#3\"", readline(joinpath(d, "a", "gap_series.csv")))
        judge(d, "b", chs, cfg, spc, carriers, P; groups=["S1", "S2"], sps=3.5)        # the pooled conversion, given
        @test occursin("sweeps_per_step = 3.5\n", read(joinpath(d, "b", "gap_relax.toml"), String))
    end
end
