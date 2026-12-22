# Power of the start-pair test of campaign H30 (design calculation, before the data): the 95 % interval of
# τ that 8 and 16 chains give over 3 000 production steps (800 warm-up) for a gap G exp(−t/τ) planted at
# step 0, with the estimator of gap_relax_lib.jl. Three noise models:
#   res   H28's 16 chains, observable x: chain residuals about their group's mean in production, drawn with
#         replacement with a random sign (G = 1.8, H28's planted gap);
#   flip  two basins (±G/2), each chain flipping at rate 1/(2τ) (so that the mean gap decays as exp(−t/τ)),
#         plus H28-like fast noise (the within-record sd of the chains that stay: AR(1), 500 steps);
#   ou    a Gaussian coordinate at 256 nodes' signal to noise (H21 line 3, solar c3#8: G = 9.9 GW, within-chain
#         sd 1.6 GW): X = ±G/2 exp(−t/τ) + an OU process of sd 1.6 and time τ started at 0, plus a fixed offset
#         per chain of sd 1 GW.
#   julia --project=. campaigns/H30/power.jl <H28 run dir> <H28 run dir>      (from the repository root; ~5 min)
using Printf, Random, Statistics
include(joinpath(@__DIR__, "..", "..", "scripts", "replicas", "gap_relax.jl"))

const SPC, NREC, NW = 10, 380, 80
const T = collect(SPC .* (1:NREC))

function residuals(dirs)
    runs = [read_gap_run(d) for d in dirs]
    cfg = runs[1].cfg
    P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
    chs = reduce(vcat, [r.ch for r in runs])
    X = Dict(observables(P, chs, runs[1].carriers)[1])["x"]
    _, A, B = group_chains([c.start for c in chs], ["NL", "DE"])
    E = copy(X)
    for G in (A, B)
        E[G, :] .-= mean(X[G, :]; dims=1)
    end
    return E[:, 1:NREC]
end

function ar1(rng, n, σ, ρ)
    e = zeros(n); x = σ * randn(rng)
    for i in 1:n
        x = ρ * x + sqrt(1 - ρ^2) * σ * randn(rng); e[i] = x
    end
    return e
end

function chain(rng, model, sgn, τ, E)
    if model == :res
        return sgn * 0.9 .* exp.(-T ./ τ) .+ rand(rng, (-1, 1)) .* E[rand(rng, 1:size(E, 1)), :]
    elseif model == :flip
        x = zeros(NREC); s = sgn; p = (1 - exp(-SPC / τ)) / 2
        for i in 1:NREC
            rand(rng) < p && (s = -s)
            x[i] = 0.9 * s
        end
        return x .+ ar1(rng, NREC, 0.15, exp(-SPC / 500))
    else
        ρ = exp(-SPC / τ); y = 0.0
        x = zeros(NREC)
        for i in 1:NREC
            y = ρ * y + sqrt(1 - ρ^2) * 1.6 * randn(rng); x[i] = y
        end
        return sgn * 4.95 .* exp.(-T ./ τ) .+ x .+ 1.0 * randn(rng)
    end
end

function power(E; nrep=300, taus=(2000.0, 4000.0, 12000.0))
    @printf("%-5s %6s %6s | %-22s | %-15s | %s\n", "noise", "chains", "τ", "τ_fit median (2.5–97.5 %)", "median 95 % int.",
            "fraction: hi<5600, lo>5600, met, fit unresolved")
    for model in (:res, :flip, :ou), n in (8, 16), τ in taus
        rng = MersenneTwister(hash((model, n, τ)) % Int32 |> abs)
        fit, lo, hi, met = Float64[], Float64[], Float64[], 0
        for _ in 1:nrep
            X = reduce(vcat, [reshape(chain(rng, model, c <= n ÷ 2 ? 1.0 : -1.0, τ, E), 1, :) for c in 1:n])
            r = gap_relax(X, 1:n÷2 |> collect, n÷2+1:n |> collect, T; win=NW+1:NREC, nboot=1000, rng=MersenneTwister(rand(rng, 1:10^9)))
            push!(fit, r.τfit); push!(lo, r.τlo); push!(hi, r.τhi); met += r.met
        end
        nan = count(isnan, fit) / nrep
        ok = .!isnan.(fit)
        q(v, p) = (x = quantile(min.(v[ok], 1e12), p); x > 1e9 ? Inf : x)   # Inf: the rate's interval reaches 0
        @printf("%-5s %6d %6.0f | %7.0f (%6.0f–%6.0f) | %6.0f – %6.0f | %.2f, %.2f, %.2f, %.2f\n", model, n, τ, q(fit, 0.5), q(fit, 0.025),
                q(fit, 0.975), q(lo, 0.5), q(hi, 0.5), count(i -> ok[i] && hi[i] < 5600, 1:nrep) / nrep,
                count(i -> ok[i] && lo[i] > 5600, 1:nrep) / nrep, met / nrep, nan)
    end
end

power(residuals(ARGS))
