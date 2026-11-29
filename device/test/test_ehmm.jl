# The trajectory move for storage (device/src/ehmm.jl; docs/valley.md, E40), on Julia arrays (device testing order,
# step 1). Deterministic, no statistics.
#   1. exact draw on a short cycle (the first TS instants of a real site's unit, C chains): the probability the
#      forward–backward kernel gives each path of the pool product (the product of its backward conditionals)
#      equals π(path)/Σπ by brute-force enumeration of every path;
#   2. on the full cycle: for random paths of the pool product, log P_kernel(path) + β Φ(path) is one constant,
#      −log Z (so the backward conditionals are those of π restricted to the product);
#   3. pool symmetry: the pools regenerated from the new state with J'_t = the drawn indices equal the pools of
#      the move (every member of the product generates the same pools), and the cut instant is unchanged;
#   4. incremental = global: the change of the operation cost from the step potentials equals the change of
#      `cost_parts` (op) per chain, and the residual kept by the move equals the global residual;
#   5. the node's injection unchanged where the follower stays inside its box.
# Set-up: `setup40` (configs/haar_poc.toml: 40 nodes × 6 h), no line losses and lossy links, no commitment, 3 chains.
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_ehmm.jl
include("setup40.jl")
using Test, LinearAlgebra

"Log probability (C,) of index paths `path` (C, T) under the backward sampling of the kernel (cut entry 1)."
function path_logprob(α, ϕ, pr, β, path)
    C, T, K = size(pr.pool)
    lp = zeros(C)
    next = ones(Int, C)
    for i in T:-1:2
        t0 = pr.ord[i]
        lw = [α[c, i, k] - β * ϕ[t0][c, k, next[c]] for c in 1:C, k in 1:K]      # log weights (no underflow)
        m = maximum(lw; dims=2)
        lse = vec(m .+ log.(sum(exp.(lw .- m); dims=2)))
        k = path[:, t0]
        lp .+= [lw[c, k[c]] - lse[c] for c in 1:C]
        next = k
    end
    return lp
end

"Φ(path) (C,): the summed step potentials of index paths (C, T) on the cycle."
pathphi(ϕ, path) = (T = size(path, 2); [sum(ϕ[t][c, path[c, t], path[c, mod1(t + 1, T)]] for t in 1:T) for c in 1:size(path, 1)])

@testset "ehmm" begin
    P, M, ix, S, ss = setup40(; C=3, losses=false, link_losses=false, uc=String[])
    C, T = size(S.e, 1), M.T
    β = P.βv
    kg = D.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
    ks = D.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    carr(q) = P.E.stors[ix.sidx[q][1]].carrier
    gcarr(g) = P.E.gens[ix.gidx[g][1]].carrier
    gas = Dict(gnode[g] => g for g in eachindex(gnode) if gcarr(g) == "gas")
    units = [q for q in eachindex(snode) if haskey(gas, snode[q]) && carr(q) in ("hydro", "PHS", "H2") && ks[1, q] > 1.0]
    units = vcat([filter(q -> carr(q) == cr, units)[1:min(end, 2)] for cr in ("hydro", "PHS", "H2")]...)   # two of each carrier
    # lattice step: a quarter of the unit's rated energy per step (and its double, its half) so that the draws move
    sites = [D.EhmmSite(q, gas[snode[q]], snode[q], 1 + (7q) % T, 0.25 * 2.0^(q % 3 - 1) * ks[1, q] * M.Δt) for q in units]
    println("ehmm: T = $T, C = $C, sites (unit, carrier, hE MWh): ", [(s.q, carr(s.q), s.hE) for s in sites])
    rng = MersenneTwister(11)

    @testset "exact draw, short cycle (brute force)" begin
        TS, K = 5, 3
        for s in sites[1:min(end, 3)]
            p = D.ehmm_site_params(M, ks, kg, s)
            r0, _ = D.cost_parts(M, S)
            e, y, r = S.e[:, 1:TS, s.q], S.ω[:, 1:TS, s.g], r0[:, 1:TS, s.n]
            pr = D.ehmm_prepare(e, y, r, p, 2, rand(rng, C, TS); K=K)
            α, ϕ, logZ = D.ehmm_forward(p, pr, β)
            others = [t for t in pr.ord if t != pr.τ]
            lps, lπ = Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
            for idx in Iterators.product(ntuple(_ -> 1:K, TS - 1)...)
                path = ones(Int, C, TS)
                for (j, t) in enumerate(others); path[:, t] .= idx[j]; end
                push!(lps, path_logprob(α, ϕ, pr, β, path)); push!(lπ, -β .* pathphi(ϕ, path))
            end
            for c in 1:C
                lπc = [x[c] for x in lπ]; m = maximum(lπc)
                pex = exp.(lπc .- m) ./ sum(exp.(lπc .- m))
                pk = exp.([x[c] for x in lps])
                @test isapprox(sum(pk), 1.0; atol=1e-10)
                @test maximum(abs.(pk .- pex)) < 1e-10
                @test isapprox(logZ[c], m + log(sum(exp.(lπc .- m))); atol=1e-8)
            end
        end
    end

    @testset "full cycle: backward law = π on the pool product" begin
        K = 8
        for s in sites
            p = D.ehmm_site_params(M, ks, kg, s)
            r0, _ = D.cost_parts(M, S)
            pr = D.ehmm_prepare(S.e[:, :, s.q], S.ω[:, :, s.g], r0[:, :, s.n], p, s.τ, rand(rng, C, T); K=K)
            α, ϕ, logZ = D.ehmm_forward(p, pr, β)
            vals = Vector{Vector{Float64}}()
            for trial in 1:20
                path = trial == 1 ? copy(pr.J) : D.ehmm_backward(α, ϕ, pr, β, rand(rng, C, T))
                trial > 10 && (path = rand(rng, 1:K, C, T); path[:, s.τ] .= 1)   # arbitrary paths of the product
                push!(vals, path_logprob(α, ϕ, pr, β, path) .+ β .* pathphi(ϕ, path))
            end
            for c in 1:C
                v = [x[c] for x in vals]
                @test maximum(abs.(v .- (-logZ[c]))) < 1e-6 * max(1.0, abs(logZ[c]))
            end
        end
    end

    @testset "symmetry, incremental = global, residual, injection" begin
        K = 16
        for s in sites
            e, ω = copy(S.e), copy(S.ω)
            r, parts0 = D.cost_parts(M, S)
            r = copy(r)
            uJ, uB = rand(rng, C, T), rand(rng, C, T)
            res = D.ehmm_apply!(e, ω, r, M, ks, kg, s, β, uJ, uB; K=K)
            S1 = deepcopy(S); S1.e .= e; S1.ω .= ω
            r1, parts1 = D.cost_parts(M, S1)
            @test maximum(abs.((parts1.op .- parts0.op) .- res.dcost)) < 1e-9 * maximum(abs.(parts0.op)) + 1e-6
            @test maximum(abs.(r1 .- r)) < 1e-6
            @test all(e[:, s.τ, s.q] .== S.e[:, s.τ, s.q])
            @test any(res.moved .> 0)
            println("  site $(s.q): moved instants per chain ", res.moved, ", Δcost ", round.(res.dcost; sigdigits=3), " EUR")
            # symmetry: regenerate the pools from the new state with J' = the drawn indices
            p = D.ehmm_site_params(M, ks, kg, s)
            uJ2 = (res.pick .- 0.5) ./ K
            pr2 = D.ehmm_prepare(e[:, :, s.q], ω[:, :, s.g], r[:, :, s.n], p, s.τ, uJ2; K=K)
            mask = trues(C, T, K); mask[:, s.τ, 2:end] .= false
            @test maximum(abs.((pr2.pool .- res.pool)[mask])) < 1e-12
            # the node's injection: storage load − follower output unchanged where the follower is inside its box
            j(ee) = [D.ehmm_j(p, p.ks[c], ee[c, t, s.q], ee[c, mod1(t + 1, T), s.q]) for c in 1:C, t in 1:T]
            inj(ee, oo) = j(ee) .- reshape(p.κg, C, 1) .* clamp.(oo[:, :, s.g], 0.0, 1.0)
            inside = (0.0 .<= ω[:, :, s.g] .<= 1.0) .& (0.0 .<= S.ω[:, :, s.g] .<= 1.0)
            @test maximum(abs.((inj(e, ω) .- inj(S.e, S.ω))[inside]); init=0.0) < 1e-6
        end
    end
end
