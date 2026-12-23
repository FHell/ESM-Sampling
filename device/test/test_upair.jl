# The unit-rule pair move `:upair` (device/src/upair.jl) on Julia arrays. Deterministic (fixed seeds), no statistics.
#   1. incremental = global: the change of F on the line equals the change of `cost_parts` (op) at random t of R;
#      the residual cache equals the global residual; instants outside the raised range, other units and gas utilizations
#      at other steps are unchanged; the node's injection is unchanged where the gas unit stays inside its box;
#   2. F is linear between the breakpoints;
#   3. reversibility: from the new state the region is R − t and the potential F′(s) − F′(0) = F(t + s) − F(t);
#   4. the exact draw: CDF(t(u)) = u with the CDF by fine-grid quadrature of exp(−β F);
#   5. box guard: a raised instant outside [0, 1] holds the site.
# Set-up: `setup40` (40 nodes × 6 h), no line losses and lossy links, no commitment, 3 chains.
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_upair.jl
include("setup40.jl")
using Test, LinearAlgebra

@testset "upair" begin
    P, M, ix, S, ss = setup40(; C=3, losses=false, link_losses=false, uc=String[])
    C, T = size(S.e, 1), M.T
    β = P.βv
    kg = D.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
    ks = D.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    carr(q) = P.E.stors[ix.sidx[q][1]].carrier
    gas = Dict(gnode[g] => g for g in eachindex(gnode) if P.E.gens[ix.gidx[g][1]].carrier == "gas")
    units = [q for q in eachindex(snode) if haskey(gas, snode[q]) && carr(q) in ("hydro", "PHS", "H2") && all(>(1.0), ks[:, q])]
    units = vcat([filter(q -> carr(q) == cr, units)[1:min(end, 2)] for cr in ("hydro", "PHS", "H2")]...)
    @test all(M.guc[gas[snode[q]]] == 0 for q in units)
    println("upair: T = $T, C = $C, units (column, carrier): ", [(q, carr(q)) for q in units])
    # a state with interior states of charge (room on both sides) and matched residual
    rng = MersenneTwister(11)
    S.e .= clamp.(S.e, 0.2, 0.8) .+ 0.05 .* (rand(rng, size(S.e)...) .- 0.5)
    r0, parts0 = D.cost_parts(M, S)
    W = D.UpairWork()
    tol(x) = 1e-9 * maximum(abs.(x)) + 1e-6

    pairs(T) = [(1, 2), (T, 1), (5, 4), (3, 3 + T ÷ 2), (T - 2, 7), (10, 17)]
    nchecked = 0
    for q in units
        n = snode[q]; g = gas[n]
        ps = D.upair_params(M, ks, kg, q, g, n)
        for (a, b) in vcat(pairs(T), [(rand(rng, 1:T), 0)])
            b == 0 && (b = mod1(a + rand(rng, 1:T-1), T))
            a == b && continue
            for c in 1:C
                p = ps[c]
                l = D.upair_line(p, S.e[:, :, q], S.ω[:, :, g], r0[:, :, n], c, a, b)
                @test l.inbox && l.lo <= 0 <= l.hi
                nb = D.upair_breaks!(W.ts, W.d, p, l)
                ts = W.ts[1:nb]
                @test issorted(ts) && ts[1] == l.lo && ts[end] == l.hi && nb <= D.UPAIR_NB
                Fs = [D.upair_F(p, l, t) for t in ts]
                scale = maximum(abs.(Fs)) + 1.0
                # linear between the breakpoints
                for i in 1:nb-1, f in (0.25, 0.5, 0.9)
                    t = ts[i] + f * (ts[i+1] - ts[i])
                    @test isapprox(D.upair_F(p, l, t), Fs[i] + f * (Fs[i+1] - Fs[i]); atol=1e-9 * scale)
                end
                # incremental = global, residual, untouched entries, injection
                for t in (l.lo + rand(rng) * (l.hi - l.lo), ts[rand(rng, 1:nb)], (l.lo + rand(rng) * (l.hi - l.lo)) / 50)
                    S1 = deepcopy(S); r = copy(r0)
                    e, y = view(S1.e, :, :, q), view(S1.ω, :, :, g)
                    D.upair_commit!(e, y, view(r, :, :, n), p, l, c, a, b, t)
                    r1, parts1 = D.cost_parts(M, S1)
                    @test abs((parts1.op[c] - parts0.op[c]) - (D.upair_F(p, l, t) - D.upair_F(p, l, 0.0))) < tol(parts0.op)
                    @test maximum(abs.(r1 .- r)) < 1e-6
                    raised = [mod1(a + j, T) for j in 1:mod(b - a, T)]
                    rest = setdiff(1:T, raised)
                    @test S1.e[c, rest, q] == S.e[c, rest, q]
                    @test maximum(abs.(S1.e[c, raised, q] .- S.e[c, raised, q] .- t)) < 1e-14
                    oth = setdiff(1:T, (a, b))
                    @test S1.ω[c, oth, g] == S.ω[c, oth, g]
                    cc = setdiff(1:C, c)
                    @test S1.e[cc, :, :] == S.e[cc, :, :] && S1.ω[cc, :, :] == S.ω[cc, :, :]
                    for τ in (a, b)
                        inj(SS) = D.upair_load(p, SS.e[c, τ, q], SS.e[c, mod1(τ + 1, T), q]) - p.κg * clamp(SS.ω[c, τ, g], 0, 1)
                        0 <= S.ω[c, τ, g] <= 1 && 0 <= S1.ω[c, τ, g] <= 1 && @test abs(inj(S1) - inj(S)) < 1e-7
                    end
                    # reversibility: the region and the potential seen from the new state
                    l1 = D.upair_line(p, S1.e[:, :, q], S1.ω[:, :, g], r[:, :, n], c, a, b)
                    @test isapprox(l1.lo, l.lo - t; atol=1e-12) && isapprox(l1.hi, l.hi - t; atol=1e-12)
                    @test isapprox(l1.cga, l.cga; atol=1e-9) && isapprox(l1.cgb, l.cgb; atol=1e-9)
                    for s in (-t, l1.lo, l1.hi, l1.lo + rand(rng) * (l1.hi - l1.lo))
                        @test isapprox(D.upair_F(p, l1, s) - D.upair_F(p, l1, 0.0),
                                       D.upair_F(p, l, t + s) - D.upair_F(p, l, t); atol=1e-8 * scale)
                    end
                    nchecked += 1
                end
                # exact draw against quadrature, at β scaled to the range of F (5 and 40 nats) and at β_v
                span = maximum(Fs) - minimum(Fs)
                for βt in (5 / max(span, 1e-12), 40 / max(span, 1e-12), β)
                    N = 100_000
                    cdfx = Float64[]; cdfv = Float64[]
                    tot = 0.0
                    m = minimum(Fs)
                    push!(cdfx, ts[1]); push!(cdfv, 0.0)
                    for i in 1:nb-1
                        w = ts[i+1] - ts[i]
                        w > 0 || continue
                        k = max(2000, ceil(Int, N * w / (l.hi - l.lo)))
                        for j in 1:k            # midpoint rule inside each linear piece
                            tm = ts[i] + (j - 0.5) * w / k
                            tot += exp(-βt * (D.upair_F(p, l, tm) - m)) * w / k
                            push!(cdfx, ts[i] + j * w / k); push!(cdfv, tot)
                        end
                    end
                    cdfv ./= tot
                    steep = βt * span > 200        # quadrature error grows with the slope per cell
                    for u in (1e-4, 0.1, 0.37, 0.5, 0.81, 0.999)
                        t = D.upair_invcdf(W.ts, [Fs; zeros(D.UPAIR_NB - nb)], nb, βt, u, W.lw)
                        j = clamp(searchsortedfirst(cdfx, t), 2, length(cdfx))
                        f = (t - cdfx[j-1]) / (cdfx[j] - cdfx[j-1])
                        Fu = cdfv[j-1] + f * (cdfv[j] - cdfv[j-1])
                        @test l.lo <= t <= l.hi
                        @test abs(Fu - u) < (steep ? 2e-2 : 1e-4)
                    end
                end
            end
        end
        # box guard
        e = S.e[:, :, q]
        e[1, 20] = 1.01
        l = D.upair_line(ps[1], e, S.ω[:, :, g], r0[:, :, n], 1, 10, 30)
        @test !l.inbox && l.lo == 0 && l.hi == 0
        y, r = S.ω[:, :, g], copy(r0[:, :, n]); e2 = copy(e)
        t, ΔF, inbox = D.upair_move!(e2, y, r, ps[1], 1, 10, 30, β, 0.3, W)
        @test t == 0 && e2 == e && y == S.ω[:, :, g] && r == r0[:, :, n]
        l = D.upair_line(ps[1], e, S.ω[:, :, g], r0[:, :, n], 1, 30, 10)     # 20 not raised: not held
        @test l.inbox
    end
    println("upair: $nchecked commits checked")

    # a whole sweep: cost bookkeeping and residual cache against the global ones
    e, ω, r = copy(S.e), copy(S.ω), copy(r0)
    us = [D.UpairUnit(q, gas[snode[q]], snode[q]) for q in units]
    rngs = [MersenneTwister(100 + n) for n in 1:M.N]
    st = D.upair_sweep!(e, ω, r, M, ks, kg, us, β, rngs; ndraw=300)
    S1 = deepcopy(S); S1.e .= e; S1.ω .= ω
    r1, parts1 = D.cost_parts(M, S1)
    @test maximum(abs.((parts1.op .- parts0.op) .- st.dcost)) < tol(parts0.op)
    @test maximum(abs.(r1 .- r)) < 1e-5
    @test all(st.draws .== 300C)
    println("  sweep: Δcost per chain ", round.(st.dcost; sigdigits=3), " EUR; mean MWh per draw ",
            round.(st.moved ./ st.draws; sigdigits=3), "; guarded ", st.guarded)
end
