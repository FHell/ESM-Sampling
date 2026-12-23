# `:gloop` (device/src/gloop.jl) on host arrays: the loop bases, unchanged residuals, the cost bookkeeping, the draw against
# an integral of exp(−β F) with its own kinks and F from `cost_parts`, reversibility of the line, states at a limit.
#
#   nice -n 19 julia --project=device -t 2 device/test/test_gloop.jl [CONFIG]     (default: campaigns/H32/configs/n76_t24.toml)
using Test
include(joinpath(@__DIR__, "..", "scripts", "gpair_check.jl"))

cfg = ML.load_config(length(ARGS) >= 1 ? ARGS[1] : "campaigns/H32/configs/n76_t24.toml")
cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
V = upair_setup("far"; cfg)
G = gpair_setup(V).G
M, C, β = V.M, V.C, V.P.βv
T, N, Ul = M.T, M.N, length(M.kcap)
cvdt = M.c_viol * M.Δt
rng = MersenneTwister(7)
state() = (S = deepcopy(V.S); S.u .= 1.4 .* rand(rng, size(S.u)...) .- 0.7; S)
resid(S) = DV.cost_parts(M, S)[1]
opof(S) = DV.cost_parts(M, S)[2].op

for basis in (:all, :template)
    O = DV.loop_set(G, M, V.P.E.sys; basis)
    @testset "loops $basis (N = $N)" begin
        @test O.K >= 1
        @test rank(O.G.Du[:, 1:O.K] .* G.cap) == O.K                                # independent
        used = [l for l in 1:Ul if any(!=(0), view(G.Du, l, :))]
        moved = [l for l in 1:Ul if maximum(abs, view(O.G.Du, l, 1:O.K)) > 1e-12]
        basis === :template && @test issubset(moved, used)
        println("basis $basis: $(O.K) loops; links moved $moved; links of the gpair templates $used")

        S = state(); r0, o0 = resid(S), opof(S)
        θ0, u0 = copy(S.θ), copy(S.u)
        st = DV.gloop_sweep!(S.θ, S.u, M, O, β, [MersenneTwister(c) for c in 1:C])
        @test st.draws == C * T * O.K
        @test st.held == 0
        @test maximum(abs.(S.u .- u0)) > 0.01
        @test maximum(abs, S.u) <= 1 + 1e-9
        @test maximum(abs.(resid(S) .- r0)) < 1e-8                                  # no unit, no residual moves
        @test maximum(abs.((opof(S) .- o0) .- st.dcost)) < 1e-9 * maximum(abs, o0) + 1e-3

        W, W2 = DV.LoopWork(O), DV.LoopWork(O)
        @testset "draw against quadrature, reversibility" begin
            worst, worstlin, worstrev = 0.0, 0.0, 0.0
            for _ in 1:12
                c, τ, k, v = rand(rng, 1:C), rand(rng, 1:T), rand(rng, 1:O.K), rand(rng)
                n, lo, hi = DV.loop_line!(W, O, S.θ, S.u, c, τ, k, cvdt)
                n > 1 || continue
                t = DV.pl_invcdf(W.ts, W.F, n, 0.0, 0.0, β, v, W.lw)
                shifted(x) = (Y = deepcopy(S); Y.θ[c, τ, :] .+= x .* O.G.Dθ[:, k]; Y.u[c, τ, :] .+= x .* O.G.Du[:, k]; Y)
                base = opof(S)[c]
                F(x) = opof(shifted(x))[c] - base
                # kinks from the limits of every line, and the region's ends from the links
                f0 = [G.lb[e] * (S.θ[c, τ, G.bus0[e]] - S.θ[c, τ, G.bus1[e]]) for e in eachindex(G.lb)]
                a = maximum(min((-1 - S.u[c, τ, l]) / O.G.Du[l, k], (1 - S.u[c, τ, l]) / O.G.Du[l, k]) for l in 1:Ul if O.G.Du[l, k] != 0)
                b = minimum(max((-1 - S.u[c, τ, l]) / O.G.Du[l, k], (1 - S.u[c, τ, l]) / O.G.Du[l, k]) for l in 1:Ul if O.G.Du[l, k] != 0)
                x = [a, b, t]
                for e in eachindex(G.lb)
                    d = O.G.Df[e, k]
                    d == 0 && continue
                    append!(x, ((s * h * G.ls[e] - f0[e]) / d for h in G.ψU for s in (-1, 1)))
                    G.ψs0 != 0 && push!(x, -f0[e] / d)
                end
                x = sort!(filter(z -> a <= z <= b, x))
                f = F.(x)
                worstlin = max(worstlin, maximum(abs(β * (F((x[i] + x[i+1]) / 2) - (f[i] + f[i+1]) / 2)) for i in 1:length(x)-1))
                f .-= minimum(f)
                seg = [(d = abs(β * (f[i+1] - f[i])); (x[i+1] - x[i]) * exp(-β * min(f[i], f[i+1])) * (d < 1e-8 ? 1.0 : -expm1(-d) / d))
                       for i in 1:length(x)-1]
                worst = max(worst, abs(sum(seg[i] for i in eachindex(seg) if x[i+1] <= t; init=0.0) / sum(seg) - v))
                # from the state at t the same line, shifted
                Y = shifted(t)
                n2, lo2, hi2 = DV.loop_line!(W2, O, Y.θ, Y.u, c, τ, k, cvdt)
                @test n2 > 1
                worstrev = max(worstrev, abs(lo2 - (lo - t)), abs(hi2 - (hi - t)))
                for y in range(lo, hi; length=7)
                    worstrev = max(worstrev, β * abs((W2.W(y - t) - W2.W(-t)) - (W.W(y) - W.W(0.0))))
                end
            end
            println("largest |quantile − CDF| $worst, β F off linear between the kinks $worstlin, line from the drawn state off by $worstrev")
            @test worst < 1e-6
            @test worstlin < 1e-6
            @test worstrev < 1e-6
        end

        @testset "states at a limit" begin
            k = 1
            l = findfirst(!=(0), O.G.Du[1:Ul, k])
            for edge in (1.0, -1.0)
                Y = state(); Y.u[:, :, l] .= edge
                r1 = resid(Y)
                DV.gloop_sweep!(Y.θ, Y.u, M, O, β, [MersenneTwister(c) for c in 1:C])
                @test maximum(abs, Y.u) <= 1 + 1e-9
                @test maximum(abs.(resid(Y) .- r1)) < 1e-8
            end
            Y = state(); Y.u[:, :, l] .= 1.5                                        # outside: the loop through l stays
            for t in 1:T, c in 1:C
                @test DV.loop_line!(W, O, Y.θ, Y.u, c, t, k, cvdt)[1] == 0
                (c, t) == (1, 3) && break
            end
            u1 = copy(Y.u[:, :, l]); r1 = resid(Y)
            DV.gloop_sweep!(Y.θ, Y.u, M, O, β, [MersenneTwister(c) for c in 1:C])
            @test Y.u[:, :, l] == u1
            @test maximum(abs.(resid(Y) .- r1)) < 1e-8
        end
    end
end
