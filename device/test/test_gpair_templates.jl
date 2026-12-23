# The transfer templates of `:gpair`/`:rupair` (device/src/gpair.jl) on a larger network, with AC components several links
# away from the reference component: (1) one unit of transfer changes the net outflow by exactly +1 at n and −1 at m, for
# every node and every column; (2) gpair and rupair lines between such nodes: incremental = recomputed cost and residual.
#   nice -n 19 julia --project=device -t 4 device/test/test_gpair_templates.jl [CONFIG]      (default: H31, 76 nodes)
include(joinpath(@__DIR__, "..", "scripts", "gpair_check.jl"))
using Test
const cfgpath = length(ARGS) >= 1 ? ARGS[1] : "campaigns/H31/configs/n76_t24.toml"
cfg = ML.load_config(cfgpath)
cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
V = upair_setup("far"; cfg)
G_ = gpair_setup(V)
G, GN, M, S = G_.G, G_.GN, V.M, V.S
sys_ = V.P.E.sys
comp = ML.GridSolver(sys_).comp
C, T, N = size(S.θ)
rng = MersenneTwister(8)
S.u .= 0.9 .* (2 .* rand(rng, size(S.u)...) .- 1)
S.e .= clamp.(S.e, 0.2, 0.8) .+ 0.05 .* (rand(rng, size(S.e)...) .- 0.5)
r0, parts0 = DV.cost_parts(M, S)
tol = 1e-10 * maximum(abs.(parts0.op)) + 1e-3
others = [n for n in 1:N if comp[n] != comp[1]]
multi = [n for n in others if length(G.cols[n]) > 1]
println("templates: N = $N, components ", [count(==(c), comp) for c in unique(comp)], ", nodes outside the reference component ",
        length(others), ", columns ", size(G.Df, 2), ", links per column (max) ", maximum(count(!=(0.0), G.Du[:, k]) for k in axes(G.Du, 2)))

@testset "templates" begin
    for n in 1:N, cn in G.cols[n], m in (1, mod1(n + 3, N), isempty(others) ? 2 : others[end])
        m == n && continue
        cm = G.cols[m][end]
        d = G.Df[:, cn] .- G.Df[:, cm]
        out = zeros(N)
        for e in eachindex(d); out[G.bus0[e]] += d[e]; out[G.bus1[e]] -= d[e]; end
        for k in eachindex(G.cap)
            du = (G.Du[k, cn] - G.Du[k, cm]) * G.cap[k]
            out[G.lbus0[k]] += du; out[G.lbus1[k]] -= du
        end
        want = zeros(N); want[n] += 1; want[m] -= 1
        @test maximum(abs.(out .- want)) < 1e-7
    end
end

@testset "lines between far components" begin
    W = DV.GpairWork(G)
    nodes = isempty(others) ? [2, 3] : unique(vcat(multi[1:min(3, end)], others[1:max(1, end ÷ 6):end]))
    β = V.P.βv
    n_ok = 0
    for n in nodes, m in (1, others[end], nodes[1]), c in (1, C), (kn, km) in ((true, true), (false, true), (true, false))
        m == n && continue
        τ = rand(rng, 1:T)
        cn, cm = rand(rng, G.cols[n]), rand(rng, G.cols[m])
        l = DV.gpair_line!(W, G, GN, S.θ, S.u, S.ω, r0, M, c, τ, n, m, cn, cm; kn, km)
        nb = DV.gpair_breaks!(W, M, l)
        for t in (DV.pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, β, rand(rng), W.lw), 300.0 * randn(rng), 5000.0 * randn(rng))
            S1 = deepcopy(S); r = copy(r0)
            DV.gpair_commit!(S1.θ, S1.u, S1.ω, r, G, GN, l, c, cn, cm, t)
            r1, parts1 = DV.cost_parts(M, S1)
            @test abs((parts1.op[c] - parts0.op[c]) - (DV.gpair_F(M, W, l, t) - DV.gpair_F(M, W, l, 0.0))) < tol
            @test maximum(abs.(r1 .- r)) < 1e-4
        end
        n_ok += 1
    end
    q = V.units[1].q
    p = DV.upair_params(M, V.ks, V.kg, q, V.units[1].g, V.units[1].n)
    n = V.units[1].n
    for (m, mb) in ((others[end], others[1]), (nodes[1], 1)), c in 1:C, (ka, kb) in ((true, true), (false, false))
        a = rand(rng, 1:T); b = mod1(a + rand(rng, 1:T-1), T)
        cn, cm = DV.step_cols(rng, G, n, m); cnb, cmb = DV.step_cols(rng, G, n, mb)
        l = DV.rupair_line!(W, G, GN, p[c], S.θ, S.u, S.e[:, :, q], S.ω, r0, M, c, n, m, a, b, cn, cm; mb, cnb, cmb, ka, kb)
        nb = DV.rupair_breaks!(W, M, l)
        t = DV.pl_invcdf(W.ts, W.F, nb, 0.0, 0.0, β, rand(rng), W.lw)
        S1 = deepcopy(S); r = copy(r0)
        DV.rupair_commit!(S1.θ, S1.u, view(S1.e, :, :, q), S1.ω, r, G, GN, l, c, t)
        r1, parts1 = DV.cost_parts(M, S1)
        @test abs((parts1.op[c] - parts0.op[c]) - (DV.rupair_F(M, W, l, t) - DV.rupair_F(M, W, l, 0.0))) < tol
        @test maximum(abs.(r1 .- r)) < 1e-4
    end
    println("  gpair line sites checked: $n_ok")
end
