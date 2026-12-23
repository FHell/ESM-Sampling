# The local near-pair move (device/src/gnear.jl) on Julia arrays. Deterministic (fixed seeds), no statistics.
#   1. operator: the net outflow changes by +1 at n, −1 at m, by q at the ring nodes, nowhere else;
#   2. incremental = global: the change of F equals the change of `cost_parts` (op) at random t; the residual cache equals
#      the global residual; residuals unchanged away from n, m and the ring;
#   3. F from the knots equals F term by term, at the knots, between them and in the tails;
#   4. reversibility: from the new state the line is R − t (F′(s) = F(t + s));
#   5. exact draw: CDF(t(u)) = u against fine-grid quadrature (tails included).
#   nice -n 19 julia --project=device -t 4 device/test/test_gnear.jl [CONFIG]      (default: H31, 76 nodes)
include(joinpath(@__DIR__, "..", "scripts", "gcell_check.jl"))
using Test

const cfgpath = length(ARGS) >= 1 ? ARGS[1] : "campaigns/H31/configs/n76_t24.toml"
const HALO = get(ENV, "GCELL_HALO", "1") == "grown" ? DV.grown_halo : 1     # grown: the domains of arm LMGH
cfg = ML.load_config(cfgpath)
cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
V = upair_setup("far"; cfg)
G_ = gpair_setup(V)
G, GN, M = G_.G, G_.GN, V.M
S = deepcopy(V.S)
C, T, N = size(S.θ)
rng = MersenneTwister(8)
S.θ .+= 0.002 .* randn(rng, size(S.θ)...)                   # some lines beyond their limits
S.ω .= 0.02 .+ 0.96 .* rand(rng, size(S.ω)...)
S.ω[rand(rng, size(S.ω)...).<0.15] .= -0.001
S.ω[rand(rng, size(S.ω)...).<0.05] .= 1.002
r = copy(DV.cost_parts(M, S)[1])
op(S) = DV.cost_parts(M, S)[2].op
merges = DV.gas_merges(N, collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1)), V.P.E.parts[1:end-1])
tr = DV.gas_tree(G, V.P.E.sys, V.P.E.parts[1:end-1]; d0=0, halo=HALO, merges)
law = DV.near_law(GN, merges)
β = V.P.βv
tol = 1e-11 * maximum(abs.(op(S))) + 1e-3

"CDF at t of the density ∝ exp(−β f) by midpoint quadrature over the segments within 60/β of the minimum."
function quad_cdf(f, ts, lo, hi, m)
    pts = vcat(lo, filter(x -> lo < x < hi, ts), hi)
    xs, cs = [lo], [0.0]; tot = 0.0
    for i in 1:length(pts)-1
        a, b = pts[i], pts[i+1]
        b > a || continue
        fa, fb = f(a), f(b)
        top = m + 60 / β
        (fa < top || fb < top) || continue
        a2 = fa > top ? a + (b - a) * (fa - top) / (fa - fb) : a
        b2 = fb > top ? b - (b - a) * (fb - top) / (fb - fa) : b
        w = b2 - a2
        w > 0 || continue
        k = 4000
        a2 > xs[end] && (push!(xs, a2); push!(cs, tot))
        for j in 1:k
            tot += exp(-β * (f(a2 + (j - 0.5) * w / k) - m)) * w / k
            push!(xs, a2 + j * w / k); push!(cs, tot)
        end
    end
    cs ./= tot
    return t -> begin
        j = clamp(searchsortedfirst(xs, t), 2, length(xs))
        cs[j-1] + (t - xs[j-1]) / (xs[j] - xs[j-1]) * (cs[j] - cs[j-1])
    end
end

K = DV.Knots(N)
locals = findall(c -> !c.isglobal && length(c.A) + length(c.B) >= 2, tr.cells)
println("local cells: $(length(locals)) of $(length(tr.cells))")
@testset "local near pairs" begin
    worstq = 0.0; worstk = 0.0; nline = 0
    for ic in locals, c in (1, C)
        cell = tr.cells[ic]
        n, m = Random.shuffle(rng, law.cells[ic])[1:2]
        τ = rand(rng, 1:T)
        DV.local_direction!(K, G, cell, n, m)
        out = zeros(N)
        for e in eachindex(G.lb)
            f = G.lb[e] * (K.dθ[G.bus0[e]] - K.dθ[G.bus1[e]])
            out[G.bus0[e]] += f; out[G.bus1[e]] -= f
        end
        want = zeros(N); want[n] += 1; want[m] -= 1
        for (j, v) in enumerate(cell.ring); want[v] += K.q[j]; end
        @test maximum(abs.(out .- want)) < 1e-8
        F(t) = DV.local_F(K, G, GN, cell, M, S.θ, S.ω, r, c, τ, n, m, t)
        DV.local_knots!(K, G, GN, cell, M, S.θ, S.ω, r, c, τ, n, m)
        nb, sl, sr = DV.knots_eval!(K)
        @test sl > 0 && sr > 0
        ts, Fs = K.ts[1:nb], K.F[1:nb]
        scale = 1e-9 * abs(F(0.0)) + 1e-4
        # F from the knots, near the origin
        near = filter(t -> abs(t) < 3e4, ts)
        for t in vcat(near[1:max(1, end ÷ 9):end], 0.0)
            i = clamp(searchsortedlast(ts, t), 1, nb - 1)
            w = ts[i+1] - ts[i]
            fk = w > 0 ? Fs[i] + (Fs[i+1] - Fs[i]) * (t - ts[i]) / w : Fs[i]
            worstk = max(worstk, abs(fk - F(t)) / scale)
            @test abs(fk - F(t)) < scale * 100
        end
        for u in (1e-3, 0.3, 0.8)
            t = DV.pl_invcdf(K.ts, K.F, nb, sl, sr, β, u, K.lw)
            lo = ts[1] - 40 / (β * sl); hi = ts[end] + 40 / (β * sr)
            cdf = quad_cdf(F, ts, lo, hi, minimum(Fs))
            err = abs(cdf(t) - u)
            worstq = max(worstq, err)
            @test err < 2e-3
        end
        # incremental and reversible
        t = DV.pl_invcdf(K.ts, K.F, nb, sl, sr, β, rand(rng), K.lw)
        probe = (-700.0, 0.0, 450.0)
        Fold = [F(t + s) for s in probe]
        dF = F(t) - F(0.0)
        old = (θ=copy(S.θ), ω=copy(S.ω), r=copy(r))
        op0 = op(S)
        DV.local_commit!(K, G, GN, cell, S.θ, S.ω, r, c, τ, n, m, t)
        d = op(S) .- op0
        @test abs(d[c] - dF) < tol
        @test maximum(abs.(d[setdiff(1:C, c)]); init=0.0) == 0
        @test maximum(abs.(DV.cost_parts(M, S)[1] .- r)) < 1e-5
        others = [v for v in 1:N if !(v in (n, m) || v in cell.ring)]
        @test r[c, τ, others] == old.r[c, τ, others]
        for (s, f) in zip(probe, Fold)
            # F′ is over the same terms (the lines of the domain, n, m, ring)
            @test abs(F(s) - f) < tol
        end
        S.θ .= old.θ; S.ω .= old.ω; r .= old.r
        DV.local_clear!(K, cell)
        nline += 1
    end
    println("  $nline lines; worst quadrature error $(round(worstq; sigdigits=3)); worst knot error / scale $(round(worstk; sigdigits=3))")
end
@testset "local sweep bookkeeping" begin
    S2 = deepcopy(S); r2 = copy(DV.cost_parts(M, S2)[1]); op0 = op(S2)
    loc = [c.nD + length(c.ring) + sum(length(d.lines) for d in c.doms; init=0) for c in tr.cells]
    x, w = DV.gnear_local_sweep!(S2.θ, S2.u, S2.ω, r2, M, G, GN, law, tr, β, [MersenneTwister(30 + c) for c in 1:C]; ndraw=3, touched=loc)
    @test x.draws == 3T * C
    @test maximum(abs.(op(S2) .- op0 .- x.dcost)) < 100tol
    @test maximum(abs.(DV.cost_parts(M, S2)[1] .- r2)) < 1e-2
end
