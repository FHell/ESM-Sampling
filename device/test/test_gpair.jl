# The gas exchanges `:gpair` and `:rupair` (device/src/gpair.jl) on Julia arrays. Deterministic (fixed seeds), no statistics.
#   1. templates: one unit of transfer changes the net outflow by exactly +1 at n and −1 at m;
#   2. incremental = global: the change of F equals the change of `cost_parts` (op) at random t; the residual cache equals
#      the global residual; residuals are unchanged where the gas units stay inside their box; other entries unchanged;
#   3. F linear between the breakpoints (and in the tails);
#   4. reversibility: from the new state the region is R − t, F′(s) − F′(0) = F(t + s) − F(t);
#   5. exact draw: CDF(t(u)) = u against fine-grid quadrature (tails included);
#   6. `:rupair` with m = n has the potential of `:upair`; the sweeps' cost and residual bookkeeping.
# Both kernels with every combination of end kinds (gas, residual) and, for `:rupair`, followers at the own node, at one
# other node and at two different nodes; the residuals change by exactly the transfer at the residual ends.
# Set-up: `setup40` (40 nodes × 6 h), no losses, no commitment, 3 chains (pert > 0: lines and boxes are violated too).
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_gpair.jl
include("setup40.jl")
using Test, LinearAlgebra

"What the links of a move do not deliver to the nodes: the change of cap·(u − clamp(u)) from u0 to u1 (one step)."
function link_shortfall(G, u0, u1, N)
    s = zeros(N)
    for k in eachindex(G.cap)
        d = G.cap[k] * ((u1[k] - clamp(u1[k], -1.0, 1.0)) - (u0[k] - clamp(u0[k], -1.0, 1.0)))
        s[G.lbus0[k]] -= d; s[G.lbus1[k]] += d
    end
    return s
end

"""
CDF at the points t of the density ∝ exp(−β F) by midpoint quadrature over [lo, hi] split at the breakpoints. Each
segment is first cut to the part with β (F − m) < 60 (F linear there, checked separately): the outer knots of nearly
unaffected lines lie 1e8 MW out, where a uniform grid would not resolve the mode.
"""
function quad_cdf(f, ts, lo, hi, β, m)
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
        k = 20_000
        a2 > xs[end] && (push!(xs, a2); push!(cs, tot))
        for j in 1:k
            tot += exp(-β * (f(a2 + (j - 0.5) * w / k) - m)) * w / k
            push!(xs, a2 + j * w / k); push!(cs, tot)
        end
    end
    cs ./= tot
    return function (t)
        j = clamp(searchsortedfirst(xs, t), 2, length(xs))
        return cs[j-1] + (t - xs[j-1]) / (xs[j] - xs[j-1]) * (cs[j] - cs[j-1])
    end
end

function check_draws(f, W, nb, β)
    ts = W.ts[1:nb]; Fs = W.F[1:nb]
    m = minimum(Fs)
    span = maximum(Fs) - m
    worst = 0.0
    for βt in (5 / max(span, 1e-12), 40 / max(span, 1e-12), β)
        lo = W.sl > 0 ? ts[1] - 40 / (βt * W.sl) : ts[1]
        hi = W.sr > 0 ? ts[end] + 40 / (βt * W.sr) : ts[end]
        hi > lo || continue
        cdf = quad_cdf(f, ts, lo, hi, βt, m)
        for u in (1e-4, 0.1, 0.37, 0.5, 0.81, 0.999)
            t = D.pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, βt, u, W.lw)
            err = abs(cdf(clamp(t, lo, hi)) - u)
            tol = βt * span > 200 ? 2e-2 : 1e-3
            worst = max(worst, err / tol)
        end
    end
    return worst
end

function linear_between(f, W, nb)
    ts, Fs = W.ts, W.F
    scale = maximum(abs.(Fs[1:nb])) + 1.0
    ok = true
    for i in 1:nb-1, s in (0.25, 0.5, 0.9)
        t = ts[i] + s * (ts[i+1] - ts[i])
        ok &= isapprox(f(t), Fs[i] + s * (Fs[i+1] - Fs[i]); atol=1e-9 * scale)
    end
    W.sl > 0 && (ok &= isapprox(f(ts[1] - 3000.0), Fs[1] + 3000 * W.sl; atol=1e-9 * scale))
    W.sr > 0 && (ok &= isapprox(f(ts[nb] + 3000.0), Fs[nb] + 3000 * W.sr; atol=1e-9 * scale))
    return ok
end

const KINDS = ((true, true), (true, false), (false, true), (false, false))

@testset "gpair" begin
    P, M, ix, S, ss = setup40(; C=3, losses=false, link_losses=false, uc=String[])
    C, T, N = size(S.e, 1), M.T, M.N
    β = P.βv
    kg = D.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
    ks = D.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1]
    gnode = [findfirst(!=(0.0), M.G[g, :]) for g in 1:size(M.G, 1)]
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    carr(q) = P.E.stors[ix.sidx[q][1]].carrier
    gas = Dict(gnode[g] => g for g in eachindex(gnode) if P.E.gens[ix.gidx[g][1]].carrier == "gas")
    G = D.grid_templates(M, P.E.sys)
    GN = D.gas_nodes(M, kg, gas)
    comp = ML.GridSolver(P.E.sys).comp
    other = findall(!=(comp[1]), comp)
    println("gpair: T = $T, C = $C, gas nodes $(length(GN.nodes)), nodes of other components $other, their columns ",
            [length(G.cols[n]) for n in other])
    rng = MersenneTwister(5)
    S.u .= 0.9 .* (2 .* rand(rng, size(S.u)...) .- 1)
    S.e .= clamp.(S.e, 0.2, 0.8) .+ 0.05 .* (rand(rng, size(S.e)...) .- 0.5)
    r0, parts0 = D.cost_parts(M, S)
    W = D.GpairWork(G)
    tol = 1e-10 * maximum(abs.(parts0.op)) + 1e-3

    @testset "templates" begin
        for n in 1:N, cn in G.cols[n], m in (1, 7, (isempty(other) ? 2 : other[1]))
            m == n && continue
            cm = G.cols[m][1]
            d = G.Df[:, cn] .- G.Df[:, cm]
            out = zeros(N)
            for e in eachindex(d); out[G.bus0[e]] += d[e]; out[G.bus1[e]] -= d[e]; end
            for k in eachindex(G.cap)
                du = (G.Du[k, cn] - G.Du[k, cm]) * G.cap[k]
                out[P.E.sys.link_bus0[k]] += du; out[P.E.sys.link_bus1[k]] -= du
            end
            want = zeros(N); want[n] += 1; want[m] -= 1
            @test maximum(abs.(out .- want)) < 1e-8
        end
    end

    pairs = [(3, 17), (10, 1), (25, 26), (40, 5)]
    isempty(other) || append!(pairs, [(other[1], 4), (12, other[1])])
    worst = Ref(0.0)
    @testset "gpair lines" begin
        for (n, m) in pairs, c in 1:C, τ in (1, rand(rng, 1:T)), (kn, km) in KINDS
            cn, cm = rand(rng, G.cols[n]), rand(rng, G.cols[m])
            l = D.gpair_line!(W, G, GN, S.θ, S.u, S.ω, r0, M, c, τ, n, m, cn, cm; kn, km)
            nb = D.gpair_breaks!(W, M, l)
            ts, Fs = W.ts[1:nb], W.F[1:nb]
            F(t) = D.gpair_F(M, W, l, t)
            @test issorted(ts) && W.sl > 0 && W.sr > 0
            @test linear_between(F, W, nb)
            # Λ from the knots against the direct sum
            for t in (ts[1], ts[end], 0.0, 137.0, -2500.0)
                @test isapprox(W.A(t), sum(D.line_cost(G, W.A, t, M.c_viol * M.Δt)); atol=1e-6 + 1e-10 * abs(W.A(t)))
            end
            worst[] = max(worst[], check_draws(F, W, nb, β))
            for t in (D.pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, β, rand(rng), W.lw), 50.0 * randn(rng), 3000.0 * randn(rng))
                S1 = deepcopy(S); r = copy(r0)
                D.gpair_commit!(S1.θ, S1.u, S1.ω, r, G, GN, l, c, cn, cm, t)
                r1, parts1 = D.cost_parts(M, S1)
                Ft = D.gpair_F(M, W, l, t) - D.gpair_F(M, W, l, 0.0)
                @test abs((parts1.op[c] - parts0.op[c]) - Ft) < tol
                maximum(abs.(r1 .- r)) < 1e-5 || println("DBG gpair n=$n m=$m c=$c τ=$τ cn=$cn cm=$cm t=$t yn=$(l.yn) ym=$(l.ym) bad nodes ", findall(x -> abs(x) > 1e-5, r1[c, τ, :] .- r[c, τ, :]), " ", (r1 .- r)[c, τ, findall(x -> abs(x) > 1e-5, r1[c, τ, :] .- r[c, τ, :])])
                @test maximum(abs.(r1 .- r)) < 1e-5
                gn, gm = GN.g[n], GN.g[m]
                kn || @test S1.ω[:, :, gn] == S.ω[:, :, gn]
                km || @test S1.ω[:, :, gm] == S.ω[:, :, gm]
                if all(0 .<= (S.ω[c, τ, gn], S1.ω[c, τ, gn], S.ω[c, τ, gm], S1.ω[c, τ, gm]) .<= 1)
                    want_r = copy(r0)
                    kn || (want_r[c, τ, n] += t)
                    km || (want_r[c, τ, m] -= t)
                    want_r[c, τ, :] .+= link_shortfall(G, S.u[c, τ, :], S1.u[c, τ, :], N)
                    @test maximum(abs.(r1 .- want_r)) < 1e-5
                end
                @test S1.e == S.e
                τs = setdiff(1:T, τ); cc = setdiff(1:C, c)
                @test S1.θ[:, τs, :] == S.θ[:, τs, :] && S1.θ[cc, :, :] == S.θ[cc, :, :]
                @test S1.ω[:, :, setdiff(1:size(S.ω, 3), (gn, gm))] == S.ω[:, :, setdiff(1:size(S.ω, 3), (gn, gm))]
                # reversibility
                Ft_ = [D.gpair_F(M, W, l, t + s) - D.gpair_F(M, W, l, t) for s in (-t, 100.0, -1000.0, 5000.0)]
                W1 = D.GpairWork(G)
                l1 = D.gpair_line!(W1, G, GN, S1.θ, S1.u, S1.ω, r, M, c, τ, n, m, cn, cm; kn, km)
                nb1 = D.gpair_breaks!(W1, M, l1)
                if isempty(W.A.links)      # (with a link the residual zeros found per segment may include round-off ones)
                    @test nb1 == nb
                    @test maximum(abs.(W1.ts[1:nb] .- (ts .- t)) ./ (1 .+ abs.(ts))) < 1e-7
                end
                for s in ts[1:7:end]
                    want = F(t + s - t) - F(t)
                    abs(s) < 1e6 && @test isapprox(D.gpair_F(M, W1, l1, s - t) - D.gpair_F(M, W1, l1, 0.0), want;
                                                   atol=1e-6 * (1 + abs(want)) + tol)
                end
                for (s, want) in zip((-t, 100.0, -1000.0, 5000.0), Ft_)
                    @test isapprox(D.gpair_F(M, W1, l1, s) - D.gpair_F(M, W1, l1, 0.0), want; atol=1e-7 * (1 + abs(want)) + tol)
                end
            end
        end
        println("  gpair worst quadrature error / tolerance: ", round(worst[]; sigdigits=3))
        @test worst[] < 1
    end

    units = [q for q in eachindex(snode) if carr(q) in ("hydro", "PHS", "H2") && all(>(1.0), ks[:, q])]
    units = vcat([filter(q -> carr(q) == cr, units)[1:min(end, 2)] for cr in ("hydro", "PHS", "H2")]...)
    worst[] = 0.0
    @testset "rupair lines" begin
        for q in units
            n = snode[q]
            p = D.upair_params(M, ks, kg, q, gas[n], n)
            far_ = isempty(other) ? mod1(n + 20, N) : other[1]
            followers = [(n, n), (mod1(n + 7, N), mod1(n + 7, N)), (far_, far_), (n, far_), (mod1(n + 7, N), mod1(n + 13, N))]
            for (m, mb) in followers, c in 1:C, (ka, kb) in KINDS
                a = rand(rng, 1:T); b = mod1(a + rand(rng, 1:T-1), T)
                cm = rand(rng, G.cols[m]); cn = m == n ? cm : rand(rng, G.cols[n])
                cmb = mb == m ? cm : rand(rng, G.cols[mb]); cnb = mb == n ? cmb : mb == m ? cn : rand(rng, G.cols[n])
                l = D.rupair_line!(W, G, GN, p[c], S.θ, S.u, S.e[:, :, q], S.ω, r0, M, c, n, m, a, b, cn, cm; mb, cnb, cmb, ka, kb)
                @test l.inbox && l.lo <= 0 <= l.hi
                nb = D.rupair_breaks!(W, M, l)
                ts, Fs = W.ts[1:nb], W.F[1:nb]
                F(t) = D.rupair_F(M, W, l, t)
                @test issorted(ts) && ts[1] == l.lo && ts[end] == l.hi
                @test linear_between(F, W, nb)
                worst[] = max(worst[], check_draws(F, W, nb, β))
                if m == n == mb && ka && kb                      # the potential of :upair
                    lu = D.upair_line(p[c], S.e[:, :, q], S.ω[:, :, gas[n]], r0[:, :, n], c, a, b)
                    for t in (l.lo, l.hi, 0.3 * l.lo)
                        @test isapprox(F(t) - F(0.0), D.upair_F(p[c], lu, t) - D.upair_F(p[c], lu, 0.0); atol=tol)
                    end
                end
                for t in (D.pl_invcdf(W.ts, W.F, nb, 0.0, 0.0, β, rand(rng), W.lw), l.lo + rand(rng) * (l.hi - l.lo),
                          (l.lo + rand(rng) * (l.hi - l.lo)) / 100)
                    S1 = deepcopy(S); r = copy(r0)
                    D.rupair_commit!(S1.θ, S1.u, view(S1.e, :, :, q), S1.ω, r, G, GN, l, c, t)
                    r1, parts1 = D.cost_parts(M, S1)
                    @test abs((parts1.op[c] - parts0.op[c]) - (F(t) - F(0.0))) < tol
                    if maximum(abs.(r1 .- r)) >= 1e-5 || abs((parts1.op[c] - parts0.op[c]) - (F(t) - F(0.0))) >= tol
                        bad = findall(x -> abs(x) > 1e-5, r1 .- r)
                        println("DBG rupair q=$q n=$n m=$m c=$c a=$a b=$b cn=$cn cm=$cm t=$t lo=$(l.lo) hi=$(l.hi) ", bad[1:min(end,6)], " ", (r1 .- r)[bad[1:min(end,6)]], " dop ", (parts1.op[c] - parts0.op[c]) - (F(t) - F(0.0)), " ηin ", p[c].ηin, " qt ", p[c].qt)
                    end
                    @test maximum(abs.(r1 .- r)) < 1e-5
                    xa, xb = D.rupair_x(l, t)
                    for (τ, mm, gas, x) in ((a, m, ka, xa), (b, mb, kb, xb))
                        g = GN.g[mm]
                        gas || @test S1.ω[c, τ, g] == S.ω[c, τ, g]
                        want_r = r0[c, τ, :]
                        gas || (want_r[mm] += x)
                        want_r .+= link_shortfall(G, S.u[c, τ, :], S1.u[c, τ, :], N)
                        0 <= S.ω[c, τ, g] <= 1 && 0 <= S1.ω[c, τ, g] <= 1 && @test maximum(abs.(r1[c, τ, :] .- want_r)) < 1e-5
                    end
                    τs = setdiff(1:T, (a, b))
                    @test S1.θ[:, τs, :] == S.θ[:, τs, :] && S1.ω[:, τs, :] == S.ω[:, τs, :]
                    raised = [mod1(a + j, T) for j in 1:mod(b - a, T)]
                    @test S1.e[c, setdiff(1:T, raised), q] == S.e[c, setdiff(1:T, raised), q]
                    want = [F(t + s) - F(t) for s in (-t, l.lo - t, l.hi - t)]
                    W1 = D.GpairWork(G)
                    l1 = D.rupair_line!(W1, G, GN, p[c], S1.θ, S1.u, S1.e[:, :, q], S1.ω, r, M, c, n, m, a, b, cn, cm; mb, cnb, cmb, ka, kb)
                    @test isapprox(l1.lo, l.lo - t; atol=1e-12) && isapprox(l1.hi, l.hi - t; atol=1e-12)
                    nb1 = D.rupair_breaks!(W1, M, l1)
                    for (s, w) in zip((-t, l1.lo, l1.hi), want)
                        @test isapprox(D.rupair_F(M, W1, l1, s) - D.rupair_F(M, W1, l1, 0.0), w; atol=1e-7 * (1 + abs(w)) + tol)
                    end
                end
            end
        end
        println("  rupair worst quadrature error / tolerance: ", round(worst[]; sigdigits=3))
        @test worst[] < 1
    end

    @testset "sweeps" begin
        rngs = [MersenneTwister(50 + c) for c in 1:C]
        S1 = deepcopy(S); r = copy(r0)
        st = D.gpair_sweep!(S1.θ, S1.u, S1.ω, r, M, G, GN, β, rngs; ndraw=2, keep=7)
        r1, parts1 = D.cost_parts(M, S1)
        @test st.draws == 2T * C
        @test maximum(abs.((parts1.op .- parts0.op) .- st.dcost)) < 1e-9 * maximum(abs.(parts0.op)) + 1
        @test maximum(abs.(r1 .- r)) < 1e-4
        println("  gpair sweep: Δcost ", round.(st.dcost; sigdigits=3), ", walls ", st.walls)
        ru = [D.RUnit(q, snode[q]) for q in units]
        S2 = deepcopy(S); r = copy(r0)
        st = D.rupair_sweep!(S2.θ, S2.u, S2.e, S2.ω, r, M, ks, kg, G, GN, ru, β, rngs; ndraw=100, keep=7)
        r1, parts1 = D.cost_parts(M, S2)
        @test st.draws == 100 * length(ru) * C
        @test maximum(abs.((parts1.op .- parts0.op) .- st.dcost)) < 1e-9 * maximum(abs.(parts0.op)) + 1
        @test maximum(abs.(r1 .- r)) < 1e-4
        println("  rupair sweep: Δcost ", round.(st.dcost; sigdigits=3), ", walls ", st.walls)
        for (follow, kinds) in ((:same, true), (:own, true), (:free, true), (:free, false))
            S3 = deepcopy(S); r = copy(r0)
            st = D.rupair_sweep!(S3.θ, S3.u, S3.e, S3.ω, r, M, ks, kg, G, GN, ru, β, rngs; ndraw=60, keep=7, follow, kinds)
            r1, parts1 = D.cost_parts(M, S3)
            @test maximum(abs.((parts1.op .- parts0.op) .- st.dcost)) < 1e-9 * maximum(abs.(parts0.op)) + 1
            @test maximum(abs.(r1 .- r)) < 1e-4
            follow == :own && @test S3.θ == S.θ && S3.u == S.u
        end
        S4 = deepcopy(S); r = copy(r0)
        st = D.gpair_sweep!(S4.θ, S4.u, S4.ω, r, M, G, GN, β, rngs; ndraw=2, keep=7, kinds=true)
        r1, parts1 = D.cost_parts(M, S4)
        @test maximum(abs.((parts1.op .- parts0.op) .- st.dcost)) < 1e-9 * maximum(abs.(parts0.op)) + 1
        @test maximum(abs.(r1 .- r)) < 1e-4
    end
end
