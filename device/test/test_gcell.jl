# The gas-only tilt cells `:gcell` (device/src/gcell.jl) on Julia arrays. Deterministic (fixed seeds), no statistics.
#   1. operator: the flow change of a global cell equals that of the transfer templates of `:gpair`; a local cell changes
#      the net outflow of the cell's nodes by their injection change, of the ring nodes by q, of all other nodes not at all;
#   2. incremental = global: the change of F equals the change of `cost_parts` (op) at random E; the residual cache equals
#      the global residual; residuals unchanged away from ring and link-end nodes; units outside the box unchanged;
#   3. reversibility: from the new state the movable set is the same, the support is shifted by −E, −E returns the state
#      and J(−E) from the new state = −J(E);
#   4. Jacobian: exp J equals the finite-difference determinant of x → x(E) (cell units and ring units) on small cells;
#   5. draw: the empirical CDF of many slice draws against quadrature of exp(J − β F) (fixed seed; tolerance 4 standard errors).
# Set-up: the H31 problem of CONFIG (default 76 nodes: 6 AC components), far starts, 4 chains.
#   nice -n 19 julia --project=device -t 4 device/test/test_gcell.jl [CONFIG]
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
S.u .= 0.9 .* (2 .* rand(rng, size(S.u)...) .- 1)
S.u[:, 1:4:end, :] .*= 1.3                                  # some links beyond saturation
S.θ .+= 0.002 .* randn(rng, size(S.θ)...)                   # some lines beyond their limits
S.ω .= 0.02 .+ 0.96 .* rand(rng, size(S.ω)...)
S.ω[rand(rng, size(S.ω)...).<0.15] .= -0.001                # frozen units
S.ω[rand(rng, size(S.ω)...).<0.05] .= 1.002
r = copy(DV.cost_parts(M, S)[1])
op(S) = DV.cost_parts(M, S)[2].op
trees = ["global" => DV.gas_tree(G, V.P.E.sys, V.P.E.parts[1:end-1]),
         "local" => DV.gas_tree(G, V.P.E.sys, V.P.E.parts[1:end-1]; d0=1, halo=HALO)]
scale = maximum(abs.(op(S)))
tol = 1e-11 * scale + 1e-3

netflow(dθ) = begin
    out = zeros(N)
    for e in eachindex(G.lb)
        f = G.lb[e] * (dθ[G.bus0[e]] - dθ[G.bus1[e]])
        out[G.bus0[e]] += f; out[G.bus1[e]] -= f
    end
    out
end

"A prepared random (cell, chain, step) with an E inside the support; nothing when a child has no movable unit."
function random_move(W, tr, ic, c, τ; frac=rand(rng))
    DV.gcell_prepare!(W, rng, tr, GN, S.ω, ic, c, τ) || return nothing
    lo, hi = DV.gcell_support(W)
    hi - lo > 1e-6 || return nothing
    return lo + (hi - lo) * (0.02 + 0.96 * frac)
end

for (name, tr) in trees
    nl = count(c -> !c.isglobal, tr.cells)
    println("$name tree: $(length(tr.cells)) cells, $nl local, cross-component $(count(c -> length(unique(tr.comp[vcat(c.A, c.B)])) > 1, tr.cells))")
    W = DV.GcellWork(G, tr)
    @testset "$name: operator" begin
        for (ic, cell) in enumerate(tr.cells), c in (1, C)
            E = random_move(W, tr, ic, c, rand(rng, 1:T))
            E === nothing && continue
            E *= 0.3
            DV.gcell_state!(W, G, tr, S.u, E) == -Inf && (DV.gcell_clear!(W, tr); continue)
            dp = zeros(N)
            for i in 1:W.m; dp[W.node[i]] += W.xn[i] - W.x0[i]; end
            @test abs(sum(dp[cell.A]) - E) < 1e-6 * (1 + abs(E))
            @test abs(sum(dp[cell.B]) + E) < 1e-6 * (1 + abs(E))
            out = netflow(W.dth)
            for k in eachindex(G.cap)
                f = W.du[k] * G.cap[k]
                out[G.lbus0[k]] += f; out[G.lbus1[k]] -= f
            end
            want = copy(dp)
            for (j, n) in enumerate(cell.ring); want[n] += W.q[j]; end
            @test maximum(abs.(out .- want)) < 1e-6 * (1 + abs(E))
            if cell.isglobal
                # against the templates of :gpair (the same column choice: the first link)
                sel = copy(W.sel)
                for cp in cell.comps; W.sel[cp] = isempty(tr.opts[cp]) ? 0 : 1; end
                DV.gcell_clear!(W, tr); 
                for cp in eachindex(tr.opts); W.du[cp <= length(W.du) ? cp : 1] = 0.0; end
                fill!(W.du, 0.0); fill!(W.inj, 0.0)
                DV.gcell_state!(W, G, tr, S.u, E)
                dθ = zeros(N); du = zeros(length(G.cap))
                for n in vcat(cell.A, cell.B)
                    cn = G.cols[n][1]
                    dθ .+= dp[n] .* G.Dθ[:, cn]; du .+= dp[n] .* G.Du[:, cn]
                end
                if all(length(G.cols[n]) == 1 || length(tr.opts[tr.comp[n]]) == 1 for n in vcat(cell.A, cell.B))
                    @test maximum(abs.(netflow(dθ) .- netflow(W.dth))) < 1e-6 * (1 + abs(E))
                    @test maximum(abs.(du .- W.du)) < 1e-8 * (1 + abs(E))
                end
                W.sel .= sel
            end
            DV.gcell_clear!(W, tr)
            fill!(W.du, 0.0); fill!(W.inj, 0.0); fill!(W.dth, 0.0)
        end
    end
    @testset "$name: incremental and reversible" begin
        ndone = 0
        for (ic, cell) in enumerate(tr.cells), c in 1:C
            τ = rand(rng, 1:T)
            E = random_move(W, tr, ic, c, τ)
            E === nothing && continue
            frac = E
            β = V.P.βv
            f0 = DV.gcell_eval!(W, G, tr, GN, M, S.θ, S.u, S.ω, r, β, 0.0)
            f1 = DV.gcell_eval!(W, G, tr, GN, M, S.θ, S.u, S.ω, r, β, E)
            f1[1] == -Inf && continue
            lo, hi = DV.gcell_support(W)
            movable = W.node[1:W.m]
            sel = copy(W.sel)
            old = (θ=copy(S.θ), ω=copy(S.ω), u=copy(S.u), r=copy(r))
            op0 = op(S)
            DV.gcell_commit!(W, G, tr, GN, S.θ, S.u, S.ω, r, E)
            d = op(S) .- op0
            moved = maximum(abs.(S.θ .- old.θ))
            @test abs(d[c] - (f1[3] - f0[3])) < tol
            @test maximum(abs.(d[setdiff(1:C, c)]); init=0.0) == 0
            @test maximum(abs.(DV.cost_parts(M, S)[1] .- r)) < 1e-5
            special = Set(cell.ring)
            for cp in cell.comps, o in tr.opts[cp]; push!(special, G.lbus0[o.k], G.lbus1[o.k]); end
            others = [n for n in 1:N if !(n in special)]
            @test r[c, τ, others] == old.r[c, τ, others]
            @test S.ω[c, τ, :][old.ω[c, τ, :].<=0] == old.ω[c, τ, :][old.ω[c, τ, :].<=0] || !cell.isglobal
            @test count(!=(0), S.θ .- old.θ) <= cell.nD
            # back
            @test DV.gcell_prepare!(W, rng, tr, GN, S.ω, ic, c, τ)
            W.sel .= sel
            @test W.node[1:W.m] == movable
            lo2, hi2 = DV.gcell_support(W)
            @test isapprox(lo2, lo - E; atol=1e-7 * (hi - lo)) && isapprox(hi2, hi - E; atol=1e-7 * (hi - lo))
            b1 = DV.gcell_eval!(W, G, tr, GN, M, S.θ, S.u, S.ω, r, β, -E)
            @test isapprox(b1[2], -f1[2]; atol=1e-6)
            DV.gcell_commit!(W, G, tr, GN, S.θ, S.u, S.ω, r, -E)
            @test maximum(abs.(S.ω .- old.ω)) < 1e-8
            @test maximum(abs.(S.θ .- old.θ)) < 1e-6 * moved + 1e-12
            @test maximum(abs.(S.u .- old.u)) < 1e-9
            @test maximum(abs.(r .- old.r)) < 1e-5
            S.θ .= old.θ; S.ω .= old.ω; S.u .= old.u; r .= old.r
            ndone += 1
        end
        println("  $name: $ndone moves checked")
        @test ndone > length(tr.cells)
    end
    @testset "$name: Jacobian against finite differences" begin
        ndone = 0; worst = 0.0
        small = [ic for (ic, c) in enumerate(tr.cells) if length(c.A) + length(c.B) <= 8]
        for ic in small[1:2:end], c in (2,)
            τ = rand(rng, 1:T)
            E = random_move(W, tr, ic, c, τ; frac=0.2 + 0.6rand(rng))
            E === nothing && continue
            E *= 0.5
            cell = tr.cells[ic]
            J = DV.gcell_state!(W, G, tr, S.u, E)
            J == -Inf && (DV.gcell_clear!(W, tr); continue)
            DV.gcell_clear!(W, tr)
            nodes = vcat(W.node[1:W.m], [n for n in cell.ring if GN.g[n] > 0])
            κ = [GN.p[c, n].κ for n in nodes]
            x0 = [κ[i] * S.ω[c, τ, GN.g[n]] for (i, n) in enumerate(nodes)]
            sel = copy(W.sel)
            function map_(x)                               # every unit's output after the move by E from x
                old = S.ω[c, τ, :]
                for (i, n) in enumerate(nodes); S.ω[c, τ, GN.g[n]] = x[i] / κ[i]; end
                DV.gcell_prepare!(W, rng, tr, GN, S.ω, ic, c, τ) || error("lost the cell")
                W.sel .= sel
                DV.gcell_state!(W, G, tr, S.u, E) == -Inf && error("E left the support")
                out = copy(x)
                for i in 1:W.m; out[i] = W.xn[i]; end
                j = W.m
                for (k, n) in enumerate(cell.ring)
                    GN.g[n] > 0 && (out[j+=1] += W.q[k])
                end
                DV.gcell_clear!(W, tr)
                S.ω[c, τ, :] .= old
                return out
            end
            n = length(nodes)
            Jm = zeros(n, n)
            for i in 1:n
                h = i <= W.m ? 2e-4 * min(x0[i], κ[i] - x0[i]) : 1e-3 * κ[i]      # the ring units' map is a translation
                xp = copy(x0); xm = copy(x0); xp[i] += h; xm[i] -= h
                Jm[:, i] = (map_(xp) .- map_(xm)) ./ 2h
            end
            err = abs(log(abs(det(Jm))) - J)
            worst = max(worst, err)
            @test err < 1e-5
            ndone += 1
        end
        println("  $name: $ndone Jacobians, worst |log det − J| = ", round(worst; sigdigits=3))
    end
    @testset "$name: draw against quadrature" begin
        ndone = 0; worst = 0.0
        for (ic, c) in ((1, 1), (length(tr.cells) ÷ 2, 2), (length(tr.cells), 3), (length(tr.cells) - 2, 4))
            β = V.P.βv
            τ = rand(rng, 1:T)
            seed = rand(rng, 1:10^6)
            prep() = DV.gcell_prepare!(W, MersenneTwister(seed), tr, GN, S.ω, ic, c, τ)
            prep() || continue
            lo, hi = DV.gcell_support(W)
            f(E) = DV.gcell_eval!(W, G, tr, GN, M, S.θ, S.u, S.ω, r, β, E)[1]
            # quadrature: a fine grid on the part within 40 of the maximum
            grid = range(lo, hi; length=20_003)[2:end-1]
            v = [f(E) for E in grid]
            for _ in 1:3
                keep = findall(>(maximum(v) - 40), v)
                a = grid[max(1, first(keep) - 1)]; b = grid[min(end, last(keep) + 1)]
                grid = range(a, b; length=20_001)
                v = [f(E) for E in grid]
            end
            p = exp.(v .- maximum(v)); cdf = cumsum(p) ./ sum(p)
            old = (θ=copy(S.θ), ω=copy(S.ω), u=copy(S.u), r=copy(r))
            # independent draws from a chain of the slice sampler started at E = 0, every 10th kept
            drng = MersenneTwister(seed + 1)
            st = DV.GcellStats(1, C)
            n = 4000; xs = zeros(n); E0 = 0.0
            for i in 1:n*10
                prep()
                E0 += DV.gcell_draw!(W, drng, G, tr, GN, M, S.θ, S.u, S.ω, r, β, st, 1)
                i % 10 == 0 && (xs[i÷10] = E0)
            end
            for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                E = grid[searchsortedfirst(cdf, q)]
                err = abs(mean(xs .<= E) - q) / sqrt(q * (1 - q) / n)
                worst = max(worst, err)
                @test err < 4.5
            end
            S.θ .= old.θ; S.ω .= old.ω; S.u .= old.u; r .= old.r
            ndone += 1
        end
        println("  $name: $ndone cells drawn, worst CDF deviation in standard errors = ", round(worst; sigdigits=3))
    end
end
