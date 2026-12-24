# Checks of the core (docs/barrier_test.md §4). julia --project=. -t 4 barrier/test/runtests.jl   (root project)
using Test, LinearAlgebra, SparseArrays, Random, Statistics, Printf
isdefined(Main, :Barrier) || include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
const BR = Main.Barrier

"mean and standard error by batch means"
function mean_se(x; nb=50)
    n = length(x) ÷ nb; m = [mean(@view x[(i-1)*n+1:i*n]) for i in 1:nb]
    return mean(m), std(m) / sqrt(nb)
end

"pi on a box grid: normalised weights (midpoint rule) and the points."
function quadrature(P, lo, hi, n)
    d = length(lo); h = (hi .- lo) ./ n
    pts = vec(collect(Iterators.product((lo[i] .+ h[i] .* ((1:n) .- 0.5) for i in 1:d)...)))
    lw = map(pts) do x
        s = -P.beta * sum(P.c[i] * x[i] for i in 1:d)
        for a in axes(P.A, 1)
            u = P.a0[a] + sum(P.A[a, i] * x[i] for i in 1:d)
            u > 0 || return -Inf
            s += P.b[a] * log(u)
        end
        s
    end
    w = exp.(lw .- maximum(lw)); return pts, w ./ sum(w)
end

function chain_run(P, x0; k, npass, n, seed=1, ntask=1, shifts=Vector{Float64}[])
    C = BR.Chain(BR.Plan(P), x0; k, seed, store=npass > 1, ntask, shifts); X = zeros(n, length(x0))
    for i in 1:n; BR.step!(C, npass); X[i, :] .= BR.coordinates(C); end
    return X, C
end

poly(A, a0, c, b) = BR.Polytope(sparse(A), a0, c, b isa Number ? fill(float(b), length(a0)) : b, 1.0)
"box [0, 1]^d with one random cut that keeps the centre"
function random_box(d, seed, b)
    rng = Xoshiro(seed); v = randn(rng, d); I_ = Matrix(1.0I, d, d)
    return poly(vcat(I_, -I_, v'), vcat(zeros(d), ones(d), 0.25 - sum(v) / 2), 6 .* randn(rng, d), b isa Function ? b(2d + 1) : b)
end

"A problem of three nodes and six steps in the form of extract_c.jl, with every kind of store, unit, line and link; node 3 has no gas unit."
function small_problem()
    T, N = 6, 3; rng = Xoshiro(9); C = 1
    scar = ["hydro", "PHS", "battery", "H2", "hydro"]; snode = [1, 1, 2, 2, 3]; ns = length(scar)
    states = [(; label="far", theta=0.1 .* randn(rng, C, T, N), omega=fill(0.5, C, T, 5), u=fill(0.1, C, T, 1), e=0.5 .+ reshape([0.002, 0.02, 0.05, 0.01, 0.002], 1, 1, ns) .* randn(rng, C, T, ns), history=zeros(1, 0))]
    return (; N, T, C, dt=24.0, beta=4e-5, c_shed=3000.0, c_dump=5.0, c_viol=3000.0, kappa0=1.0, bus0=[1, 2, 1], bus1=[2, 3, 3], lbus0=[1], lbus1=[3], b=[900.0, 700.0, 500.0], lim=[400.0, 300.0, 500.0],
        kcap=[250.0], mc=[120.5, 120.4, 11.4, 0.01, 0.01], unode=[1, 2, 2, 1, 3], ucar=["gas", "gas", "nuclear", "ror", "ror"], Acap=[1500.0, 1200.0, 300.0, 100.0, 80.0], kg=[1500.0, 1200.0, 300.0, 100.0, 80.0],
        snode, scar, ks=[300.0, 200.0, 150.0, 60.0, 120.0], h=[900.0, 60.0, 6.0, 168.0, 400.0], etain=[0.0, 0.87, 0.98, 0.8, 0.0], etaout=[0.9, 0.87, 0.98, 0.58, 0.9], qt=[0.3, 0.0, 0.0, 0.0, 0.3], smc=fill(0.01, ns),
        cren=[0.0], dnet=reshape(300.0 .+ 700.0 .* randn(rng, C * T * N), C, T, N), phi=[1.0, -1.0, 1.0], cuts=[([1], [2, 3])], hcols=String[], states)
end

@testset "barrier" begin
    @testset "analysis, factor, directions" begin
        rng = Xoshiro(1)
        for sys in (BR.one_store(12), BR.meshed(16), BR.meshed(16, 6; every=5))
            pl = BR.Plan(sys.P; order=sys.order); S = pl.S; n = length(pl.bc)
            C = BR.Chain(pl, BR.references(sys).starts[2]; k=8, store=true)
            BR.new_round!(C)
            Ap = Matrix(sys.P.A[pl.lperm, S.perm]); M = Ap' * Diagonal(C.r .^ 2 ./ C.q) * Ap
            L = zeros(n, n); for j in 1:n, p in S.Lp[j]:S.Lp[j+1]-1; L[S.Li[p], j] = C.Lx[p]; end
            dg = Diagonal(1 ./ sqrt.(diag(M)))
            @test maximum(abs, dg * (L * L' - M) * dg) < 1e-12
            W = zeros(n, n); D = zeros(size(Ap))
            for j in 1:n
                W[S.first[j]:j, j] .= C.W[pl.offw[j]+1:pl.offw[j+1]]; D[pl.la[j]:pl.lb[j], j] .= C.D[pl.offd[j]+1:pl.offd[j+1]]
            end
            H = Diagonal(sqrt.(C.r .^ 2 ./ C.q)) * D
            @test maximum(abs, H' * H - I) < 1e-6                      # orthonormal in M
            @test maximum(abs.(Ap * W - D) ./ (abs.(Ap) * abs.(W) .+ 1e-300)) < 1e-12    # nothing outside the ranges
            for lev in S.levels, a in axes(Ap, 1)                      # one direction of a level per limit
                count(j -> pl.la[j] <= a <= pl.lb[j], lev) <= 1 || (@test false)
            end
            @test sort(reduce(vcat, S.levels)) == 1:n
        end
    end

    @testset "lost pivots: distances over 16 orders of magnitude" begin
        sys = BR.meshed(64); P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); C = BR.Chain(pl, BR.references(sys).starts[2]; k=8, ntask=1); lost = 0
        for s in 1:200
            rng = Xoshiro(s); C.r .= 10.0 .^ (12 .* rand(rng, length(C.r)) .- 6); lost += BR.factor!(C)
            ok = all(isfinite, C.Lx)
            for j in eachindex(C.x); W = C.work[1]; BR.direction!(W.w, 0, W.d, 0, pl, C.Lx, j); ok &= all(isfinite, @view W.w[1:j-pl.S.first[j]+1]) && any(!=(0.0), @view W.d[1:pl.lb[j]-pl.la[j]+1]); end
            ok || @test ok
        end
        @test lost > 0
    end

    @testset "the draw on a line: hull above, quantiles" begin
        for seed in 1:12
            rng = Xoshiro(seed); n = rand(rng, 2:40); rho = randn(rng, n) ./ sqrt(n) ./ 3; s = 3 * randn(rng)
            q = seed % 3 == 0 ? fill(10.0, n) : [rand(rng, (0.01, 2.0, 10.0)) for _ in 1:n]; p = seed % 3 == 0 ? 10.0 : 0.0
            seed % 4 == 0 && (rho .= abs.(rho); s = abs(s) + 1)        # unbounded to one side
            E = BR.Envelope(); lo = maximum(rho) > 0 ? -1 / maximum(rho) : -Inf; hi = minimum(rho) < 0 ? -1 / minimum(rho) : Inf
            f(t) = BR.logprod(rho, n, p, q, 0, t) - s * t
            t, _ = BR.draw_line!(rng, E, rho, n, p, q, 0, s)
            hull(t) = (i = searchsortedlast(@view(E.z[2:E.n]), t) + 1; E.h[i] + E.g[i] * (t - E.t[i]))
            a, b = max(lo, E.t[1] - 200), min(hi, E.t[E.n] + 200); g = a .+ (b - a) .* (0.5:1:99999.5) ./ 1e5
            @test all(hull(t) >= f(t) - 1e-8 * (1 + abs(f(t))) for t in g if isfinite(f(t)))
            w = exp.(f.(g) .- maximum(f.(g))); cdf = cumsum(w) ./ sum(w)
            N = 40000; xs = [BR.draw_line!(rng, E, rho, n, p, q, 0, s)[1] for _ in 1:N]
            for pr in (0.05, 0.25, 0.5, 0.75, 0.95)
                x = g[searchsortedfirst(cdf, pr)]
                @test abs(count(<=(x), xs) / N - cdf[searchsortedfirst(cdf, pr)]) < 4.5 * sqrt(pr * (1 - pr) / N) + 1e-4
            end
        end
    end

    @testset "long lines: power sums of the small terms" begin
        worst = 0.0; E = BR.Envelope(); share = 0.0
        for seed in 1:20, n in (64, 100, 1000, 30000)
            rng = Xoshiro(seed); rho = randn(rng, n) .* exp.(2 .* randn(rng, n)); rho ./= 2norm(rho); tmax = 8 / sqrt(4 * sum(abs2, rho)); BR.split!(E, rho, n, tmax); share = max(share, n == 30000 ? E.nb / n : 0.0)
            for t in (-1, -0.3, 1e-3, 0.2, 0.9) .* tmax
                -1 / maximum(rho) < t < -1 / minimum(rho) || continue
                f, g, h = BR.series(E.S, t); G, H = BR.slopes(E.big, E.nb, 4.0, rho, 0, t); G0, H0 = BR.slopes(rho, n, 4.0, rho, 0, t)
                worst = max(worst, abs(BR.logprod(E.big, E.nb, 4.0, rho, 0, t) + 4f - BR.logprod(rho, n, 4.0, rho, 0, t)), abs(G + 4g - G0) / sqrt(-H0), abs(H + 4h - H0) / -H0)
            end
        end
        @printf("   largest error %.1e; share evaluated one by one at 30000 limits up to %.3f\n", worst, share); @test worst < 1e-8
    end

    @testset "1 to 3 coordinates against quadrature; k and passes; b = 0" begin
        worst = 0.0
        for d in 1:3, (b, tag) in ((2.0, "b 2"), (m -> [0.1 + 1.9 * (a % 2) for a in 1:m], "b mixed"), (0.0, "b 0"))
            P = random_box(d, 10d, b); pts, w = quadrature(P, zeros(d), ones(d), (20000, 700, 110)[d])
            for (k, np) in (tag == "b 2" ? ((4, 1), (8, 1), (32, 1), (8, 3)) : tag == "b 0" ? ((2, 1), (8, 2)) : ((:kappa, 1), (8, 2)))
                kk = k === :kappa ? 4 .* P.b : k
                X, _ = chain_run(P, fill(0.5, d); k=kk, npass=np, n=60000)
                for i in 1:d
                    xi = [p[i] for p in pts]; m = sum(w .* xi); mu, se = mean_se(@view X[2001:end, i])
                    worst = max(worst, abs(mu - m) / (se + 1e-4)); @test abs(mu - m) < 4 * se + 1e-4
                    o = sortperm(xi); cd = cumsum(w[o])
                    for pr in (0.1, 0.5, 0.9)
                        z = xi[o][searchsortedfirst(cd, pr)] + 0.5 / (20000, 700, 110)[d]; pz = sum(w[xi .< z]); mu, se = mean_se(@view(X[2001:end, i]) .< z)
                        worst = max(worst, abs(mu - pz) / (se + 1e-3)); @test abs(mu - pz) < 4 * se + 1e-3
                    end
                end
            end
        end
        @printf("   largest deviation from quadrature: %.1f standard errors\n", worst)
    end

    @testset "systems: identity, balances, k and passes" begin
        for (sys, setting) in ((BR.one_store(8), "flat"), (BR.one_store(8), "level"), (BR.meshed(16), "flat"), (BR.meshed(9, 4; every=4), "level"))
            P = BR.weigh(sys, setting); pl = BR.Plan(P; order=sys.order); ref = BR.references(sys); R = BR.Record(sys, pl, ref; nrand=2)
            res = map(((2.0, 1), (4.0, 1), (16.0, 1), (4.0, 3))) do (kappa, np)       # k = kappa b: 4, 8, 32 for b = 2
                rs = [BR.run_chain(sys, pl, R, ref.starts[s]; k=kappa .* P.b, npass=np, n=6000, seed=10s + np, ntask=1) for s in 1:2]
                x = BR.coordinates(rs[1].C)
                for (nm, tol) in ((:balance, 1e-6), (:storage, 1e-6)); haskey(sys.q, nm) || continue
                    @test maximum(abs(BR.value(a, x)) for a in sys.q[nm]) < tol
                end
                @test maximum(abs, BR.slacks(P, x) .- BR.distances(rs[1].C)) < 1e-6
                Xs = [r.X for r in rs]
                for id in BR.identity(Xs; burn=600); @test abs(id.z) < 4; end
                J = BR.judge(R.names[1:length(sys.obs)+1], Xs; burn=600)
                @printf("   %-12s %-5s kappa %4.0f passes %d: cost %.4g MEUR, tau %.1f (slowest %.1f); identity %+.1f %+.1f\n", sys.name, setting, kappa, np, J[1].mean, J[1].τ, maximum(j.τ for j in J), (id.z for id in BR.identity(Xs; burn=600))...)
                J
            end
            for r in res[2:end], (a, b) in zip(res[1], r)
                e(j) = j.sd * sqrt(max(j.τ, 1) / 10800); d = abs(a.mean - b.mean) / sqrt(e(a)^2 + e(b)^2)
                @test d < 4.5
                d < 4.5 || println("      ", a.name, " ", a, " ", b)
            end
        end
    end

    @testset "draw along a fixed shift: exact, target invariant, b = 0 and b > 0" begin
        sys = BR.one_store(8); ref = BR.references(sys)
        for setting in ("zero", "level", "flat")          # exact: quantiles of one draw from one state against quadrature of pi on the line
            P = BR.weigh(sys, setting); pl = BR.Plan(P; order=sys.order); x0 = ref.starts[1]; w = BR.level_shifts(sys)[1]
            C = BR.Chain(pl, x0; k=8, ntask=1, shifts=[w]); u0 = copy(C.u); xs0 = copy(C.x)
            @test Set(sys.kind[pl.lperm[C.shifts[1].a]]) == Set([:level_lo, :level_hi])        # it moves nothing but level limits
            ts = map(1:20000) do i; C.round = i; copyto!(C.u, u0); copyto!(C.x, xs0); BR.shift!(C, 1); end
            u, d = P.A * x0 .+ P.a0, P.A * w; up = [d[a] / u[a] for a in eachindex(u)]; lo, hi = -1 / maximum(up), -1 / minimum(up)
            g = lo .+ (hi - lo) .* (0.5:1:19999.5) ./ 20000
            lw = [-P.beta * sum(P.c .* w) * t + sum(P.b[a] == 0 ? 0.0 : P.b[a] * log(1 + t * up[a]) for a in eachindex(u)) for t in g]
            cdf = cumsum(exp.(lw .- maximum(lw))); cdf ./= cdf[end]
            for pr in (0.05, 0.25, 0.5, 0.75, 0.95); x = g[searchsortedfirst(cdf, pr)]; @test abs(count(<=(x), ts) / 20000 - pr) < 4.5 * sqrt(pr * (1 - pr) / 20000) + 2e-4; end
        end
        for b in (0.0, 2.0, m -> [a % 2 == 0 ? 0.0 : 1.5 for a in 1:m]), d in 2:3      # invariance: small polytopes against quadrature
            P = random_box(d, 7d, b); np = (0, 700, 110)[d]; pts, w = quadrature(P, zeros(d), ones(d), np)
            X, _ = chain_run(P, fill(0.5, d); k=8, npass=1, n=60000, shifts=[ones(d), [1.0; -0.5; zeros(d - 2)]])
            for i in 1:d, pw in 1:2
                mu, se = mean_se(@view(X[2001:end, i]) .^ pw); @test abs(mu - sum(w .* [p[i]^pw for p in pts])) < 4 * se + 1e-4
            end
        end
        for setting in ("zero", "flat", "level")          # a store: with and without the draw
            P = BR.weigh(sys, setting); pl = BR.Plan(P; order=sys.order); R = BR.Record(sys, pl, ref; nrand=2)
            J = map((false, true)) do sh
                r = [BR.run_chain(sys, pl, R, ref.starts[s]; k=setting == "zero" ? 8 : 4 .* P.b, n=20000, seed=30 + s, ntask=1, shift=sh) for s in 1:2]
                BR.judge(R.names[1:length(sys.obs)+1], [x.X for x in r]; burn=1000)
            end
            i = findfirst(j -> j.name == "mean level 1", J[1])
            @printf("   shift draw, weights %-5s: mean level %.4f / %.4f (off / on), sd %.3f, tau %.0f / %.0f passes\n", setting, J[1][i].mean, J[2][i].mean, J[2][i].sd, J[1][i].τ, J[2][i].τ)
            for (a, b) in zip(J...); e(j) = j.sd * sqrt(max(j.τ, 1) / 38000); @test abs(a.mean - b.mean) < 4.5 * sqrt(e(a)^2 + e(b)^2); end
        end
    end

    @testset "b = 0: mean cost of a store against the transfer matrix" begin
        sys = BR.one_store(8); P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); ref = BR.references(sys); R = BR.Record(sys, pl, ref; nrand=2)
        ex = BR.exact_cost_store(8; beta=P.beta, M=800, nc=750); @test abs(ex - BR.exact_cost_store(8; beta=P.beta, M=400, nc=750)) < 300
        long, left = BR.exact_cost_long(32; beta=P.beta, M=600, nc=300); @test abs(BR.exact_cost_store(32; beta=P.beta, M=600, nc=300) - long) < 1 && left < 1e-9      # trace against leading eigenvalue
        X = [BR.run_chain(sys, pl, R, ref.starts[s]; k=8, n=30000, seed=s, ntask=1, shift=true).X for s in 1:2]
        J = BR.judge(R.names[1:1], X; burn=1000)[1]; mu = 1e6 * J.mean + BR.absolute_cost(sys, ref); se = 1e6 * J.sd * sqrt(J.τ / 58000)
        @printf("   mean cost %.4f +- %.4f MEUR, exact %.4f; LP optimum %.4f\n", mu / 1e6, se / 1e6, ex / 1e6, BR.absolute_cost(sys, ref) / 1e6)
        @test abs(mu - ex) < 4se + 300
    end

    @testset "nodal balance and voltage law of a grid, from the physical quantities" begin
        N, T = 16, 4; sys = BR.meshed(N, T; every=5); G = BR.grid_data(N); load = BR.grid_load(G, T); ref = BR.references(sys)
        pl = BR.Plan(sys.P; order=sys.order); C = BR.Chain(pl, ref.starts[1]; k=8, ntask=1); for _ in 1:200; BR.step!(C, 1); end
        x = BR.coordinates(C); v(k) = [BR.value(a, x) for a in sys.q[k]]
        f = reshape(v(:flow), :, T); lf = reshape(v(:linkflow), :, T); own = reshape(v(:own), N, T); d = reshape(v(:dump), N, T); bad = 0.0
        for t in 1:T
            r = own[:, t] .- d[:, t] .- load[:, t]
            for (l, (a, c)) in enumerate(G.lines); r[a] -= f[l, t]; r[c] += f[l, t]; end
            for (l, (a, c)) in enumerate(G.links); r[a] -= lf[l, t]; r[c] += lf[l, t]; end
            cyc = [(a, c) for (a, c) in G.lines]; at = Dict(e => l for (l, e) in enumerate(cyc))      # sum of f / b around every face
            for (a, c) in G.lines
                c == a + 1 && haskey(at, (a, a + G.L)) || continue
                g(e) = f[at[e], t] / G.b[at[e]]
                bad = max(bad, abs(g((a, c)) + g((c, c + G.L)) - g((a + G.L, c + G.L)) - g((a, a + G.L))))
            end
            bad = max(bad, maximum(abs, r) / 1e4)
        end
        @test bad < 1e-10
    end

    @testset "blocks of directions and split factorisation" begin
        sys = BR.meshed(36, 24; every=4); pl = BR.Plan(BR.weigh(sys, "zero"); order=sys.order); x = BR.references(sys).starts[1]
        C = BR.Chain(pl, x; k=2, ntask=4); C1 = BR.Chain(pl, x; k=2, ntask=1); for c in (C, C1); c.round = 1; BR.draw_r!(c); BR.factor!(c); end
        @test C.Lx == C1.Lx && !isempty(C.subtrees) && isempty(C1.subtrees)
        W, V = C.work[1], C.work[2]; worst = 0.0; n = length(C.x)
        for lev in pl.S.levels, j in lev                    # in the order of a pass: a block overwrites only what has been used
            BR.fetch!(C, W, j); BR.direction!(V.w, 0, V.d, 0, pl, C.Lx, j); a = 1:j-pl.S.first[j]+1; b = 1:pl.lb[j]-pl.la[j]+1
            worst = max(worst, maximum(abs, W.w[a] .- V.w[a]) / maximum(abs, V.w[a]), maximum(abs, W.d[b] .- V.d[b]) / maximum(abs, V.d[b]))
        end
        @printf("   %d of %d directions in blocks, largest relative difference %.1e\n", count(>(0), C.head), n, worst); @test worst < 1e-9 && count(>(0), C.head) > 100
    end

    @testset "stage C system, pairs in time: directions, exact draw, invariance (b = 0)" begin
        d = small_problem(); R = BR.real_system(d); sys = R.sys; pl = BR.Plan(BR.weigh(sys, "zero"); order=sys.order); P = pl.P; PM = BR.PairMoves(pl, sys.lines)
        x0 = BR.from_device(R, d.states[1], 1; inner=0.05); @test minimum(BR.slacks(P, x0)) > 0
        C = BR.Chain(pl, x0; k=2, seed=3, ntask=1, shifts=BR.level_shifts(sys)); for _ in 1:20; BR.step!(C, 1); end
        rng = Xoshiro(5); n = BR.ncoord(P); at = [(g, i) for g in eachindex(PM.groups) for i in eachindex(PM.groups[g])]; dev = 0.0; ks = 0.0; hold = 0.0
        for (g, i) in at, rep in 1:4
            S = PM.groups[g][i]; e = pl.S.perm[S.lev[1]]; o = sys.lines[findfirst(s -> s.lev[1] == e, sys.lines)]; cost = PM.cost[PM.slot[g]+i-1]
            pick = BR.draw_pair(rng, S); w = BR.pair_direction(n, o, pick...); x = BR.coordinates(C); u = copy(C.u); y = copy(C.x)
            D = P.A * w; U = BR.slacks(P, x); z = P.beta * dot(P.c, w); lo = maximum(-U[a] / D[a] for a in eachindex(D) if D[a] > 1e-12); hi = minimum(-U[a] / D[a] for a in eachindex(D) if D[a] < -1e-12)
            cdf(t) = abs(z * (hi - lo)) < 1e-9 ? (t - lo) / (hi - lo) : expm1(-z * (t - lo)) / expm1(-z * (hi - lo))
            ts = map(1:3000) do _; C.u .= u; C.x .= y; h = BR.pair!(C, S, cost, pick..., rng); dev = max(dev, maximum(abs, BR.coordinates(C) .- x .- h .* w)); h; end
            hold = max(hold, maximum(abs, BR.slacks(P, BR.coordinates(C))[pl.lperm] .- C.u))
            q = sort(cdf.(ts)); ks = max(ks, maximum(abs, q .- ((1:3000) .- 0.5) ./ 3000) * sqrt(3000))
        end
        @printf("   %d stores, %d directions: moves off the direction %.1e, distances off %.1e MW, largest KS statistic x sqrt(n) %.2f\n", length(at), 4length(at), dev, hold, ks)
        @test dev < 1e-7 && hold < 1e-7 && ks < 2.2            # KS: 2.2 is exceeded with probability 1e-4 per direction
        y = R.Q * BR.coordinates(C) .+ R.q0; res = 0.0; B = R.block; N, T = d.N, d.T       # the balance from the physical quantities
        q(k, m) = reshape(y[B[k]], m, T); ns = length(R.stores); bal = q(:shed, N) .- q(:dump, N) .- permutedims(d.dnet[1, :, :])
        for t in 1:T
            for (i, g) in enumerate(R.units); bal[d.unode[g], t] += q(:unit, length(R.units))[i, t]; end
            for (i, s) in enumerate(R.stores); bal[d.snode[s], t] += q(:release, ns)[i, t] - q(:charge, ns)[i, t]
                res = max(res, abs(q(:level, ns)[i, mod1(t + 1, T)] - q(:level, ns)[i, t] - d.ks[s] * d.qt[s] - d.etain[s] * q(:charge, ns)[i, t] + q(:release, ns)[i, t] / d.etaout[s])); end
            for e in eachindex(d.b); f = q(:flow, length(d.b))[e, t]; bal[d.bus0[e], t] -= f; bal[d.bus1[e], t] += f; end
            for e in eachindex(d.kcap); f = q(:linkflow, length(d.kcap))[e, t]; bal[d.lbus0[e], t] -= f; bal[d.lbus1[e], t] += f; end
        end
        @test maximum(abs, bal) < 1e-7 && res < 1e-7
        # invariance: the same means with and without the pairs, on this system; and the exact mean cost of B2
        function means(sys, pl, R, x0s, on, n)
            PM = BR.PairMoves(pl, sys.lines); X = [begin C = BR.Chain(pl, x0; k=2, seed=40i + on, ntask=1, shifts=BR.level_shifts(sys)); Z = zeros(length(R), n)
                for t in 1:n; on && BR.pairs!(C, PM); BR.step!(C, 1); x = BR.coordinates(C); for (j, a) in enumerate(R); Z[j, t] = a(x); end; end; Z end for (i, x0) in enumerate(x0s)]
            BR.judge(string.(1:length(R)), X; burn=500)
        end
        fs = vcat([(x -> dot(P.c, x) / 1e6)], [(x -> BR.value(a, x)) for (_, a) in sys.obs]); a, b = (means(sys, pl, fs, [x0, x0], on, 12000) for on in (false, true)); err(j) = j.sd * sqrt(max(j.τ, 1) / 23000)
        zs = [(p.mean - q.mean) / sqrt(err(p)^2 + err(q)^2) for (p, q) in zip(a, b) if p.sd > 1e-9]
        @printf("   means with and without pairs, %d observables: largest |z| %.1f; tau slowest %.0f without, %.0f with\n", length(zs), maximum(abs, zs), maximum(j.τ for j in a), maximum(j.τ for j in b)); @test maximum(abs, zs) < 4.5
        s8 = BR.one_store(8); p8 = BR.Plan(BR.weigh(s8, "zero"); order=s8.order); r8 = BR.references(s8); j = means(s8, p8, [x -> dot(p8.P.c, x) - dot(p8.P.c, r8.xstar)], r8.starts, true, 30000)[1]
        ex = BR.exact_cost_store(8; beta=p8.P.beta, M=800, nc=750) - BR.absolute_cost(s8, r8); se = j.sd * sqrt(max(j.τ, 1) / 59000)
        @printf("   B2 T = 8 with pairs: excess cost %.0f +- %.0f EUR, exact %.0f\n", j.mean, se, ex); @test abs(j.mean - ex) < 4se + 300
    end

    @testset "local directions: steps, and one chain per store node" begin
        # against dense linear algebra; grids of 9 nodes x 4 steps, and the stage C form (several stores at a node, hydro without charge)
        d = small_problem(); Rd = BR.real_system(d); sysd = Rd.sys; b4 = BR.meshed(9, 4; every=4); worst = zeros(5)
        for (sys, x0) in ((b4, BR.references(b4).starts[1]), (sysd, BR.from_device(Rd, d.states[1], 1; inner=0.05))), reach in (99, 1, 0, 50)
            P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P; reach); C = BR.Chain(lp, x0; k=4, seed=3, ntask=2, shifts=BR.level_shifts(sys)); for _ in 1:5; BR.step!(C, 1); end
            u = BR.distances(C); worst[1] = max(worst[1], maximum(abs, BR.slacks(P, BR.coordinates(C)) .- u)); L = C.loc
            C.round += 1; C.pass = 1; BR.draw_r!(C); Ap = Matrix(P.A[lp.pl.lperm, lp.pl.S.perm]); H = Diagonal(C.r .^ 2 ./ 4); M = Ap' * H * Ap; dg = Diagonal(1 ./ sqrt.(diag(M))); n = size(M, 1); T, nx = lp.T, lp.nx
            conj_(W) = (B = sqrt(H) * Ap * W; maximum(abs, B' * B - I))
            for t in 1:T                                       # a step: conjugate, complete, equal to the inverse of the dense block
                D = L.steps[t]; B = L.pool[1]; D.Mx = B.Mx; D.rows = B.rows; BR.factor!(D); I_ = (t-1)*nx+1:t*nx; W = zeros(n, nx)
                for j in 1:nx; f = lp.step.S.first[j]; BR.direction!(view(W, (t-1)*nx+f:(t-1)*nx+j, j), 0, zeros(lp.mx), 0, lp.step, D.Lx, j); end
                worst[2] = max(worst[2], conj_(W)); V = inv(cholesky(Symmetric(dg[I_, I_] * M[I_, I_] * dg[I_, I_]))); worst[3] = max(worst[3], maximum(abs, inv(dg[I_, I_]) * (W*W')[I_, I_] * inv(dg[I_, I_]) - V) / maximum(abs, V))
            end
            for G in lp.groups
                BR.prepare!(C, L, G)
                for (i, v) in enumerate(G.nodes)               # a chain: conjugate, no component against its followers, Schur complement of the dense matrix
                    ids = [BR.level_at(lp, G.stores[v.o+q], t) for t in 1:T for q in 1:v.tree.b]; F = [(t - 1) * nx + a for t in 1:T for a in G.F]; W = reduce(hcat, [BR.chain_direction(C, L, G, i, j) for j in eachindex(v.tree.t)])
                    worst[2] = max(worst[2], conj_(W)); all(W[setdiff(1:n, vcat(ids, F)), :] .== 0) || (@test false)
                    g = sqrt(H) * Ap; Q = qr(g[:, F] * dg[F, F]); K = g[:, ids]; K -= Matrix(Q.Q) * (Matrix(Q.Q)' * K); Sc = K' * K; s = Diagonal(1 ./ sqrt.(diag(Sc)))
                    Wl = W[ids, :]; worst[4] = max(worst[4], maximum(abs, s * (inv(Wl)' * inv(Wl) - Sc) * s)); worst[5] = max(worst[5], maximum(abs, sqrt.(H) * Ap[:, F] * dg[F, F] |> B -> B' * (sqrt(H) * Ap * W)))
                end
            end
            if reach == 50                                     # a ball that holds every node is the whole step
                lq = BR.LocalPlan(sys, P); C2 = BR.Chain(lq, x0; k=4, seed=3, ntask=2); C2.r .= C.r; for (t, D) in enumerate(C2.loc.steps); D.Mx = C2.loc.pool[1].Mx; D.rows = C2.loc.pool[1].rows; BR.factor!(D); end
                all_(C, lp) = Dict((v.node, j) => (BR.prepare!(C, C.loc, G); BR.chain_direction(C, C.loc, G, i, j)) for G in lp.groups for (i, v) in enumerate(G.nodes) for j in eachindex(v.tree.t))
                a, b = all_(C, lp), all_(C2, lq); @test keys(a) == keys(b) && all(isapprox(a[k], b[k]; rtol=1e-7) for k in keys(a))
            end
        end
        @printf("   distances off %.1e MW; conjugate to %.1e; steps against the dense inverse %.1e; chains against the dense Schur complement %.1e, against their followers %.1e\n", worst...)
        @test worst[1] < 1e-7 && all(<(1e-6), worst[2:5])
        # the same means as with the full tree
        for (sys, x0s, reach, n) in ((b4, BR.references(b4).starts, 99, 12000), (b4, BR.references(b4).starts, 0, 12000), (sysd, fill(BR.from_device(Rd, d.states[1], 1; inner=0.05), 2), 99, 12000), (sysd, fill(BR.from_device(Rd, d.states[1], 1; inner=0.05), 2), 1, 12000))
            P = BR.weigh(sys, "zero"); fs = vcat([(x -> dot(P.c, x) / 1e6)], [(x -> BR.value(a, x)) for (_, a) in sys.obs]); sh = BR.level_shifts(sys)
            J = map((BR.Plan(P; order=sys.order), BR.LocalPlan(sys, P; reach))) do p
                pl = p isa BR.Plan ? p : p.pl; PM = BR.PairMoves(pl, sys.lines)
                X = [begin C = BR.Chain(p, x0; k=4, seed=40i + (p isa BR.Plan), ntask=1, shifts=sh); Z = zeros(length(fs), n)
                    for t in 1:n; BR.pairs!(C, PM); BR.step!(C, 1); x = BR.coordinates(C); for (j, f) in enumerate(fs); Z[j, t] = f(x); end; end; Z end for (i, x0) in enumerate(x0s)]
                BR.judge(string.(1:length(fs)), X; burn=500)
            end
            err(j) = j.sd * sqrt(max(j.τ, 1) / 23000); zs = [(p.mean - q.mean) / sqrt(err(p)^2 + err(q)^2) for (p, q) in zip(J...) if p.sd > 1e-9]
            @printf("   %-10s reach %2d: cost %.4f +- %.4f, full tree %.4f +- %.4f MEUR; %d observables, largest |z| %.1f; tau slowest %.0f, full tree %.0f\n", sys.name, reach, J[2][1].mean, err(J[2][1]), J[1][1].mean, err(J[1][1]), length(zs), maximum(abs, zs), maximum(j.τ for j in J[2]), maximum(j.τ for j in J[1]))
            @test maximum(abs, zs) < 4.5
        end
        sys = BR.meshed(36, 16; every=4); x0 = BR.references(sys).starts[1]; P = BR.weigh(sys, "zero")
        for reach in (99, 2)
            lp = BR.LocalPlan(sys, P; reach); run(nt) = (C = BR.Chain(lp, x0; k=4, seed=5, ntask=nt); for _ in 1:6; BR.step!(C, 1); end; BR.coordinates(C)); a = run(1); @test a == run(3) && a == run(4)
        end
    end

    @testset "threads" begin
        sys = BR.meshed(36, 6; every=6); x0 = BR.references(sys).starts[1]; pl = BR.Plan(BR.weigh(sys, "level"); order=sys.order)
        run(nt, store, rounds) = (C = BR.Chain(pl, x0; k=4 .* pl.P.b, seed=5, store, ntask=nt); for _ in 1:rounds; BR.step!(C, 1); end; BR.coordinates(C))
        @test run(1, false, 12) == run(3, false, 12) == run(4, false, 12) && run(1, true, 12) == run(3, true, 12)
        @test isapprox(run(1, false, 1), run(1, true, 1); rtol=1e-9)      # directions in blocks against one by one: other round-off, which grows with the rounds
    end
end
