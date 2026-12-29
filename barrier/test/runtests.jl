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

"The same with free capacities, in the form of extract_capacity.jl: gas, battery, hydrogen, and renewables at every node"
function small_free()
    d = small_problem(); rng = Xoshiro(4); T = d.T; gen(c, n, hi, cost, unit) = (; carrier=c, node=n, lo=0.0, hi, cost=cost * T / 365, mc=unit > 0 ? d.mc[unit] : 0.02, avail=unit > 0 ? ones(T) : rand(rng, T), unit, k=0.0)
    gens = [gen("gas", 1, 1500.0, 43900.0, 1), gen("gas", 2, 1200.0, 43900.0, 2), gen("onwind", 1, 900.0, 103700.0, 0), gen("solar", 2, 2500.0, 41000.0, 0), gen("onwind", 3, 1100.0, 103700.0, 0)]
    stores = [(; carrier=d.scar[q], node=d.snode[q], lo=0.0, hi=1000.0, cost=c * T / 365, store=q, k=0.0) for (q, c) in ((3, 60000.0), (4, 230000.0))]
    return merge(d, (; free=(; gens, stores, load=permutedims(d.dnet[1, :, :]))))
end

"One node with a gas unit and stores that charge, in the form of extract_c.jl. Limits and inflow fit the grid of `exact_net` for M = 18, 54, 90, ..."
function tiny_problem(load, ks, E, etain, etaout, inflow; c_dump, smc)
    T, ns = length(load), length(ks)
    return (; N=1, T, C=1, dt=24.0, beta=4e-5, c_shed=3000.0, c_dump, bus0=Int[], bus1=Int[], lbus0=Int[], lbus1=Int[], b=Float64[], lim=Float64[], kcap=Float64[], mc=[120.5], unode=[1], ucar=["gas"], Acap=[100.0],
        snode=ones(Int, ns), scar=["PHS", "H2"][1:ns], ks, h=24 .* E ./ ks, etain, etaout, qt=inflow ./ ks, smc=fill(smc, ns), cren=[0.0], dnet=reshape(load, 1, T, 1), phi=[1.0], cuts=Tuple{Vector{Int},Vector{Int}}[], hcols=String[],
        states=[(; label="", theta=zeros(1, T, 1), omega=fill(0.5, 1, T, 1), u=zeros(1, T, 0), e=fill(0.5, 1, T, ns), history=zeros(1, 0))])
end
"Exact means of the form without burning: the steps are coupled by the levels alone, a cyclic transfer matrix on M points per store (midpoint rule); gas and shed in closed form."
function exact_net(d, M)
    T, ns = d.T, length(d.ks); E = d.ks .* d.h ./ d.dt; pts = vec(collect(Iterators.product((E[q] / M .* ((1:M) .- 0.5) for q in 1:ns)...))); n = length(pts)
    price = (gas=d.mc[1], shed=d.c_shed, dump=d.c_dump); dl(i, j, q) = pts[j][q] - pts[i][q] - d.ks[q] * d.qt[q]
    function K(t, beta)
        A = zeros(n, n)
        Threads.@threads :static for j in 1:n
            for i in 1:n
                x = d.dnet[1, t, 1]; c = 0.0; ok = true
                for q in 1:ns; z = dl(i, j, q); y = z > 0 ? z / d.etain[q] : z * d.etaout[q]; ok &= abs(y) < d.ks[q]; x += y; c += d.smc[q] * abs(y); end
                A[i, j] = ok ? exp(BR.log_step(x, d.Acap[1], beta, price) - beta * d.dt * c) : 0.0
            end
        end
        return A
    end
    logz(beta) = (Z = K(1, beta); for t in 2:T; Z = Z * K(t, beta); end; log(tr(Z)))
    b = d.beta; out = Dict{String,Float64}("cost" => -(logz(b * 1.001) - logz(b * 0.999)) / (0.002b))
    Ks = [K(t, b) for t in 1:T]
    for t in 1:T
        R = Ks[mod1(t + 1, T)]; for s in t+2:t+T-1; R = R * Ks[mod1(s, T)]; end; W = Ks[t] .* R'; W ./= sum(W)
        for q in 1:ns
            out["e$q$t"] = sum(W[i, j] * pts[i][q] for i in 1:n, j in 1:n); out["ee$q$t"] = sum(W[i, j] * pts[i][q]^2 for i in 1:n, j in 1:n)
            out["d$q$t"] = sum(W[i, j] * abs(dl(i, j, q)) for i in 1:n, j in 1:n); out["up$q$t"] = sum(W[i, j] * (z = dl(i, j, q); abs(z) < 1e-9 ? 0.5 : z > 0 ? 1.0 : 0.0) for i in 1:n, j in 1:n)
        end
        ns == 2 && (out["dd$t"] = sum(W[i, j] * dl(i, j, 1) * dl(i, j, 2) for i in 1:n, j in 1:n))
    end
    return out
end

include(joinpath(@__DIR__, "..", "scripts", "extract_series.jl"))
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
            P = BR.weigh(sys, setting); pl = BR.Plan(P; order=sys.order); x0 = ref.starts[1]; w = Vector(BR.level_shifts(sys)[1]); sf, ss = BR.Shift(pl, w), BR.Shifts(pl, BR.level_shifts(sys))[1]; @test all(getfield(sf, q) ≈ getfield(ss, q) for q in fieldnames(BR.Shift))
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
        rnd = BR.RandomReach([0, 1, 99], 1.0)
        for (sys, x0) in ((b4, BR.references(b4).starts[1]), (sysd, BR.from_device(Rd, d.states[1], 1; inner=0.05))), reach in (99, 1, 0, 50, rnd)
            P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P; reach); C = BR.Chain(lp, x0; k=4, seed=3, ntask=2, shifts=BR.level_shifts(sys)); for _ in 1:5; BR.step!(C, 1); end
            u = BR.distances(C); worst[1] = max(worst[1], maximum(abs, BR.slacks(P, BR.coordinates(C)) .- u)); L = C.loc
            C.round += 1; C.pass = 1; BR.draw_r!(C); Ap = Matrix(P.A[lp.pl.lperm, lp.pl.S.perm]); H = Diagonal(C.r .^ 2 ./ 4); M = Ap' * H * Ap; dg = Diagonal(1 ./ sqrt.(diag(M))); n = size(M, 1); T, nx = lp.T, lp.nx
            conj_(W) = (B = sqrt(H) * Ap * W; maximum(abs, B' * B - I))
            for t in 1:T                                       # a step: conjugate, complete, equal to the inverse of the dense block
                D = L.steps[t]; B = L.pool[1]; D.Mx = B.Mx; D.rows = B.rows; BR.factor!(D); I_ = (t-1)*nx+1:t*nx; W = zeros(n, nx)
                for j in 1:nx; f = lp.step.S.first[j]; BR.direction!(view(W, (t-1)*nx+f:(t-1)*nx+j, j), 0, zeros(lp.mx), 0, lp.step, D.Lx, j); end
                worst[2] = max(worst[2], conj_(W)); V = inv(cholesky(Symmetric(dg[I_, I_] * M[I_, I_] * dg[I_, I_]))); worst[3] = max(worst[3], maximum(abs, inv(dg[I_, I_]) * (W*W')[I_, I_] * inv(dg[I_, I_]) - V) / maximum(abs, V))
            end
            for G in (lp.random === nothing ? lp.groups : vcat(lp.groups, BR.pass_groups(C, lp)))      # random reach: every node at every class, and the groups of a pass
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
        # random reach: the classes and groups of a pass depend on seed, round, pass and node, not on the state or the threads
        lp = BR.LocalPlan(b4, BR.weigh(b4, "zero"); reach=rnd); Rc = lp.random; @test length(Rc.reach) > 1 && sum(Rc.prob) ≈ 1
        xs = BR.references(b4).starts; a, b = BR.Chain(lp, xs[1]; k=4, seed=3, ntask=1), BR.Chain(lp, xs[2]; k=4, seed=3, ntask=3); count_ = zeros(Int, length(Rc.reach)); seen = Set()
        groups(C) = [(G.full, G.stores) for G in BR.pass_groups(C, lp)]
        for r in 1:400
            a.round = b.round = r; a.pass = b.pass = 1; c = BR.draw_classes(3, r, 1, Rc); for i in c; count_[i] += 1; end; push!(seen, c)
            @test groups(a) == groups(b) && sort(reduce(vcat, last.(groups(a)))) == 1:length(b4.stores)
        end
        @test length(seen) > 1 && all(abs.(count_ ./ sum(count_) .- Rc.prob) .< 5 .* sqrt.(Rc.prob ./ sum(count_)))
        # the same means as with the full tree
        for (sys, x0s, reach, n) in ((b4, BR.references(b4).starts, 99, 12000), (b4, BR.references(b4).starts, 0, 12000), (sysd, fill(BR.from_device(Rd, d.states[1], 1; inner=0.05), 2), 99, 12000), (sysd, fill(BR.from_device(Rd, d.states[1], 1; inner=0.05), 2), 1, 12000),
                                (b4, BR.references(b4).starts, rnd, 12000), (sysd, fill(BR.from_device(Rd, d.states[1], 1; inner=0.05), 2), rnd, 12000))
            P = BR.weigh(sys, "zero"); fs = vcat([(x -> dot(P.c, x) / 1e6)], [(x -> BR.value(a, x)) for (_, a) in sys.obs]); sh = BR.level_shifts(sys)
            J = map((BR.Plan(P; order=sys.order), BR.LocalPlan(sys, P; reach))) do p
                pl = p isa BR.Plan ? p : p.pl; PM = BR.PairMoves(pl, sys.lines)
                X = [begin C = BR.Chain(p, x0; k=4, seed=40i + (p isa BR.Plan), ntask=1, shifts=sh); Z = zeros(length(fs), n)
                    for t in 1:n; BR.pairs!(C, PM); BR.step!(C, 1); x = BR.coordinates(C); for (j, f) in enumerate(fs); Z[j, t] = f(x); end; end; Z end for (i, x0) in enumerate(x0s)]
                BR.judge(string.(1:length(fs)), X; burn=500)
            end
            err(j) = j.sd * sqrt(max(j.τ, 1) / 23000); zs = [(p.mean - q.mean) / sqrt(err(p)^2 + err(q)^2) for (p, q) in zip(J...) if p.sd > 1e-9]
            @printf("   %-10s reach %2s: cost %.4f +- %.4f, full tree %.4f +- %.4f MEUR; %d observables, largest |z| %.1f; tau slowest %.0f, full tree %.0f\n", sys.name, reach, J[2][1].mean, err(J[2][1]), J[1][1].mean, err(J[1][1]), length(zs), maximum(abs, zs), maximum(j.τ for j in J[2]), maximum(j.τ for j in J[1]))
            @test maximum(abs, zs) < 4.5
        end
        sys = BR.meshed(36, 16; every=4); x0 = BR.references(sys).starts[1]; P = BR.weigh(sys, "zero")
        for reach in (99, 2, BR.RandomReach([1, 2, 99], 0.5))
            lp = BR.LocalPlan(sys, P; reach); run(nt) = (C = BR.Chain(lp, x0; k=4, seed=5, ntask=nt); for _ in 1:6; BR.step!(C, 1); end; BR.coordinates(C)); a = run(1); @test a == run(3) && a == run(4)
        end
    end

    @testset "stores that cannot charge and release at once: limits, cost, tests of acceptance" begin
        d = small_problem(); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); x0 = BR.from_device(R, d.states[1], 1; inner=0.05); @test minimum(BR.slacks(P, x0)) > 0
        Rb = BR.real_system(d); a, b = (BR.extras(r, BR.from_device(r, d.states[1], 1)) for r in (R, Rb)); @test all(isapprox.(a, b; rtol=1e-9, atol=1e-9))      # one state in both forms
        full(x) = P.beta * BR.extras(R, x)[4]             # beta x cost by the physical quantities, against the linear part and the kinks
        parts(x) = P.beta * dot(P.c, x) + P.beta * sum(S.kink * abs(BR.netto(x, S, t)) for S in sys.lines for t in 1:d.T)
        low(x) = (y = BR.physical(R, x); u = BR.slacks(P, x); du = reshape(y[R.block[:dump]], d.N, d.T);
            maximum(abs(minimum(u[a] for a in S.lim[9:end, t]) - du[S.node, t]) for S in sys.lines for t in 1:d.T))      # dump = the smallest of its limits
        worst = zeros(5); lp = nothing
        for reach in (99, BR.RandomReach([0, 1, 99], 1.0), 1)
            lp = BR.LocalPlan(sys, P; reach); C = BR.Chain(lp, x0; k=4, seed=3, ntask=2, shifts=BR.level_shifts(sys)); L = C.loc; PM = BR.PairMoves(lp.pl, sys.lines)
            for _ in 1:20
                BR.pairs!(C, PM); BR.step!(C, 1); x = BR.coordinates(C); worst[1] = max(worst[1], maximum(abs, BR.slacks(P, x) .- BR.distances(C)))
                worst[2] = max(worst[2], abs(full(x) - full(x0) - parts(x) + parts(x0))); worst[3] = max(worst[3], low(x))
            end
            @test sum(BR.chain_tests(C)[2, :]) == 20 * 4 * d.T && sum(PM.tests[2, :, :]) == 20 * 3 * d.T      # nodes 1 and 2 have two stores each, three of the four charge; node 3 has hydro alone
            C.round += 1; C.pass = 1; BR.draw_r!(C)            # every direction of a chain: the change that was tested = the difference of the sums
            for G in BR.pass_groups(C, lp)
                BR.prepare!(C, L, G); moved = 0
                for (i, v) in enumerate(G.nodes), j in reverse(eachindex(v.tree.t))
                    f = BR.kink_total(C, L); h, dl = BR.chain_move!(C, L, G, v, L.cL[i], j, 1, 1); h == 0 || (moved += 1; worst[4] = max(worst[4], abs(BR.kink_total(C, L) - f - dl)))
                end
                @test moved > 0; for t in 1:d.T; BR.follow!(C, L, G, t); end
            end
            worst[1] = max(worst[1], maximum(abs, BR.slacks(P, BR.coordinates(C)) .- BR.distances(C)))
            rng = Xoshiro(7); n = length(x0); f(x) = parts(x) - P.beta * dot(P.c, x)
            for (g, S_) in enumerate(PM.groups), S in S_, _ in 1:50
                o = sys.lines[findfirst(s -> s.lev[1] == lp.pl.S.perm[S.lev[1]], sys.lines)]; pick = BR.draw_pair(rng, S); x = BR.coordinates(C); w = BR.pair_direction(n, o, pick...)
                h, dl = BR.pair_net!(C, S, zeros(3, d.T), pick..., rng, view(PM.tests, :, :, g)); y = BR.coordinates(C); worst[5] = max(worst[5], maximum(abs, y .- x .- h .* w), h == 0 ? 0.0 : abs(f(x) - f(y) - dl))
                u = BR.slacks(P, y); worst[1] = max(worst[1], maximum(abs, u .- BR.distances(C)))
            end
        end
        @printf("   distances off %.1e MW; cost against linear part and kinks %.1e (beta x EUR); dump against its limits %.1e MW; tested change against the sums: directions %.1e, pairs %.1e\n", worst...); @test all(<(1e-7), worst)
        run(nt) = (C = BR.Chain(lp, x0; k=4, seed=5, ntask=nt); PM = BR.PairMoves(lp.pl, sys.lines); for _ in 1:10; BR.pairs!(C, PM); BR.step!(C, 2); end; (BR.coordinates(C), BR.chain_tests(C), PM.tests)); a = run(1); @test a == run(3) && a == run(4)
    end

    @testset "stores that cannot charge and release at once: exact means" begin
        one_(load, c_dump, smc, inflow) = tiny_problem(load, [27.0], [72.0], [2 / 3], [0.5], [inflow]; c_dump, smc)
        two = tiny_problem([5.0, 40.0, -15.0], [27.0, 24.0], [72.0, 80.0], [2 / 3, 5 / 6], [0.5, 0.4], [0.0, 0.0]; c_dump=300.0, smc=0.01)
        for (nm, d, M) in (("one store, dump dear", one_([60.0, 70.0, 5.0, 65.0], 300.0, 0.01, 4.0), 486), ("one store, use dear", one_([20.0, 25.0, 5.0, 40.0], 5.0, 150.0, 4.0), 486), ("one store, 3 steps", one_([10.0, 30.0, -8.0], 300.0, 0.01, 0.0), 486), ("two stores", two, 54))
            R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); x0 = BR.from_device(R, d.states[1], 1; inner=0.05); T, ns = d.T, length(d.ks)
            ex, coarse = exact_net(d, M), exact_net(d, M ÷ 3); ks = sort!(collect(keys(ex))); for k in ks; ex[k] += (ex[k] - coarse[k]) / 8; end      # the error of the rule goes as 1/M^2
            val(x) = (o = Dict{String,Float64}("cost" => BR.extras(R, x)[4]); for (q, S) in enumerate(sys.lines), t in 1:T; e = x[S.lev[t]]; z = BR.netto(x, S, t); o["e$q$t"] = e; o["ee$q$t"] = e^2; o["d$q$t"] = abs(z); o["up$q$t"] = z > 0; end;
                ns == 2 && for t in 1:T; o["dd$t"] = BR.netto(x, sys.lines[1], t) * BR.netto(x, sys.lines[2], t); end; [o[k] for k in ks])
            for (pairs, np) in ((true, 1), (false, 2), (false, 1))
                PM = BR.PairMoves(lp.pl, sys.lines); n = 11000; a = zeros(Int, 2, BR.NBIN); X = zeros(length(ks), 0)
                for seed in 1:4                                # four chains, the first 1000 rounds of each left out
                    C = BR.Chain(lp, x0; k=4, seed, ntask=1, shifts=BR.level_shifts(sys)); Y = zeros(length(ks), n)
                    for i in 1:n; pairs && BR.pairs!(C, PM); BR.step!(C, np); for _ in 2:np; BR.step!(C, np); end; Y[:, i] .= val(BR.coordinates(C)); end
                    X = hcat(X, Y[:, 1001:end]); a .+= BR.chain_tests(C)
                end
                z = [((mu, se) = mean_se(@view X[j, :]); (mu - ex[k]) / (se + abs(ex[k] - coarse[k]) / 20 + 1e-12)) for (j, k) in enumerate(ks)]
                b = sum(PM.tests; dims=3); @printf("   %-22s kink x width %+.1f, pairs %d passes %d: %d means, largest |z| %.1f (%s); accepted: directions %.2f, pairs %.2f\n", nm, lp.kink[1] * d.ks[1] * d.etain[1], pairs, np,
                    length(ks), maximum(abs, z), ks[argmax(abs.(z))], sum(a[1, :]) / sum(a[2, :]), sum(b[1, :]) / sum(b[2, :]))
                @test maximum(abs, z) < 4.5
            end
        end
    end

    @testset "rounds with a Gaussian second step: tables, solves, one pressed limit, mean cost of a store" begin
        for k in (8, 20, 30)                               # the law of t: score and back, quantiles against the integral of g
            S = BR.Scores(k); zs = -8:0.01:8; @test maximum(abs(BR.to_score(S, BR.from_score(S, z)) - z) for z in zs) < 1e-6
            g(t) = exp(-k * (1 - t)^2 / 2) * -expm1(-2k * t) / t; h = 1e-5; ts = h/2:h:6; c = cumsum(g.(ts)) .* h; c ./= c[end]
            for z in (-3.0, -1.0, 0.0, 1.0, 3.0); p = (1 + BR.erf(z / sqrt(2))) / 2; @test abs(c[searchsortedfirst(ts, BR.from_score(S, z))] - p) < 1e-4; end
        end
        d = merge(small_problem(), (; c_dump=300.0)); worst = zeros(5); seen = 0; nw = 0      # a dear dump: large kinks
        for (burn, walls, thin) in ((true, true, 0), (false, true, 0), (false, false, 0), (true, true, 2), (false, true, 2))                          # one round against dense linear algebra; the kinks against their sum
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys); x0 = BR.from_device(R, d.states[1], 1; inner=0.05); n = length(x0)
            C = BR.Chain(pl, x0; k=20, seed=3, ntask=2, shifts=sh); for _ in 1:200; BR.step!(C, 1); end      # near equilibrium first: from a far state the draw is refused
            G = BR.Gauss(C; alpha=0.7, lines=reduce(vcat, PM.groups), walls, always=true, thin); kink(x) = sum(S.kink * abs(BR.netto(x, S, t)) for S in sys.lines for t in 1:d.T)
            for _ in 1:30
                BR.pairs!(C, PM); x = copy(C.x); BR.step!(G)
                worst[5] = max(worst[5], maximum(abs, BR.slacks(P, BR.coordinates(C)) .- BR.distances(C))); G.last.lost == 0 && isfinite(G.last.fix) && G.last.outside == 0 && (seen += 1; worst[4] = max(worst[4], abs(G.last.fix)))
            end
            C.round += 1; BR.refresh!(C); BR.auxiliaries!(G); lost = BR.factor!(C, Mx -> BR.add_walls!(Mx, G.W, 20)); @test lost == 0; W = G.W; on = findall(!=(0.0), W.h); nw += length(on); Q = vcat(C.q, fill(20.0, length(on))); thin > 0 && @test 0 < count(==(0.0), C.r) == count(!, G.thin.on)
            Ap = Matrix(P.A[pl.lperm, pl.S.perm]); for q in on; r = zeros(1, n); r[W.j[q]] = 1; r[W.i[q]] = -1; Ap = vcat(Ap, sign(W.h[q]) .* r); end
            r = vcat(C.r, abs.(W.h[on])); u = vcat(C.u, 20 .* W.t[on] ./ abs.(W.h[on])); M = Ap' * Diagonal(r .^ 2 ./ Q) * Ap; s = Diagonal(1 ./ sqrt.(diag(M))); xc = copy(C.x); t = copy(G.t); a = pl.S.perm
            V = reduce(hcat, [BR.backward!(collect(1.0I[1:n, j]), C) for j in 1:n]); worst[1] = max(worst[1], maximum(abs, s * (inv(V)' * inv(V) - M) * s))        # the noise L^-T xi has covariance M^-1
            BR.draw!(G, 0); y = G.w .+ xc; B = big.(Ap); rb = big.(r); xh = Float64.(cholesky(Symmetric(B' * Diagonal(rb .^ 2 ./ Q) * B)) \ (B' * (rb .- rb .^ 2 ./ Q .* (big.(u) .- B * xc)) .- pl.bc))
            want = xh .- 0.7 .* (xc .- xh) .+ sqrt(1 - 0.49) .* (V * G.xi); e = sqrt.(max.(diag(V * V'), 0)); worst[2] = max(worst[2], maximum(abs.(y .- want) ./ e))      # y as the theory writes it, in its own standard deviations
            f(x) = (z = similar(x); z[a] .= x; -P.beta * kink(z)); worst[3] = max(worst[3], abs(walls ? G.last.kink : f(y) - f(xc) - G.last.kink))
        end
        @printf("   covariance of the noise against M^-1 %.1e; y against a dense solve in BigFloat %.1e sd; kinks %.1e; full ratio against w(y)/w(x), log %.1e; distances %.1e MW; %d draws inside, %d walls\n", worst..., seen, nw); @test all(worst .< (1e-6, 1e-4, 1e-6, 1e-4, 1e-6)) && seen > 0 && nw > 0      # 1e-4: M is near singular at equilibrium
        P1 = poly(reshape([1.0], 1, 1), [0.0], [1.0], 0.0)  # one pressed limit: exp(-u)
        for (k, al) in ((20, 0.0), (30, 0.85))
            G = BR.Gauss(BR.Chain(BR.Plan(P1), [1.0]; k, seed=5, ntask=1); alpha=al); X = [(BR.step!(G); G.C.x[1]) for _ in 1:400000]; (m1, s1), (m2, s2) = mean_se(X), mean_se(X .^ 2)
            @printf("   one pressed limit, k %d alpha %.2f: mean %.4f +- %.4f, second moment %.4f +- %.4f (exact 1, 2), accepted %.4f\n", k, al, m1, s1, m2, s2, G.accepted / G.done); @test abs(m1 - 1) < 4s1 && abs(m2 - 2) < 4s2
        end
        sys = BR.one_store(8); pl = BR.Plan(BR.weigh(sys, "zero"); order=sys.order); ref = BR.references(sys); PM = BR.PairMoves(pl, sys.lines); c = pl.P.c; ex = BR.exact_cost_store(8; beta=pl.P.beta, M=800, nc=750) - BR.absolute_cost(sys, ref)
        for (k, al) in ((20, 0.0), (12, 0.7))
            X = [begin C = BR.Chain(pl, x0; k, seed=60 + i, ntask=1, shifts=BR.level_shifts(sys)); for _ in 1:200; BR.pairs!(C, PM); BR.step!(C, 1); end; G = BR.Gauss(C; alpha=al); Z = zeros(1, 30000)
                for t in 1:30000; BR.pairs!(C, PM); BR.step!(G); Z[t] = dot(c, BR.coordinates(C)) - dot(c, ref.xstar); end; @printf("   accepted %.3f, pivots lost %d; ", G.accepted / G.done, C.lost); Z end for (i, x0) in enumerate(ref.starts)]
            j = BR.judge(["cost"], X; burn=1000)[1]; se = j.sd * sqrt(max(j.τ, 1) / 58000)
            @printf("\n   B2 T = 8, k %d alpha %.2f: excess cost %.0f +- %.0f EUR, exact %.0f, tau %.1f\n", k, al, j.mean, se, ex, j.τ); @test abs(j.mean - ex) < 4se + 300
        end
        for x0 in ref.starts                               # from a far start every exact draw is refused; the damped warm-up brings it in
            C = BR.Chain(pl, x0; k=20, seed=70, ntask=1, shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=0.7); for _ in 1:20; BR.step!(G); end; far = G.accepted; G.accepted = G.done = 0
            C = BR.Chain(pl, x0; k=20, seed=70, ntask=1, shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=0.7); q = 0; r = 0; while q < 5 && r < 300; q = BR.damped!(G).calm ? q + 1 : 0; r += 1; end
            hold = maximum(abs, BR.slacks(pl.P, BR.coordinates(C)) .- BR.distances(C)); for _ in 1:200; BR.step!(G); end
            @printf("   far start: %d of 20 exact draws accepted; damped warm-up %d rounds, then %.2f of 200 accepted\n", far, r, G.accepted / 200); @test r < 300 && hold < 1e-6 && G.accepted > 150
        end
        # the kink as walls: a store that cannot charge and release at once, exaggerated kinks, against the transfer matrix
        d = tiny_problem([60.0, 70.0, 5.0, 65.0], [27.0], [72.0], [2 / 3], [0.5], [4.0]; c_dump=300.0, smc=0.01); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); PM = BR.PairMoves(pl, sys.lines)
        ex, coarse = exact_net(d, 486), exact_net(d, 162); ks = sort!(collect(keys(ex))); for k in ks; ex[k] += (ex[k] - coarse[k]) / 8; end; S = only(sys.lines); w0 = BR.Chain(BR.LocalPlan(sys, P), BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=9, ntask=1); for _ in 1:200; BR.step!(w0, 1); end; x0 = BR.coordinates(w0)
        val(x) = (o = Dict{String,Float64}("cost" => BR.extras(R, x)[4]); for t in 1:d.T; e = x[S.lev[t]]; z = BR.netto(x, S, t); o["e1$t"] = e; o["ee1$t"] = e^2; o["d1$t"] = abs(z); o["up1$t"] = z > 0; end; [o[k] for k in ks])
        for (walls, al, thin) in ((true, 0.0, 0), (true, 0.7, 0), (false, 0.7, 0), (true, 0.7, 2))
            X = zeros(length(ks), 0); ac = 0.0
            for seed in 1:4
                C = BR.Chain(pl, x0; k=20, seed, ntask=1, shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=al, walls, thin, lines=reduce(vcat, PM.groups)); Y = zeros(length(ks), 41000)      # no pairs: they would hide an error
                for i in axes(Y, 2); BR.step!(G); Y[:, i] .= val(BR.coordinates(C)); end; X = hcat(X, Y[:, 1001:end]); ac += G.accepted / G.done / 4
            end
            z = [((mu, se) = mean_se(@view X[j, :]); (mu - ex[k]) / (se + abs(ex[k] - coarse[k]) / 20 + 1e-12)) for (j, k) in enumerate(ks)]
            @printf("   kink as %s, alpha %.1f, z %g, a x width %.1f: %d means, largest |z| %.1f (%s), accepted %.3f\n", walls ? "walls" : "part of the test", al, thin, -P.beta * S.kink * d.ks[1], length(ks), maximum(abs, z), ks[argmax(abs.(z))], ac); @test maximum(abs, z) < 4.5
        end
    end

    @testset "level limits without a variable: the rule sees no state, mean cost of a store" begin
        d = small_problem()
        "the rule step by step, without sums over the year and without the list of the steps with a variable"
        function plain(H, r, s, order, shift)
            T = size(s.lev, 2); E = s.E; q = [[BR.estimate(H, B, r, t) for B in s.boxes] for t in 1:T]; step = [sum(first, e) for e in q]; var = [sum(last, e) for e in q]; w = Dict{NTuple{2,Int},NTuple{2,Float64}}(); on = Set{Int}()
            says(f, t, by, v) = any(g -> haskey(w, (g, t)) && (e = f == 1 ? w[(g, t)][1] + by : E - w[(g, t)][1] - by; e > 0 && e^2 > H.z^2 * (w[(g, t)][2] + v)), 1:2)
            for o in order, f in 1:2
                t = mod(o + shift, T) + 1; hit = says(f, t, 0.0, 0.0)
                for way in (-1, 1); by = v = 0.0; q = t; for _ in 1:T-1; way < 0 ? (q = mod1(q - 1, T); by += step[q]; v += var[q]) : (by -= step[q]; v += var[q]; q = mod1(q + 1, T)); (hit || H.z^2 * v > E^2) && break; hit = says(f, q, by, v); end; end
                hit || (a = s.lev[f, t]; push!(on, a); x = H.kw / (r[a] * H.i1); w[(f, t)] = (f == 1 ? x : E - x, (H.rel * x)^2))
            end
            return on
        end
        for burn in (true, false)
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); PM = BR.PairMoves(pl, sys.lines); L = reduce(vcat, PM.groups)
            C = BR.Chain(pl, BR.from_device(R, d.states[1], 1; inner=0.05); k=34, seed=3, ntask=2, shifts=BR.level_shifts(sys)); for _ in 1:200; BR.step!(C, 1); end; G = BR.Gauss(C; alpha=0.7, lines=L, thin=2.5); H = G.thin; bias = zeros(2); same = 0; all_ = 0
            for i in eachindex(H.stores), t in 1:d.T; T0 = H.stores[i]; @test T0.E ≈ sum(C.u[T0.lev[:, t]]); S = L[i]      # the boxes hold the change of the level
                y = sum(B.yl[t] + C.u[B.lo[t]] / B.gl for B in T0.boxes); @test y ≈ sum(B.yu[t] - C.u[B.up[t]] / B.gu for B in T0.boxes) && isapprox(y, C.x[S.lev[mod1(t + 1, d.T)]] - C.x[S.lev[t]]; atol=1e-6); end
            B = H.stores[1].boxes[1]; w = B.yu[1] - B.yl[1]; r = copy(C.r); rng = Xoshiro(4)
            for v in (1e-8, 1e-4, 0.03, 0.2, 0.5, 0.7, 0.99)       # estimate of a change and its variance, averaged over the two t
                e = [begin r[B.lo[1]] = 34BR.from_score(G.S, randn(rng)) / (B.gl * w * v); r[B.up[1]] = 34BR.from_score(G.S, randn(rng)) / (B.gu * w * (1 - v)); BR.estimate(H, B, r, 1) end for _ in 1:40000]
                bias .= max.(bias, (abs(mean(first, e) - B.yl[1] - v * w) / w, abs(sqrt(mean(last, e)) / std(first.(e)) - 1)))
            end
            for _ in 1:100                                 # the same set after the move with rho held, whatever the t of the other limits
                BR.step!(G); on = copy(H.on); r = zero(C.r); for a in eachindex(r); r[a] = on[a] ? C.q[a] * G.t[a] / C.u[a] : exp(5randn(rng)) / C.u[a]; end; on2 = ones(Bool, length(on)); order = BR.coarse(d.T)
                for i in eachindex(H.stores); n = BR.needed!(on2, H, r, H.stores[i], order, rand(BR.keyed(C.seed, C.round, (1 << 28) + 4, i), 0:d.T-1)); same += n == H.count[i] >= 1; end; j = 1 + G.done % length(H.stores); turn = rand(BR.keyed(C.seed, C.round, (1 << 28) + 4, j), 0:d.T-1); @test plain(H, r, H.stores[j], order, turn) == Set(filter(a -> on[a], vec(H.stores[j].lev))); same += on2 == on; all_ += 1 + length(H.stores)
            end
            @printf("   form %s: bias of a change %.1e of its range, its deviation off by %.2f; %d of %d sets equal; share of level limits with a variable %.2f, accepted %.2f\n", burn ? "with burning" : "without", bias..., same, all_, sum(H.count) / count(H.wall), G.accepted / G.done)
            @test bias[1] < 3e-3 && bias[2] < 0.15 && same == all_ && all(sort(BR.coarse(T)) == 0:T-1 for T in (1, 2, 3, 8, 365))
        end
        sys = BR.one_store(8); pl = BR.Plan(BR.weigh(sys, "zero"); order=sys.order); ref = BR.references(sys); PM = BR.PairMoves(pl, sys.lines); c = pl.P.c; ex = BR.exact_cost_store(8; beta=pl.P.beta, M=800, nc=750) - BR.absolute_cost(sys, ref)
        for (thin, al) in ((5, 0.7), (2, 0.7))
            share = 0.0; X = [begin C = BR.Chain(pl, x0; k=20, seed=60 + i, ntask=1, shifts=BR.level_shifts(sys)); for _ in 1:200; BR.pairs!(C, PM); BR.step!(C, 1); end; G = BR.Gauss(C; alpha=al, lines=PM.groups[1], thin); Z = zeros(1, 30000)
                for t in 1:30000; BR.pairs!(C, PM); BR.step!(G); Z[t] = dot(c, BR.coordinates(C)) - dot(c, ref.xstar); share += G.thin.count[1] / 16 / 60000; end; @printf("   accepted %.3f, pivots lost %d; ", G.accepted / G.done, C.lost); Z end for (i, x0) in enumerate(ref.starts)]
            j = BR.judge(["cost"], X; burn=1000)[1]; se = j.sd * sqrt(max(j.τ, 1) / 58000)
            @printf("\n   B2 T = 8, z = %g: excess cost %.0f +- %.0f EUR, exact %.0f, tau %.1f, share with a variable %.2f\n", thin, j.mean, se, ex, j.τ, share); @test abs(j.mean - ex) < 4se + 300 && share < 0.9
        end
    end

    @testset "Gaussian rounds by conjugate gradients: preconditioner, solve, the move back, mean cost of two stores" begin
        d = merge(small_problem(), (; c_dump=300.0)); w1 = zeros(6); w2 = [0.0, 0.0, 0.0]; its = Int[]; parted = 0
        s = BR.real_system(d).sys; L = BR.LocalPlan(s, BR.weigh(s, "zero")).step; rng = Xoshiro(5); m = length(L.a0); A = Matrix(sparse(L.Ai, reduce(vcat, [fill(a, L.Ap[a+1] - L.Ap[a]) for a in 1:m]), L.Av, length(L.bc), m)); r = exp.(randn(rng, m)); r[[3, 20, m]] .= (1e8, 1e7, 1e9); q = fill(20.0, m)
        l = length(L.S.Li); Lx = zeros(l); @test BR.factor_twice!(L, r, q, Lx, zeros(Bool, length(L.bc)), (fill(BR.Twice(0.0), i) for i in (l, l, length(L.bc)))...) == 0      # weights 1e18 apart, against BigFloat
        F = cholesky(Symmetric(big.(A) * Diagonal(big.(r .^ 2 ./ q)) * big.(A'))).L; @test maximum(abs(Lx[p] / F[L.S.Li[p], j] - 1) for j in eachindex(L.bc) for p in L.S.Lp[j]:L.S.Lp[j+1]-1 if abs(F[L.S.Li[p], j]) > 1e-12) < 1e-8
        for burn in (true, false), thin in (0, 2.5), region in (0, 1, 99)
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); pl = lp.pl; PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys)
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:100; BR.step!(W0, 1); end
            C = BR.Chain(lp, BR.coordinates(W0); k=20, seed=3, ntask=2, shifts=sh); G = BR.Gauss(C; alpha=0.7, lines=reduce(vcat, PM.groups), thin, sys, cg=(; tol=0.5, region)); S = G.cg; for _ in 1:100; BR.pairs!(C, PM); BR.step!(G); end; @test G.accepted > 50
            for tight in (false, true)                     # then with one dump limit at 1e-7 MW: a step where the digits are lost
            BR.pairs!(C, PM); kinds = sys.kind[pl.lperm]
            tight && for g in 1:length(C.x); I = [a for a in eachindex(C.u) for z in pl.Ap[a]:pl.Ap[a+1]-1 if pl.Ai[z] == g && pl.Av[z] > 0]; any(a -> kinds[a] == :gas_lo, I) || continue; (h, i) = findmin(C.u[I]); kinds[I[i]] == :gas_lo && continue; C.x[g] -= h - 1e-7; break; end
            C.round += 1; BR.slack!(C.u, pl, C.x); BR.auxiliaries!(G); W = G.W; n = length(C.x); m = length(C.u); BR.wall_energies!(S, C, W, 20); lost = BR.setup!(S.P, C, S.walls); tight && @test any(!isempty, S.P.Y)
            for t in 1:d.T                                 # the blocks by the forward half against the full answers
                w2[2] += BR.blocks!(S.P.Z[1], S.P.V[1], S.P, C, t); w2[3] += length(S.P.regions); H = [Q.H[:, :, t] for Q in S.P.regions]; Z = BR.answers!(S.P.Z[1], S.P.V[1], S.P, C, t)
                for (h, Q) in zip(H, S.P.regions); F = (Y = Z[:, Q.o+1:Q.o+Q.tree.b]; Y'Y); f = Diagonal(1 ./ sqrt.(diag(F))); w2[1] = max(w2[1], maximum(abs, f * (h - F) * f)); @test isposdef(Symmetric(f * h * f)); end
            end; BR.setup!(S.P, C, S.walls)
            on = findall(!=(0.0), W.h); A = Matrix(P.A[pl.lperm, pl.S.perm]); a0 = copy(pl.a0); for q in on; r = zeros(1, n); r[W.j[q]] = sign(W.h[q]); r[W.i[q]] = -r[W.j[q]]; A = vcat(A, r); push!(a0, -sign(W.h[q]) * W.inflow[q] - W.s[q]); end
            sk = vcat(C.r ./ sqrt.(C.q), abs.(W.h[on]) ./ sqrt(20)); Q = vcat(C.q, fill(20.0, length(on))); B = big.(sk) .* big.(A); M = B' * B; s = Diagonal(1 ./ sqrt.(diag(M)))
            if !tight
            V = reduce(hcat, [BR.precondition!(zeros(n), S.P, C, collect(1.0I[1:n, j])) for j in 1:n]); si = inv(s); V1 = Float64.(si * V * si); w1[1] = max(w1[1], maximum(abs, V1 - V1') / maximum(abs, V1)); e = eigvals(Symmetric(V1)); @test e[1] > 0
            if lost == 0                          # Prop. 17: eigenvalues of P^-1 M between 1 / K and p; joint over all stores: 1
                N = BR.step_numbers(S.P, C, S.walls, 1:d.T); z = sort(real.(eigvals(Float64.(V * M)))); K, p = maximum(N[1, :]), maximum(N[2, :]); region == 99 && (w1[2] = max(w1[2], maximum(abs, z .- 1))); @test z[1] > (1 - 1e-4) / K && z[end] < p * (1 + 1e-4)
            end
            end
            x, t = copy(C.x), copy(G.t); kap = (1 + 0.7) / (1 - 0.7); c = 1 + 1 / kap; bc = pl.bc
            for tol in (1e-6, 0.5, 3.0)
                C.x .= x; C.u .= A[1:m, :] * x .+ a0[1:m]; G.t .= t; S.tol = tol; z0 = copy(G.z); BR.draw_cg!(G, 0); f = copy(S.f); u = big.(A) * big.(x) .+ big.(a0); y = big.(f) .- big.(x); push!(its, S.its)
                sn = vcat(S.s[1:m], S.s[m.+on]); b = B' * (2sqrt.(Q) .+ 2 / kap .* sn .- 2c .* sk .* a0) .- 2bc; fx = (c * M) \ b; er = Float64(sqrt((f - fx)' * M * (f - fx))); r = c * M * f - b; lr = Float64((x - y)' * r / 2)      # the theory's formulas, in BigFloat
                tol == 1e-6 ? (w1[3] = max(w1[3], er); w1[4] = max(w1[4], abs(G.last.fix))) : @test er < 2tol
                w1[5] = max(w1[5], abs(lr - G.last.fix)); C.x .= Float64.(y); C.u .= Float64.(A[1:m, :] * y .+ a0[1:m]); fill!(S.U, NaN); BR.solve!(S, C, W, 20.0, kap)      # from y: the same f, so back to x
                @test all(S.f .== f); w1[6] = max(w1[6], maximum(abs, S.f .- C.x .- x))
                if tol == 0.5                          # anew: nothing where U stays with f; a U that parts from it (here by hand, in the third iteration, at the heaviest limit) gives a wrong f without, the right one with it
                    S.anew = 5; S.most = 3000; t0 = S.turns; BR.solve!(S, C, W, 20.0, kap); @test S.f == f && S.turns == t0; h = argmax(C.r ./ sqrt.(C.q)); miss(f) = Float64(sqrt((f - fx)' * M * (f - fx)))
                    off = map((0, 5)) do k; i = Ref(0); S.anew = k; S.turns = 0; BR.solve!(S, C, W, 20.0, kap; watch=(_...) -> (i[] += 1) == 3 && (S.U[h] += 30tol * sqrt(C.q[h]) / C.r[h])); (miss(S.f), S.turns); end
                    parted += off[1][1] > 5tol; @test off[1][2] == 0 && off[2][1] < 5tol && (off[1][1] <= 5tol || off[2][2] >= 1); S.anew = 0; S.most = 400
                end
            end
            end
        end
        @printf("   blocks by the forward half: relative error %.1e, %d of %d from full answers\n", w2...); @test w2[1] < 1e-6 && 0 < w2[2] < w2[3]; @test parted >= 10      # solves that a parted U spoils without `anew`
        @printf("   P^-1 symmetric to %.1e, joint block over all stores: P^-1 M = 1 to %.1e; tight solve: error %.1e (norm of M), log of the residual factor %.1e; that factor against the formula in BigFloat %.1e; there and back %.1e MW; iterations %s\n", w1..., join(its, " ")); @test all(w1 .< (1e-6, 1e-4, 1e-3, 1e-3, 1e-4, 1e-6))
        d = tiny_problem([5.0, 40.0, -15.0], [27.0, 24.0], [72.0, 80.0], [2 / 3, 5 / 6], [0.5, 0.4], [0.0, 0.0]; c_dump=300.0, smc=0.01); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); PM = BR.PairMoves(lp.pl, sys.lines)
        ex, coarse = exact_net(d, 54), exact_net(d, 18); ks = sort!(collect(keys(ex))); for k in ks; ex[k] += (ex[k] - coarse[k]) / 8; end; x0 = BR.coordinates((w = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=9, ntask=1); for _ in 1:200; BR.step!(w, 1); end; w))
        val(x) = (o = Dict{String,Float64}("cost" => BR.extras(R, x)[4]); for (q, S) in enumerate(sys.lines), t in 1:d.T; e = x[S.lev[t]]; z = BR.netto(x, S, t); o["e$q$t"] = e; o["ee$q$t"] = e^2; o["d$q$t"] = abs(z); o["up$q$t"] = z > 0; end;
            for t in 1:d.T; o["dd$t"] = BR.netto(x, sys.lines[1], t) * BR.netto(x, sys.lines[2], t); end; [o[k] for k in ks])
        for (thin, tol) in ((0, 1.0), (2, 1.5))
            X = zeros(length(ks), 0); ac = 0.0; it = 0; fx = Float64[]
            for seed in 1:4
                C = BR.Chain(lp, x0; k=20, seed, ntask=1, shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=0.7, thin, lines=reduce(vcat, PM.groups), sys, cg=(; tol, region=0, lag=1)); Y = zeros(length(ks), 41000)
                for i in axes(Y, 2); BR.step!(G); Y[:, i] .= val(BR.coordinates(C)); it += G.cg.its; push!(fx, G.last.fix); end; X = hcat(X, Y[:, 1001:end]); ac += G.accepted / G.done / 4
            end
            z = [((mu, se) = mean_se(@view X[j, :]); (mu - ex[k]) / (se + abs(ex[k] - coarse[k]) / 20 + 1e-12)) for (j, k) in enumerate(ks)]
            @printf("   two stores, one chain each, solved to %.1f, z %g: %.1f iterations, log of the residual factor %.2f (sd), %d means, largest |z| %.1f (%s), accepted %.3f\n", tol, thin, it / 164000, std(fx), length(ks), maximum(abs, z), ks[argmax(abs.(z))], ac); @test maximum(abs, z) < 4.5 && std(fx) > 0.05
        end
    end

    @testset "blocks of stores by coupling: the choice, the preconditioner, the same draw, threads" begin
        A = zeros(5, 5); put(i, j, v) = (A[i, j] = A[j, i] = v); put(1, 4, 3.0); put(4, 5, 2.0); put(2, 3, 1.0); put(3, 5, 0.9); put(1, 2, 0.01)
        @test BR.merge_blocks(A, 1) == [[1], [2], [3], [4], [5]]; @test BR.merge_blocks(A, 2) == [[1, 4], [2, 3], [5]]; @test BR.merge_blocks(A, 3) == [[1, 4, 5], [2, 3]]; @test BR.merge_blocks(A, 5) == [[1, 2, 3, 4, 5]]; @test BR.merge_blocks(A, 5; least=1.5) == [[1, 4], [2], [3], [5]]
        function plain(A, most, least)                     # the rule word by word
            L = [[i] for i in axes(A, 1)]
            while true
                v, i, j = maximum(((i < j && length(L[i]) + length(L[j]) <= most ? sum(A[a, b] for a in L[i], b in L[j]) / sqrt(length(L[i]) * length(L[j])) : 0.0), i, j) for i in eachindex(L), j in eachindex(L)); v > least || return sort(sort.(L); by=first)
                append!(L[i], L[j]); deleteat!(L, j)
            end
        end
        rng = Xoshiro(8); for n in (7, 20, 40), most in (3, 8, 16); B = abs.(randn(rng, n, n)) .* (rand(rng, n, n) .< 0.3); B = triu(B, 1); B += B'; @test BR.merge_blocks(B, most) == plain(B, most, 0.02); lg = [2, 5, n]; got = BR.merge_blocks(B, most, lg; least=0.02); @test lg in got && sort(reduce(vcat, got)) == 1:n && maximum(length, setdiff(got, [lg])) <= most; end
        # from the stores of a node together: pieces of a node stay whole, one without a coupling stays out, a node with too many starts from single stores; the merging itself is the plain rule from there
        let at = [1, 2, 3, 1, 3]
            @test BR.node_pieces(A, 2, at; least=0.02) == (; pieces=[[1, 4], [3, 5]], over=0) && BR.node_pieces(A, 2, ones(Int, 5); least=0.02) == (; pieces=Vector{Int}[], over=1) && BR.node_pieces(A, 3, [1, 1, 2, 2, 2]; least=1.5) == (; pieces=[[4, 5]], over=0)
            @test BR.merge_blocks(A, 2; nodes=at) == [[1, 4], [2], [3, 5]] && BR.merge_blocks(A, 3; nodes=at) == [[1, 4], [2, 3, 5]] && BR.merge_blocks(A, 2; nodes=ones(Int, 5)) == BR.merge_blocks(A, 2) && BR.merge_blocks(A, 3; nodes=1:5) == BR.merge_blocks(A, 3) == BR.merge_blocks(A, 3; nodes=at, near=5.0)
            for n in (20, 40), most in (3, 8, 16); B = abs.(randn(rng, n, n)) .* (rand(rng, n, n) .< 0.3); B = triu(B, 1); B += B'; at = rand(rng, 1:n÷3, n); q = BR.node_pieces(B, most, at; least=0.02); l = BR.merge_blocks(B, most; nodes=at); blk = zeros(Int, n); foreach(i -> blk[l[i]] .= i, eachindex(l)); @test sort(reduce(vcat, l)) == 1:n && maximum(length, l) <= most && all(I -> allequal(blk[I]), q.pieces); end
        end
        # the dense factor of a ring of steps against dense algebra, any number of steps and tasks
        wr = zeros(3); wd = zeros(3)
        for T in (5, 6, 7, 8, 9, 11, 12, 33), b in (1, 3, 6)
            A = BR.DenseRing(b, T); rng = Xoshiro(100T + b); n = b * T; M = zeros(n, n); at(t) = (t-1)*b+1:t*b
            for t in 1:T; u = mod1(t + 1, T); q = randn(rng, b, b + 1); h = q * q'; M[at(t), at(t)] .+= h; M[at(u), at(u)] .+= h; M[at(t), at(u)] .-= h; M[at(u), at(t)] .-= h; end; M += Diagonal(0.01 .+ rand(rng, n)); x = randn(rng, n); y = Matrix{Float64}[]
            for nt in (1, 3); for t in 1:T; u = mod1(t + 1, T); A.D[:, :, t] .= M[at(t), at(t)]; A.E[:, :, t] .= M[at(t), at(u)]; end; @test BR.factor!(A, nt) == 0; A.v .= reshape(M * x, b, T); BR.solve!(A, nt); push!(y, copy(A.v)); end
            @test maximum(abs, vec(y[1]) .- x) < 1e-8 && y[1] == y[2]
        end
        for T in (5, 6, 7, 8, 9, 11, 12, 33), b in (1, 3, 6), stiff in (1.0, 1e12)      # with row sums; stiff: one step whose energy is 1e12 in a direction across all stores, own energies from 1e-6 on, against BigFloat
            rng = Xoshiro(100T + b); n = b * T; M = zeros(BigFloat, n, n); at(t) = (t-1)*b+1:t*b; g = stiff == 1 ? 0.01 .+ rand(rng, b, T) : 10.0 .^ (-6 .+ 3 .* rand(rng, b, T)); K = [(q = randn(rng, b, b + 1); q * q') for _ in 1:T]; stiff > 1 && (q = randn(rng, b); K[3] = Matrix(Symmetric(K[3] .+ stiff .* q * q')))
            for t in 1:T; u = mod1(t + 1, T); h = big.(K[t]); M[at(t), at(t)] .+= h; M[at(u), at(u)] .+= h; M[at(t), at(u)] .-= h; M[at(u), at(t)] .-= h; end; M += Diagonal(big.(vec(g))); y = Matrix{Float64}[]
            f = Float64.(M * repeat(ones(b), T)); A = BR.DenseRing(b, T; sums=true, all=true); s = vec(repeat(sqrt.(minimum(g; dims=2)), 1, T))      # the force of levels that stay constant: the own energies alone
            for nt in (1, 3); for t in 1:T; A.D[:, :, t] .= Diagonal(g[:, t]); A.E[:, :, t] .= K[t]; end; @test BR.factor!(A, nt) == 0; A.v .= reshape(f, b, T); BR.solve!(A, nt); push!(y, copy(A.v)); end
            wr[stiff == 1 ? 1 : 2] = max(wr[stiff == 1 ? 1 : 2], maximum(abs, y[1] .- 1)); @test y[1] == y[2]
            X = BR.differences(nothing, A, 1); same = copy.((X.B, X.G, X.H)); X = BR.differences(X, A, 3); @test (X.B, X.G, X.H) == same; far(y, x) = (e = big.(vec(y)) .- x; Float64(sqrt(max(e' * M * e, 0) / (x' * M * x)))); X.v .= reshape(f, b, T); BR.solve!(X, 1); wd[stiff == 1 ? 1 : 2] = max(wd[stiff == 1 ? 1 : 2], far(X.v, ones(n)))      # in the difference form: error in the norm of the matrix
            x_ = M \ big.(randn(rng, n)); f2 = reshape(Float64.(M * x_), b, T); X.v .= f2; BR.solve!(X, 1); v1 = copy(X.v); X.v .= f2; BR.solve!(X, 3); @test X.v == v1; wd[3] = max(wd[3], far(v1, x_))
            if stiff > 1; B = BR.DenseRing(b, T); for t in 1:T; B.D[:, :, t] .= K[t] .+ K[mod1(t - 1, T)] .+ Diagonal(g[:, t]); B.E[:, :, t] .= .-K[t]; end; BR.factor!(B, 1); B.v .= reshape(f, b, T); BR.solve!(B, 1); wr[3] = max(wr[3], maximum(abs, B.v .- 1)); end
            V = reduce(hcat, [(A.v .= 0; A.v[i] = 1; BR.solve!(A, 1); vec(copy(A.v))) for i in 1:n]); q = sqrt.(diag(V)); V = V ./ q ./ q'; @test maximum(abs, V .- V') < 1e-9 && minimum(eigvals(Symmetric(V))) > -1e-12
        end
        @printf("   ring with row sums: constant levels to %.1e, beside a step of 1e12 to %.1e (without row sums %.1e)\n", wr...); @test wr[1] < 1e-10 && wr[2] < 1e-2 && wr[3] > 1e-3
        @printf("   difference form, matrices in single, errors in the norm of the matrix: constant levels %.1e, beside a step of 1e12 %.1e, random forces %.1e\n", wd...); @test wd[1] < 1e-6 && all(wd .< 1e-2)      # with 1e12 the factors in double are off by up to 1e-2 themselves
        @test_throws ErrorException BR.differences(nothing, BR.DenseRing(2, 5; sums=true), 1)
        @test_throws ErrorException BR.DenseRing(2, 4)
        # blocks that do not factor: 1e-8 on the diagonal is not enough here; the factor still stands for a symmetric positive matrix, the same on any number of tasks
        for bump in (1e-3, 0.5)
            A = BR.DenseRing(3, 7); Q = Matrix{Float64}[]
            for nt in (1, 3)
                A.E .= 0; for t in 1:7; A.D[:, :, t] .= Matrix(1.0I, 3, 3); end; A.D[1, 2, [2, 5]] .= A.D[2, 1, [2, 5]] .= 1 + bump; for t in 1:7; A.E[:, :, t] .= -0.01 .* Matrix(I, 3, 3); end
                @test BR.factor!(A, nt) >= 2; push!(Q, reduce(hcat, [(A.v .= 0; A.v[i] = 1; BR.solve!(A, nt); vec(copy(A.v))) for i in 1:21]))
            end
            @test Q[1] == Q[2] && Q[1] ≈ Q[1]' && minimum(eigvals(Symmetric(Q[1]))) > 0
        end
        d = merge(small_problem(), (; c_dump=300.0)); wo = zeros(4); hits = [0, 0]
        for burn in (true, false)
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); pl = lp.pl; PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys); ns = length(sys.lines)
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:50; BR.step!(W0, 1); end; x0 = BR.coordinates(W0)
            make(region, nt; tol=0.5, lag=3) = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol, region, lag))
            G = make(1, 2); lists = BR.choose_blocks(G, 3); @test sort(reduce(vcat, lists)) == 1:ns && maximum(length, lists) <= 3; @test BR.coordinates(G.C) ≈ x0; @test lists == BR.choose_blocks(make(1, 1), 3) == BR.choose_blocks(make(0, 1), 3)      # not the blocks nor the threads of the round it is chosen in
            # the couplings against the formula with dense algebra
            S = G.cg; C = G.C; A = BR.coupling(S.P, C, S.walls); D = big.(Matrix(P.A)[pl.lperm, pl.S.perm]); own = zeros(ns, ns)
            for t in 1:d.T                                 # F_t: what is left of the step's limits when its own coordinates answer; its columns: a unit of e(t) - e(t+1)
                a = (t-1)*lp.mx+1:t*lp.mx; x = (t-1)*lp.nx+1:t*lp.nx; h = big.(C.r[a]) .^ 2 ./ big.(C.q[a]); Bx, Be = D[a, x], D[a, [BR.level_at(lp, q, t) for q in 1:ns]]
                f = Be' * (h .* Be) - Be' * (h .* Bx) * ((Bx' * (h .* Bx)) \ (Bx' * (h .* Be))); dg = [f[q, q] + (isempty(S.walls) ? 0 : S.walls[q, t]) + sum(C.r[b]^2 / C.q[b] for b in BR.limit_at(lp, q, t) .+ (0:1)) for q in 1:ns]
                for i in 1:ns, j in 1:ns; i == j || (own[i, j] = max(own[i, j], Float64(-log(max(1 - f[i, j]^2 / (dg[i] * dg[j]), 1e-8)) / 2))); end
            end
            wo[1] = max(wo[1], maximum(abs, A .- own)); @test maximum(own) > 0.1
            half = BR.coupling(S.P, C, S.walls; half=true); wo[1] = max(wo[1], maximum(abs, half .- own))
            # steps picked by the solver: against eigenvectors of the dense matrix, whose slowest directions the recursion finds; other blocks, threads and a second call change nothing
            for reg in (0, 2); nd = BR.choose_blocks(make(reg, 2), 3; every=:pick, sys, m=2, pieces=:nodes); @test sort(reduce(vcat, nd)) == 1:ns && maximum(length, nd) <= 3; H = make(reg, 2); st = Int[]; got = BR.choose_blocks(H, 3; every=:pick, sys, steps=st, m=2); @test sort(reduce(vcat, got)) == 1:ns && 2 <= length(st) <= 4 && issorted(st) && allunique(st); K = H.cg.P; BR.right_side!(H)
                pick(m) = BR.soft_steps(H, m); q = pick(2); st2 = Int[]; @test got == BR.choose_blocks(make(reg, 1), 3; every=:pick, sys, steps=st2, m=2) && st == st2 && issubset(q, st) && K.stores == H.cg.P.stores; @test BR.choose_blocks(make(reg, 2), 3; every=:pick, sys, m=d.T) == lists
                n = length(H.C.x); M = zeros(n, n); W = H.W; Q = Matrix(P.A)[pl.lperm, pl.S.perm] .* (H.C.r ./ sqrt.(H.C.q)); M .= Q'Q; for w in eachindex(W.h); y = zeros(n); y[W.j[w]] += H.cg.hw[w]; y[W.i[w]] -= H.cg.hw[w]; M .+= y * y'; end
                V = reduce(hcat, [BR.precondition!(zeros(n), K, H.C, collect(1.0I[1:n, j])) for j in 1:n]); E = eigen(Symmetric(M), Symmetric(inv(Symmetric((V + V') / 2)))); w = E.values; J = findall(<(0.5), w); isempty(J) && (J = [1]); e = zeros(d.T); F = BR.own_energies(K); lev(x, t) = [x[BR.level_at(lp, s, t)] for s in K.stores]
                for j in J; b = [sum(F[:, t] .* (lev(E.vectors[:, j], t) .- lev(E.vectors[:, j], mod1(t + 1, d.T))) .^ 2) for t in 1:d.T]; e .+= b ./ sum(b) ./ max(w[j], 1e-3); end; all(diff(sort(w))[1:length(J)] .> 1e-6) && (hits[1] += 1; hits[2] += q == sort(partialsortperm(e, 1:2; rev=true)))
            end
            mixed = [[1, 5], [2, 4], [3]]                  # stores of one node apart, nodes mixed
            for reg in (lists, mixed)
                H = make(reg, 2); BR.step!(H); K = H.cg.P; n = length(H.C.x); V = reduce(hcat, [BR.precondition!(zeros(n), K, H.C, collect(1.0I[1:n, j])) for j in 1:n]); s = sqrt.(big.(vec(sum(abs2, Matrix(P.A)[pl.lperm, pl.S.perm] .* (H.C.r ./ sqrt.(H.C.q)); dims=1)))); V = Float64.(s .* V .* s')
                wo[2] = max(wo[2], maximum(abs, V - V') / maximum(abs, V)); @test eigmin(Symmetric(V)) > 0
            end
            for reg in (lists, mixed, [collect(1:ns)])         # the same preconditioner from the trees and from the dense factor, alone and with zones; the same round with any number of threads
                pre(dense, zones, nt) = (H = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol=0.5, region=reg, dense, zones)); BR.step!(H); n = length(H.C.x); reduce(hcat, [BR.precondition!(zeros(n), H.cg.P, H.C, collect(1.0I[1:n, j])) for j in 1:n]))
                for zones in (0, 2); V1, V2 = pre(99, zones, 2), pre(1, zones, 2); @test V1 ≈ V2 rtol = 1e-6; @test V2 == pre(1, zones, 1) == pre(1, zones, 3); end
            end
            run(reg, nt; kw...) = (H = make(reg, nt; kw...); for _ in 1:30; BR.step!(H); end; (BR.coordinates(H.C), H.accepted))
            @test run(lists, 1) == run(lists, 2) == run(lists, 3)
            draw(reg) = (H = make(reg, 2; tol=1e-7); BR.step!(H); (copy(H.cg.f), H.last.fix)); f1, f2, f3 = draw(1), draw(lists), draw(mixed); scale = sqrt.(vec(sum(abs2, f1[1]; dims=2)) .+ 1); wo[3] = max(wo[3], maximum(abs, (f2[1] .- f1[1]) ./ scale), maximum(abs, (f3[1] .- f1[1]) ./ scale)); wo[4] = max(wo[4], abs(f2[2]), abs(f3[2]))
        end
        # zones as a coarse space on top of the blocks: the start leaves nothing in the steps and in the zones, the preconditioner nothing in the zones, and is symmetric on such residuals; the same draw as without
        H4 = [0 1 5 6; 1 0 4 5; 5 4 0 1; 6 5 1 0.0]; @test BR.parts_by_hops(H4, ones(4), 2) in ([1, 1, 2, 2], [2, 2, 1, 1]) && sort(BR.parts_by_hops(H4, ones(4), 9)) == 1:4; wz = zeros(4)
        for burn in (true, false), zones in (1, 2), k in (3.0, 20.0)
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); pl = lp.pl; PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys)
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:50; BR.step!(W0, 1); end; x0 = BR.coordinates(W0)
            make(zones, nt; tol=0.5) = BR.Gauss(BR.Chain(lp, x0; k, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol, region=0, zones)); G = make(zones, 2); for _ in 1:3; BR.step!(G); end; K = G.cg.P; B = K.coarse; C = G.C; n = length(C.x); @test B.r == zones && B.lost[1] == 0
            Q = Matrix(P.A)[pl.lperm, pl.S.perm] .* (C.r ./ sqrt.(C.q)); M = Q'Q; W = G.W; for w in eachindex(W.h); y = zeros(n); y[W.j[w]] += G.cg.hw[w]; y[W.i[w]] -= G.cg.hw[w]; M .+= y * y'; end; dg = sqrt.(diag(M)); lev = [BR.level_at(lp, q, t) for q in K.stores, t in 1:d.T]; steps = setdiff(1:n, vec(lev)); rng = Xoshiro(4)
            left(r, z) = (r[lev] .* B.Z; [sum((r[lev].*B.Z)[B.zone.==j, t]) / sqrt(sum(abs2, (dg[lev].*B.Z)[B.zone.==j, t])) for j in 1:zones, t in 1:d.T]); rs = Vector{Float64}[]
            for _ in 1:3
                b = dg .* randn(rng, n); z = BR.precondition!(zeros(n), K, C, b; start=true); r = b .- M * z; wz[1] = max(wz[1], maximum(abs, r[steps] ./ dg[steps]), maximum(abs, left(r, z))); z = BR.precondition!(zeros(n), K, C, r); wz[2] = max(wz[2], maximum(abs, left(r .- M * z, z))); push!(rs, r)
            end
            Z3 = [BR.precondition!(zeros(n), K, C, r) for r in rs]; A3 = [dot(x, z) for x in rs, z in Z3]; wz[3] = max(wz[3], maximum(abs, A3 .- A3') / maximum(abs, A3)); @test eigmin(Symmetric((A3 .+ A3') ./ 2)) > 0
            draw(zones, nt; tol=1e-7) = (H = make(zones, nt; tol); BR.step!(H); (copy(H.cg.f), H.last.fix, H.cg.its)); f1, f2 = draw(0, 2), draw(zones, 2); wz[4] = max(wz[4], maximum(abs, (f1[1] .- f2[1]) .* dg)); @test abs(f2[2]) < 1e-5 && draw(zones, 1; tol=0.5) == draw(zones, 3; tol=0.5)
        end
        @test wz[1] < 1e-6 && wz[2] < 1e-6 && wz[3] < 1e-6 && wz[4] < 1e-5; @printf("   zones: left in the steps and zones by the start %.1e, in the zones by the preconditioner %.1e, asymmetry %.1e, draw against that without %.1e\n", wz...)
        @test_throws ErrorException (R = BR.real_system(d); P = BR.weigh(R.sys, "zero"); BR.Cheap(BR.Chain(BR.LocalPlan(R.sys, P), BR.from_device(R, d.states[1], 1; inner=0.05); k=1), R.sys, [[1, 2], [2, 3], [4], [5]]))
        @printf("   blocks by coupling: couplings against dense algebra %.1e, P^-1 symmetric to %.1e; one round with other blocks, tight solve: %.1e, log of the residual factor %.1e; slow steps as from dense eigenvectors in %d of %d\n", wo..., hits[2], hits[1]); @test hits[1] > 0 && hits[2] == hits[1]; @test all(wo .< (1e-6, 1e-6, 1e-6, 1e-3))
    end

    @testset "tiny rooms as a correction in the step's matrix: solve and energies against BigFloat, positive, threads" begin
        d = merge(small_problem(), (; c_dump=300.0)); w = zeros(7); caps = floored = 0; T = d.T
        for burn in (true, false), (weight, seed) in ((1e8, 1), (1e13, 2), (1e20, 3)), soft in (false, true)      # soft: the threshold by weight. Its caps are lower, which costs digits of the correction where a store's own change meets a limit of 1e13 times the largest weight: a relative error of an energy of 1e16, which only scales the preconditioner there; the inverse keeps its bound
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); pl = lp.pl; st = lp.step; PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys); ns = length(sys.lines); m0 = length(st.a0)
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:50; BR.step!(W0, 1); end; x0 = BR.coordinates(W0); shared = [a for a in 1:m0 if st.Ap[a+1] - st.Ap[a] >= 2]
            function make(region, nt; tiny=true, zones=0, dense=48)      # rho of a round, then in steps 2, 3 and 5 one to three limits with several coordinates of weights `weight` times the largest and more
                local G, C, rng; G = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol=0.5, region, zones, tiny, soft, dense)); C = G.C; C.round += 1; BR.auxiliaries!(G); rng = Xoshiro(seed)
                for (n, t) in enumerate((2, 3, 5)); o = (t - 1) * lp.mx; top = maximum(view(C.r, o+1:o+m0)); for (i, a) in enumerate(shuffle(rng, shared)[1:min(n, end)]); C.r[o+a] = top * sqrt(weight * 10.0^(i - 1)); end; end
                BR.wall_energies!(G.cg, C, G.W, G.S.k); BR.setup!(G.cg.P, C, G.cg.walls); return G
            end
            inverse(G) = (n = length(G.C.x); reduce(hcat, [BR.precondition!(zeros(n), G.cg.P, G.C, collect(1.0I[1:n, j])) for j in 1:n]))
            G = make([collect(1:ns)], 2); K = G.cg.P; C = G.C; W = G.W; n = length(C.x); D = big.(Matrix(P.A)[pl.lperm, pl.S.perm]); Q = D .* (big.(C.r) ./ sqrt.(big.(C.q))); M = Q'Q
            for q in eachindex(W.h); y = zeros(n); y[W.j[q]] += G.cg.hw[q] = W.h[q] / sqrt(20); y[W.i[q]] -= G.cg.hw[q]; M .+= big.(y) * y'; end
            @test soft == (K.need[] > 0)
            caps += BR.capped(K); @test BR.capped(K) >= 3 && K.again[1] >= 3 && all(isempty, K.Y); low = [X !== nothing && X.lost > 0 for X in K.tiny]; whole = !any(low); floored += count(low); @test weight > 1e13 || whole      # low: limits with the same coordinates and rooms so small that the pivot between them is raised
            # the inverse in the metric of its own diagonal: one block over all stores is the exact matrix
            Mi = inv(M); s = 1 ./ sqrt.(diag(Mi)); V = inverse(G); whole && (w[1] = max(w[1], Float64(maximum(abs, s .* (V .- Mi) .* s'))))
            fine(F, f) = (e = 1 ./ sqrt.(diag(f)); Float64(maximum(abs, e .* (F .- f) .* e')))
            touch = BR.limit_users(K)
            for t in 1:T                                   # energies of the levels: the blocks, the full answers, the half solves of `coupling`
                a = (t-1)*lp.mx+1:t*lp.mx; x = (t-1)*lp.nx+1:t*lp.nx; h = big.(C.r[a]) .^ 2 ./ big.(C.q[a]); Bx, Be = D[a, x], D[a, [BR.level_at(lp, q, t) for q in K.stores]]; f = Be' * (h .* Be) - Be' * (h .* Bx) * ((Bx' * (h .* Bx)) \ (Bx' * (h .* Be)))
                wall = Diagonal(isempty(G.cg.walls) ? zeros(ns) : G.cg.walls[K.stores, t]); BR.blocks!(K.Z[1], K.V[1], K, C, t); H = copy(K.regions[1].H[:, :, t]); @test isposdef(Symmetric(H)); low[t] && continue; e_ = soft ? 7 : 2; w[e_] = max(w[e_], fine(H, f))
                Z = BR.answers!(zeros(lp.mx, ns), K.V[1], K, C, t); F = Matrix(Symmetric(BR.squares!(Z'Z, K, t))); e_ = soft ? 7 : 3; w[e_] = max(w[e_], fine(F, f)); F = Matrix(Symmetric(BR.half_energies!(zeros(ns, ns), zeros(lp.nx, ns), K, C, t, 1, touch))); e_ = soft ? 7 : 3; w[e_] = max(w[e_], fine(F, f))
            end
            for region in (0, 1, [collect(1:ns)]), zones in (0, 2), dense in (1, 48)      # symmetric (with zones only on what the start leaves) and positive, the same bits on any number of threads; the products x.z themselves have digits at the lowest weight only, and at the highest the start leaves round-off in the zones
                G = make(region, 1; zones, dense); H = make(region, 3; zones, dense); rng = Xoshiro(4); E = [Float64.(Q' * randn(rng, size(Q, 1))) for _ in 1:3]; go(G, b; start=false) = BR.precondition!(zeros(n), G.cg.P, G.C, b; start)
                whole || (E = [randn(rng, n) for _ in 1:3]); whole && zones > 0 && (E = [Float64.(b .- M * go(G, b; start=true)) for b in E]); A = [go(G, b) for b in E]; @test A == [go(H, b) for b in E]; S = [dot(x, z) for x in E, z in A]; zones == 0 && weight < 1e10 && (w[4] = max(w[4], maximum(abs, S .- S') / maximum(abs, S))); (zones == 0 || weight < 1e14) && @test eigmin(Symmetric((S .+ S') ./ 2)) > 0
                zones == 0 || continue; V = inverse(G); q = sqrt.(diag(V)); V = V ./ q ./ q'; w[5] = max(w[5], maximum(abs, V .- V')); w[6] = max(w[6], -eigmin(Symmetric((V .+ V') ./ 2)))      # the stored matrix has the digits of its entries only; the forms above test the small end
            end
            # off: the same preconditioner as with the correction where no step is short of digits
            G = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=2, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol=0.5, region=1, tiny=true)); H = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=2, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, cg=(; tol=0.5, region=1))
            some = false; for _ in 1:20; BR.step!(G); BR.step!(H); some |= BR.capped(G.cg.P) > 0; some || @test G.C.x == H.C.x; end
        end
        @printf("   tiny rooms: %d limits capped, %d steps with a raised pivot; inverse against BigFloat %.1e, blocks %.1e, other energies %.1e; asymmetry on random residuals %.1e, of P^-1 %.1e, its smallest eigenvalue not below -%.1e; by weight: blocks and energies %.1e\n", caps, floored, w...); @test all(w .< (1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 0.1))
    end

    @testset "coarse vectors per block and zone: labels, against dense algebra, symmetric and positive, tiny rooms, threads, the same draw" begin
        bl, zo = [1, 1, 1, 2, 3, 3], [1, 1, 2, 2, 1, 2]; @test BR.split_labels(bl, zo, 2) == [2, 2, 3, 1, 4, 5]; @test BR.split_labels(bl, zo, 3) == [3, 3, 4, 2, 1, 2]; @test BR.split_labels(bl, zo, 4) == zo; @test BR.split_labels(bl, zo, 1) == [1, 1, 2, 3, 4, 5]; @test BR.split_labels(bl, zo, 2, [3, 1]) == [6, 2, 5, 1, 3, 4]
        d = merge(small_problem(), (; c_dump=300.0)); T = d.T; w = zeros(6); heavy_ = zeros(8); blocks = [[2, 5], [1, 4], [3]]; most = 0; caps = 0
        for burn in (true, false), (few, zones) in ((2, 1), (2, 2), (1, 2), (1, 3), (3, 2)), tiny in (false, true)
            R = BR.real_system(d; burn); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); pl = lp.pl; st = lp.step; PM = BR.PairMoves(pl, sys.lines); sh = BR.level_shifts(sys); ns = length(sys.lines); m0 = length(st.a0); shared = [a for a in 1:m0 if st.Ap[a+1] - st.Ap[a] >= 2]
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:50; BR.step!(W0, 1); end; x0 = BR.coordinates(W0)
            make(nt; region=blocks, tol=0.5, thin=0, kw...) = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, thin, cg=(; tol, region, tiny, kw...))
            function ready(nt, wide, zsums=false, forces=false; heavy=0.0, pull=0.0)                       # rho of a round; tiny: in steps 2 and 5 a limit with several coordinates and 1e8 times the largest weight
                local G, C; G = make(nt; zones, split=true, few, wide, zsums, forces); C = G.C; C.round += 1; BR.auxiliaries!(G); rng = Xoshiro(3)
                tiny && for t in (2, 5); o = (t - 1) * lp.mx; C.r[o+rand(rng, shared)] = 1e4 * maximum(view(C.r, o+1:o+m0)); end
                pull > 0 && (C.r[2lp.mx+first(G.cg.P.coarse.users[1])] *= pull)      # a limit of step 3 that a store changes
                heavy > 0 && for v in eachindex(G.W.h); mod1(G.W.i[v] - lp.nx * T, T) in (3, 4) && (G.W.h[v] = heavy); end      # walls: two steps in a row that hardly give
                BR.wall_energies!(G.cg, C, G.W, G.S.k); BR.setup!(G.cg.P, C, G.cg.walls); return G
            end
            for (wide, zsums, forces) in ((1, false, false), (99, false, false), (99, true, false), (99, true, true))      # zsums: with row sums; forces: its energies by the forces. the chain as a ring and as a tree (which has 1e-10 more on its diagonal: seen in the start, along shifts of whole years)
                G = ready(2, wide, zsums, forces); H = ready(3, wide, zsums, forces); forces && (heavy_[5] += G.cg.P.coarse.lost[3]; heavy_[6] += T); C = G.C; K = G.cg.P; B = K.coarse; W = G.W; n = length(C.x); most = max(most, B.r); caps += BR.capped(K); @test (B.ring !== nothing) == (wide == 1 || zsums) && (!zsums || B.ring.sums) && isempty(B.G0) && isempty(B.G1) && B.lost[1] == 0
                node(q) = sys.lines[q].node; whole = BR.Cheap(C, sys, blocks; zones, split=true, few=99).coarse.zone; own = [findfirst(l -> q in l, blocks) for q in K.stores]      # labels: in the same block, or both in small ones, and in the same zone
                same(i, j) = whole[i] == whole[j] && (own[i] == own[j] || max(length(blocks[own[i]]), length(blocks[own[j]])) < few); @test all((B.zone[i] == B.zone[j]) == same(i, j) for i in 1:ns, j in 1:ns) && sort(unique(B.zone)) == 1:B.r
                # the formula z = y + Q (b - S y) by dense algebra in big numbers, S the exact matrix on the levels
                Q = big.(Matrix(P.A)[pl.lperm, pl.S.perm]) .* (big.(C.r) ./ sqrt.(big.(C.q))); M = Q'Q; for v in eachindex(W.h); y = zeros(BigFloat, n); h = W.h[v] / sqrt(20); y[W.j[v]] += h; y[W.i[v]] -= h; M .+= y * y'; end
                lev = vec([BR.level_at(lp, q, t) for q in K.stores, t in 1:T]); x = setdiff(1:n, lev); X = M[x, x] \ M[x, lev]; S = M[lev, lev] - M[lev, x] * X; S = (S + S') / 2; m = ns * T; at = reduce(vcat, [own for _ in 1:T]); Bi = zeros(BigFloat, m, m); for b in eachindex(blocks); I = findall(==(b), at); Bi[I, I] .= inv(S[I, I]); end
                Z = zeros(BigFloat, m, B.r * T); for t in 1:T, q in 1:ns; Z[(t-1)*ns+q, (t-1)*B.r+B.zone[q]] = B.Z[q, t]; end; Qc = Z * ((Z' * S * Z) \ Z'); E = zeros(BigFloat, n, m); E[x, :] .= -X; for (i, l) in enumerate(lev); E[l, i] = 1; end; V1 = zeros(BigFloat, n, n); V1[x, x] .= inv(M[x, x]); sc = 1 ./ sqrt.(diag(inv(M)))      # E: the steps' answer to the levels
                inverse(G; start=false) = reduce(hcat, [BR.precondition!(zeros(n), G.cg.P, G.C, collect(1.0I[1:n, j]); start) for j in 1:n]); V, V0 = inverse(G), inverse(G; start=true); near(U, Y) = Float64(maximum(abs, sc .* (U .- V1 .- E * Y * E') .* sc'))
                w[1] = max(w[1], near(V, Bi + Qc * (I - S * Bi))); (wide == 1 || zsums) && (w[2] = max(w[2], near(V0, Qc))); B.r == ns && (w[3] = max(w[3], near(V, inv(S)))); @test V == inverse(H)
                # on residuals without a part in the coarse space, all that the solve ever shows it: symmetric and positive definite
                q = Float64.(sc); N = nullspace(Float64.((E * Z)') .* q'); size(N, 2) == n - B.r * T || error("coarse vectors not independent"); A = N' * (Float64.(V) .* q .* q') * N; w[4] = max(w[4], maximum(abs, A - A') / maximum(abs, A)); low = eigmin(Symmetric((A + A') / 2)) / maximum(abs, A); @test tiny ? low > -1e-9 : low > 0
                rng = Xoshiro(4); rs = [(b = Float64.(Q' * randn(rng, size(Q, 1))); Float64.(b .- M * BR.precondition!(zeros(n), K, C, b; start=true))) for _ in 1:3]; A = [dot(y, BR.precondition!(zeros(n), K, C, z)) for y in rs, z in rs]; @test eigmin(Symmetric((A + A') / 2)) > 0      # tiny: these forms have the digits that the entries of P^-1 have not
            end
            # the rounds: all limits with a variable or not (thin): the same draw as without a coarse space when the solve is tight, so the accept test and the law are the same; the same rounds on any number of threads
            draw(nt; kw...) = (H = make(nt; tol=1e-7, kw...); BR.step!(H); (copy(H.cg.f), H.last.fix, H.cg.fails)); G = make(2); BR.step!(G); s = sqrt.(vec(sum(abs2, Matrix(P.A)[pl.lperm, pl.S.perm] .* (G.C.r ./ sqrt.(G.C.q)); dims=1)))
            for (wide, thin, zsums, forces) in ((1, 0, false, false), (99, 0, false, false), (1, 2.5, false, false), (1, 0, true, false), (1, 0, true, true), (1, 2.5, true, true)); thin > 0 && (few, zones) != (1, 2) && continue; f = draw(2; thin); g = draw(2; thin, zones, split=true, few, wide, zsums, forces); w[5] = max(w[5], maximum(abs, (f[1] .- g[1]) .* s)); w[6] = max(w[6], abs(g[2])); @test g[3] == 0; run(nt) = (H = make(nt; thin, zones, split=true, few, wide, zsums, forces); for _ in 1:20; BR.step!(H); end; (BR.coordinates(H.C), H.accepted)); @test run(1) == run(2) == run(3); end
            # implied limits left out: the energies by the forces are still taken in some steps, though most steps of a label have no energy of their own
            tiny || (H = make(2; thin=2.5, zones=2, split=true, few=2, wide=1, zsums=true, forces=true); left = 0; for _ in 1:20; BR.step!(H); left += H.cg.P.coarse.lost[3]; end; @test left < 20T); @test BR.usual([0.0, 4.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0]) == 3 * 3 / 8 && BR.usual([5.0, 1.0, 2.0]) == 2.0 && BR.usual(zeros(3)) == 0.0
            # a limit so heavy that the round-off of its force would show: that step has the full products
            tiny || (G = ready(2, 1, true, true; pull=1e8); heavy_[8] += G.cg.P.coarse.lost[3])
            # a step so stiff that the weights are made equal across it: the force of coarse coefficients that are 1 all year gives them back; without row sums it does not
            tiny && for (zsums, forces) in ((false, false), (true, false), (true, true))
                G = ready(2, 1, zsums, forces; heavy=1e8); C = G.C; K = G.cg.P; B = K.coarse; r = B.r; n = length(C.x); Q = big.(Matrix(P.A)[pl.lperm, pl.S.perm]) .* (big.(C.r) ./ sqrt.(big.(C.q))); M = Q'Q; W = G.W; for v in eachindex(W.h); y = zeros(BigFloat, n); h = W.h[v] / sqrt(20); y[W.j[v]] += h; y[W.i[v]] -= h; M .+= y * y'; end
                lev = vec([BR.level_at(lp, q, t) for q in K.stores, t in 1:T]); x = setdiff(1:n, lev); Sz = M[lev, lev] - M[lev, x] * (M[x, x] \ M[x, lev]); y = vec(B.Z) .* 1; f = reshape(Sz * big.(y), ns, T); c = zeros(r, T); for t in 1:T, q in 1:ns; c[B.zone[q], t] += Float64(B.Z[q, t] * f[q, t]); end
                B.ring.v .= c; BR.solve!(B.ring, 2); bad = maximum(abs, B.ring.v .- 1); forces && (heavy_[7] = max(heavy_[7], bad)); zsums ? (forces || (heavy_[1] = max(heavy_[1], bad)); heavy_[3] += B.lost[2]; own = [sum(B.lam[q, t] * B.Z[q, t]^2 for q in 1:ns, t in 1:T if B.zone[q] == j) / T for j in 1:r]; still = isempty(G.cg.walls) ? falses(T) : [maximum(sum(G.cg.walls[K.stores[q], t] * B.Z[q, t]^2 for q in 1:ns if B.zone[q] == j) / own[j] for j in 1:r) > 1e15 for t in 1:T]; @test all(t -> !still[t] || B.Z[:, t] == B.Z[:, mod1(t + 1, T)], 1:T);      # every step whose walls alone are too stiff
                 for t in 1:T; B.Z[:, t] == B.Z[:, mod1(t + 1, T)] && (heavy_[4] += 1); end) : (heavy_[2] = max(heavy_[2], bad))
            end
        end
        @printf("   coarse chain beside a very stiff step: coefficients 1 come back to %.1e with row sums, to %.1e without; %d stiff steps, %d with equal weights; by the forces: %d of %d steps with the full products, coefficients to %.1e; %d such steps where a limit weighs 1e16 times as much\n", heavy_...); @test heavy_[1] < 1e-9 && heavy_[2] > 0.1 && heavy_[3] >= 10 && heavy_[5] < heavy_[6] && heavy_[7] < 1e-2 && heavy_[8] >= 5; @test most == 5 && caps > 0; @test_throws ErrorException (R = BR.real_system(d); P = BR.weigh(R.sys, "zero"); BR.Cheap(BR.Chain(BR.LocalPlan(R.sys, P), BR.from_device(R, d.states[1], 1; inner=0.05); k=1), R.sys, blocks; split=true))
        @printf("   coarse vectors per block and zone: against dense algebra %.1e, the start %.1e, a vector per store against the exact inverse %.1e, asymmetry %.1e; draw against that without %.1e, log of the residual factor %.1e; %d limits capped\n", w..., caps); @test all(w .< (1e-4, 1e-4, 1e-4, 1e-4, 1e-6, 1e-6))
    end

    @testset "the solve on the levels alone: the answer of the solve on all coordinates, residual, threads, steps without digits, further starts, fallback" begin
        d = merge(small_problem(), (; c_dump=300.0)); T = d.T; blocks = [[2, 5], [1, 4], [3]]; w = zeros(5); n_ = zeros(Int, 6); coarse = ((;), (; zones=2), (; zones=2, split=true, few=2, wide=99), (; zones=2, split=true, few=2, wide=1), (; zones=2, split=true, few=2, zsums=true, forces=true, sums=true), (; zones=1, split=true, few=3, zsums=true, forces=true, sums=true, alone=[4, 2]))
        for burn in (true, false)      # no coarse chain; per zone; per block and zone as a tree, as a ring, as a ring with row sums; that with labels of their own for two stores. burn=false: walls. dense: blocks as rings or trees
            R = BR.real_system(d; burn); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); st = lp.step; PM = BR.PairMoves(lp.pl, sys.lines); sh = BR.level_shifts(sys); m0 = length(st.a0); shared = [a for a in 1:m0 if st.Ap[a+1] - st.Ap[a] >= 2]
            W0 = BR.Chain(lp, BR.from_device(R, d.states[1], 1; inner=0.05); k=4, seed=3, ntask=2, shifts=sh); for _ in 1:50; BR.step!(W0, 1); end; x0 = BR.coordinates(W0)
            for tiny in (false, true), (dense, thin) in ((1, 0), (48, 2.5)), kw in coarse
            make(nt; tol=0.5, levels=true) = BR.Gauss(BR.Chain(lp, x0; k=20, seed=5, ntask=nt, shifts=sh); alpha=0.7, lines=reduce(vcat, PM.groups), sys, thin, cg=(; tol, region=blocks, dense, tiny, anew=5, levels, kw...))
            function ready(nt, heavy; kw...)               # one round up to its solve; heavy: in steps 2 and 5 a limit with several coordinates and so many times the largest weight (roots)
                G = make(nt; kw...); C = G.C; C.round += 1; BR.auxiliaries!(G); rng = Xoshiro(3); heavy > 0 && for t in (2, 5); o = (t - 1) * lp.mx; C.r[o+rand(rng, shared)] = heavy * maximum(view(C.r, o+1:o+m0)); end
                BR.wall_energies!(G.cg, C, G.W, G.S.k); BR.setup!(G.cg.P, C, G.cg.walls); BR.right_side!(G); return G
            end
            kap = 1.7 / 0.3; c = 1 + 1 / kap; solve(G) = BR.answer!(G.cg, G.C, G.W, G.S.k, kap)
            for heavy in (0.0, 1e4, 1e7)
                E = ready(2, heavy; tol=1e-6, levels=false); E.cg.most = 5000; solve(E); r, q = E.C.r, E.C.q; miss(f) = (D = zeros(length(E.cg.d)); BR.rowsw!(D, E.cg, E.W, f .- E.cg.f, 1); sqrt(c * BR.energy(E.cg, r, q, D, 1)))
                G = ready(1, heavy); S = G.cg; L = S.levels; fill!(G.C.x, NaN); fill!(G.C.u, NaN); fill!(S.p, NaN); fill!(L.p, NaN); fill!(L.Sp, NaN); @test solve(G); f, U, e, R_ = copy(S.f), copy(S.U), copy(S.e), copy(S.R)      # it sees no state, nor what an earlier solve left
                n_[1] += 1; n_[2] += L.why !== :none; n_[3] += L.again; n_[4] += any(!isempty, S.P.Y); n_[5] += BR.capped(S.P) > 0; n_[6] += any(!=(0), G.W.h); w[1] = max(w[1], miss(f)); L.why === :none && (w[2] = max(w[2], sqrt(L.error)))
                BR.fresh!(S, G.C, G.W, G.S.k, kap); @test S.U == U && S.e == e && S.R == R_; H = ready(3, heavy); solve(H); @test H.cg.f == f && H.cg.R == R_ && solve(G) && S.f == f
                O = ready(2, heavy; levels=false); solve(O); w[3] = max(w[3], miss(O.cg.f)); heavy == 0 || continue
                Z = ready(2, 0.0; tol=1e-5); solve(Z); w[4] = max(w[4], miss(Z.cg.f))
                L.again = 0; keep = copy(L.on); empty!(L.on); @test solve(G); @test L.why === :none || (L.falls[L.why] >= 1 && S.f == O.cg.f); w[5] += L.why !== :none; @test miss(S.f) < 1; append!(L.on, keep)      # products with a wrong S (the steps do not answer): the true residual shows it (what is taken has an error within tol), and in the end the other solver answers
                S.most = 2; fails = S.fails; a = L.falls[:most]; solve(G); O.cg.most = 2; solve(O); @test L.why === :most && L.falls[:most] == a + 1 && S.fails == fails + 1 && S.f == O.cg.f && S.its == 4
            end
            run(nt) = (H = make(nt); for _ in 1:8; BR.step!(H); end; (BR.coordinates(H.C), H.accepted)); @test run(1) == run(3)
            !tiny && dense == 48 && haskey(kw, :zsums) && let      # the slow directions of the solve: the smallest Ritz value against the smallest eigenvalue of the preconditioned matrix by dense algebra
                pick(nt) = (H = make(nt; tol=1e-9); (H, BR.slow_stores(H; rounds=1, below=1.5))); (G, q1), (_, q3) = pick(1), pick(3); S = G.cg; K = S.P; L = S.levels; B = K.coarse; N = length(L.b); A = zeros(N, N); V = zeros(N, N); y, Sy, w_, b = (zeros(size(L.b)) for _ in 1:4)
                for j in 1:N; fill!(b, 0.0); b[j] = 1; BR.times_S!(Sy, b, L, S, G.C); A[:, j] .= vec(Sy); BR.block_answers!((q, t, v) -> (y[q, t] = v), (q, t) -> b[q, t], K, G.C); BR.times_S!(Sy, y, L, S, G.C); BR.coarse_answer!(w_, B, L.ring, G.C, b, Sy); V[:, j] .= vec(y) .+ vec(w_); end
                low = c * minimum(real, eigvals(V * A)); @printf("   slow directions: smallest value %.6g, by dense algebra %.6g; %d vectors, shares %s\n", q1.least, low, q1.seen, join(round.(q1.shares; digits=2), " ")); @test abs(q1.least / low - 1) < 1e-3; @test q1.stores == q3.stores && q1.shares ≈ q3.shares && q1.seen > 0 && sum(q1.shares) ≈ 1 && sort(q1.stores) == 1:5
            end
            end
        end
        @printf("   on the levels alone: %d solves, %d left to the other solver, %d further starts, %d with full answers, %d with capped limits, %d with walls; error for tol 0.5: %.2g, by the repair step %.2g, on all coordinates %.2g; for 1e-5: %.1e; with a wrong S %d of %d fell back\n", n_..., w[1:4]..., w[5], n_[1] ÷ 3); @test w[1] < 1 && w[4] < 1e-4 && w[5] > 0 && all(n_[4:6] .> 0)
    end

    @testset "volumetric centre: closed forms, leverages, prices, a real small system" begin
        rng = Xoshiro(3); c = [2.0, 0.5, 7.0]; corner = BR.Polytope(sparse(1.0I, 3, 3), zeros(3), c, zeros(3), 1.0); no = (; lines=BR.StoreLines[])
        at(P; kw...) = (x = fill(0.4, BR.ncoord(P)); V = BR.Centring(BR.Chain(BR.Plan(P), x; k=1, ntask=1), no; rel=0.0); (V, BR.volumetric(V, x[V.C.pl.S.perm]; kw...)))
        V, r = at(corner; probes=0, tol=1e-9); @test r.x[invperm(V.C.pl.S.perm)] ≈ 1 ./ c rtol = 1e-6                      # a corner: leverages 1, centre at the mean 1 / c
        @test r.w ≈ ones(3)
        for (W, co) in ((1.0, 1.0), (5.0, 1.0), (1.0, 8.0))      # an interval: 1/u1^3 - 1/u2^3 over 1/u1^2 + 1/u2^2 is the cost
            f(t) = (1 / t^3 - 1 / (W - t)^3) / (1 / t^2 + 1 / (W - t)^2) - co; lo, hi = 0.0, W / 2; for _ in 1:80; t = (lo + hi) / 2; f(t) > 0 ? (lo = t) : (hi = t); end
            _, r = at(BR.Polytope(sparse([1.0; -1.0;;]), [0.0, W], [co], zeros(2), 1.0); probes=0, passes=40, geo=40, tol=1e-9); @test r.x[1] ≈ lo rtol = 1e-6
        end
        P = random_box(6, 4, 0.0); x = fill(0.5, 6); V = BR.Centring(BR.Chain(BR.Plan(P), x; k=1, ntask=1), no); pl = V.C.pl; u = copy(V.C.u); A = Matrix(P.A)[pl.lperm, pl.S.perm] ./ u; Pr = A * ((A' * A) \ A')
        s = BR.leverages(V, u; probes=0); @test s ≈ diag(Pr) atol = 1e-6; @test sum(s) ≈ 6 atol = 1e-5
        z = [randn(BR.keyed(1, 5, 1 << 27, i), length(u))[pl.lperm] for i in 1:8]; @test BR.leverages(V, u; key=5) ≈ mean(abs2.(Pr * q) for q in z) atol = 1e-2      # the random solve is the projection of z
        for e in (0.35, 0.5)                               # the weights between volumetric centre and largest ellipsoid: a random solve and the fixed point against dense algebra
            B = Matrix(P.A)[pl.lperm, pl.S.perm]; proj(w, u) = (Q = w .^ (e / 2) .* B ./ u; Q * ((Q' * Q) \ Q')); w = collect(range(0.1, 1; length=length(u)))
            @test BR.leverages(V, u, w; e, key=5) ≈ mean(abs2.(proj(w, u) * q) for q in z) atol = 1e-2
            V1 = BR.Centring(BR.Chain(BR.Plan(P), x; k=1, ntask=1), no; rel=0.0, tol=1e-8); r = BR.volumetric(V1, x[pl.S.perm]; e, probes=0, passes=60, geo=60, tol=1e-9, low=0.0)
            w = ones(length(u)); for _ in 1:200; w = diag(proj(w, r.u)); end; @test r.w ≈ w rtol = 1e-5; @test sum(r.w) ≈ 6 rtol = 1e-6; @test r.p .* r.u ≈ r.w rtol = 1e-6
        end
        d = merge(small_problem(), (; c_dump=300.0)); R = BR.real_system(d); sys = R.sys; P = BR.weigh(sys, "zero"); x0 = BR.from_device(R, d.states[1], 1; inner=0.05); out = Any[]
        for D in (BR.Plan(P; order=sys.order), BR.LocalPlan(sys, P)), nt in (1, 2)
            C = BR.Chain(D, x0; k=1, ntask=nt); V = BR.Centring(C, sys; region=1, tol=1e-6, rel=0.0, lag=2); pl = C.pl; A = Matrix(P.A)[pl.lperm, pl.S.perm]; r = BR.volumetric(V, x0[pl.S.perm]; tol=1e-6, dual=1e-8)
            @test maximum(abs.(A' * r.p .- pl.bc) ./ (abs.(pl.bc) .+ abs.(A)' * r.p)) < 1e-8; @test r.p .* r.u ≈ r.w rtol = 1e-5; @test r.u ≈ A * r.x .+ pl.a0; @test V.gave == 0
            e = BR.leverages(V, r.u; probes=0); @test sum(e) ≈ length(r.x) rtol = 1e-6
            g = BR.random_weights(V, r.w; key=2); q = BR.weighted_centre(V, g, r.x, r.u, r.p; tol=0.1); @test q.ok && all(abs.(q.p .* q.u .- g) .< 0.11 .* max.(g, 0.1)); push!(out, (r.x[invperm(pl.S.perm)], g[invperm(pl.lperm)]))
        end
        @test out[1] == out[2] && out[3] == out[4]; @test out[1][1] ≈ out[3][1] rtol = 1e-5; @test out[1][2] ≈ out[3][2] rtol = 1e-4       # threads change nothing; both solves, one centre
        # a coarse space in the solves, blocks and own labels chosen on the way: the same centre, threads change nothing, and the slow direction is that of the dense matrix
        for nt in (1, 2)
            C = BR.Chain(BR.LocalPlan(sys, P), x0; k=1, ntask=nt); V = BR.Centring(C, sys; region=1, tol=1e-6, rel=0.0, lag=2, zones=1, own=2, above=1); pl = C.pl; r = BR.volumetric(V, x0[pl.S.perm]; tol=1e-6, dual=1e-8); push!(out, (r.x[invperm(pl.S.perm)], V.pick.log))
            @test V.pick.times == 2 && V.gave == 0 && !V.pick.due && V.K.coarse.r > 2; its = length(V.its); h = 1 ./ r.u .^ 2; V.pick.own = 0; V.K = BR.coarse_cheap(C, V.pick, 1); BR.matrix!(V, h); q = BR.slow_shares(V, h; below=1.5); @test length(V.its) == its && sort(q.stores) == 1:length(sys.lines) && sum(q.shares) ≈ 1
            n = length(r.x); A = Matrix(P.A)[pl.lperm, pl.S.perm]; S = A' * (h .* A); z = zeros(n); M = zeros(n, n); for j in 1:n; e = zeros(n); e[j] = 1; BR.first_guess!(z, V, e); y = copy(z); BR.approx!(z, V, e .- S * y); M[:, j] .= y .+ z; end      # the solver's whole step, start and blocks
            low = minimum(real, eigvals(M * S)); @printf("   search: slow direction %.6g, by dense algebra %.6g\n", q.least, low); @test abs(q.least / low - 1) < 1e-2
        end
        @test out[5][1] == out[6][1] && isequal(out[5][2], out[6][2]); @test out[5][1] ≈ out[3][1] rtol = 1e-5
        # limits that others imply: the solver says so over the whole polytope, and with weight 1e-9 the leverages of the rest add up to the coordinates
        on = BR.implied(R); lim(k) = findall(==(k), sys.kind); @test count(!, on) > 0
        for k in unique(sys.kind), a in lim(k)[1:(k in (:dump, :shed) ? end : min(2, end))]; keep = [b for b in eachindex(on) if on[b] && b != a]; push!(keep, a); rest = BR.Polytope(P.A[keep, :], [P.a0[keep[1:end-1]]; P.a0[a] + sys.width[a]], P.c, P.b[keep], P.beta)
            x, _ = BR.solve_lp(rest, Vector(P.A[a, :]); scale=sys.scale, rows=sys.width[keep]); @test (dot(P.A[a, :], x) + P.a0[a] > -1e-6sys.width[a]) == !on[a]; end
        V = BR.Centring(BR.Chain(BR.Plan(P; order=sys.order), x0; k=1), sys; tol=1e-6, on=(m = copy(on); m[1] = false; m)[BR.Plan(P; order=sys.order).lperm]); r = BR.volumetric(V, x0[V.C.pl.S.perm])
        @test all(r.w[.!V.on] .== 1e-9); @test sum(BR.leverages(V, r.u; probes=0)) ≈ length(r.x) rtol = 1e-6
        Rn = BR.real_system(d; burn=false); @test_throws ErrorException BR.Centring(BR.Chain(BR.LocalPlan(Rn.sys, BR.weigh(Rn.sys, "zero")), BR.from_device(Rn, d.states[1], 1; inner=0.05); k=1), Rn.sys)
    end

    @testset "starts from the centre: burning taken out, strictly inside, near the minimum" begin
        d = merge(small_problem(), (; c_dump=300.0)); Rb, Rn = BR.real_system(d), BR.real_system(d; burn=false); Pb, Pn = BR.weigh(Rb.sys, "zero"), BR.weigh(Rn.sys, "zero")
        C = BR.Chain(BR.Plan(Pb; order=Rb.sys.order), BR.from_device(Rb, d.states[1], 1; inner=0.05); k=4, seed=3); ns = length(Rb.stores)
        for _ in 1:20
            BR.step!(C, 5); x = BR.coordinates(C); y = BR.unburnt(Rn, Rb, x); @test minimum(BR.slacks(Pn, y)) > 0; a, b = BR.physical(Rb, x), BR.physical(Rn, y); part(v, k) = v[Rb.block[k]]
            @test all(part(a, k) ≈ part(b, k) for k in (:level, :shed, :unit, :flow, :linkflow)); @test all(part(b, :charge) .* part(b, :release) .== 0)
            burnt = zeros(d.N, d.T); for (i, z) in enumerate((part(b, :release) .- part(b, :charge)) .- (part(a, :release) .- part(a, :charge))); q = Rb.stores[mod1(i, ns)]; burnt[d.snode[q], fld1(i, ns)] += z; end
            @test all(>=(-1e-9), burnt) && sum(burnt) > 1; @test part(b, :dump) ≈ part(a, :dump) .+ vec(burnt)
        end
        @test_throws ErrorException BR.unburnt(Rb, Rb, zeros(BR.ncoord(Pb)))
        for e in (nothing, 0.35)
            q, q2, qn = BR.centre_start(Rb, 1; e, region=1, ntask=1), BR.centre_start(Rb, 1; e, region=1, ntask=2), BR.centre_start(Rn, 1; e, region=1, ntask=1); @test q.x == q2.x && qn.x == BR.unburnt(Rn, Rb, q.x); @test q.gave == 0; @test length(q.steps) == (e === nothing ? 1 : 9)
            @test minimum(BR.slacks(Pn, qn.x)) > 0
            qo = BR.centre_start(Rn, 1; e, own=true, region=1); @test qo.gave == 0 && minimum(BR.slacks(Pn, qo.x)) > 0
            Fo = BR.obs_matrix(Rn.sys, length(qo.x)); @test Matrix(Fo) == reduce(hcat, [BR.dense(q.second, length(qo.x)) for q in Rn.sys.obs])
            names, G = BR.contrasts(Rn, 1:length(d.cuts)); @test all(G[:, j] == BR.dense(Rn.sys.obs[findfirst(z -> z.first == names[j], Rn.sys.obs)].second, size(G, 1)) for j in 1:2); at(side) = (z = BR.centre_start(Rn, 1; side, cost=BR.pushed(Rn, side, G[:, 3:3], [abs(G[:, 3]' * qo.x) / 100]; D=1.0), e, own=true, region=1); minimum(BR.slacks(Pn, z.x)) > 0 ? G[:, 3]' * z.x : NaN)
            @test BR.pushed(Rn, 1, G, ones(size(G, 2))) == BR.pushed(Rn, 1, G, ones(size(G, 2)); signs=ones(Int, size(G, 2))) != BR.pushed(Rn, 1, G, ones(size(G, 2)); signs=[1; fill(-1, size(G, 2) - 1)])
            @test at(-1) < G[:, 3]' * qo.x < at(1); e === nothing || continue      # the contrast that is tilted moves to its side (the minimum of cost - theta g: g grows with theta)
            u = BR.slacks(Pb, q.x); A = Matrix(Pb.A) ./ u; g = Pb.beta .* Pb.c .- vec(sum(A; dims=1)); @test sqrt(dot(g, (A' * A) \ g)) < 0.3 * sqrt(length(u))      # Newton decrement: the products are within 0.3 of 1
        end
    end

    @testset "signs of the pushed contrasts" begin
        rng = Xoshiro(5); low(K, s) = minimum(s .* (K * s)); @test BR.push_signs(Matrix(1.0I, 4, 4)) == (ones(Int, 4), ones(4))
        @test BR.push_signs([1 -0.4 0; -0.4 1 0; 0 0 1.0])[1] == [1, -1, 1]; @test BR.push_signs([1 0.4; 0.4 1])[1] == [1, 1]
        for n in (2, 5, 7), _ in 1:5
            B = randn(rng, n, n + 2); K = B * B'; K ./= sqrt.(diag(K)) .* sqrt.(diag(K))'; s, r = BR.push_signs(K)
            @test s[1] == 1 && r ≈ s .* (K * s) && low(K, s) ≈ maximum(low(K, collect(z)) for z in Iterators.product(fill((-1, 1), n)...)) && low(K, s) >= low(K, ones(n))
        end
    end

    @testset "dispatch and capacities together: matrix, preconditioner, blocks, centre, cost against HiGHS" begin
        d = small_free(); F = BR.free_system(d); P = F.P; n, m, k = BR.ncoord(P), BR.nlimit(P), length(F.caps); D = Matrix(P.A); rng = Xoshiro(2); w = zeros(5)
        # the polytope at other capacities is the dispatch polytope of a system with these capacities, and so is the cost
        c = [q.lo + 0.3 * (q.hi - q.lo) for q in F.caps]; G = BR.free_system(d; start=0.3); x = [randn(rng, n - k); c]; @test D * x .+ P.a0 ≈ G.P.A * x .+ G.P.a0 rtol = 1e-12; @test BR.total_cost(F, x) ≈ BR.total_cost(G, x) rtol = 1e-12
        @test BR.capacities(F, x) == c; @test minimum(P.A * F.x0 .+ P.a0) > 0
        for region in (99, 1), separate in (false, true)
            V = BR.Joint(F; region, separate, ntask=2); A = D[V.pl.lperm, V.pl.S.perm]; h = exp.(3 .* randn(rng, m)); BR.matrix!(V, h); M = A' * (h .* A); lp = V.K.lp
            y, z, v = randn(rng, n), zeros(n), zeros(m); BR.rows!(v, V.B, y, 2); BR.columns!(z, V.B, h .* v, 2); w[1] = max(w[1], maximum(abs.(z .- M * y) ./ (abs.(A)' * (h .* (abs.(A) * abs.(y))))))
            Q = zeros(n, n); for j in 1:n; e = zeros(n); e[j] = 1; BR.approx!(z, V, e); Q[:, j] .= z; end; s = sqrt.(diag(M)); Qs = s .* Q .* s'; w[2] = max(w[2], maximum(abs, Qs .- Qs') / maximum(abs, Qs)); @test minimum(eigvals(Symmetric(Qs))) > 0; @test V.lost == 0
            region == 99 && !separate && (w[3] = maximum(abs, eigvals(Symmetric(cholesky(Symmetric(M ./ s ./ s')).U * Symmetric(Qs) * cholesky(Symmetric(M ./ s ./ s')).U')) .- 1))
            # levels and capacities: the inverse of whole principal blocks of the matrix with the steps' own coordinates eliminated
            lev(q) = [BR.level_at(lp, q, t) for t in 1:lp.T]; sets = Vector{Int}[]; for (B, r) in zip(V.blocks, V.K.regions); l = reduce(vcat, lev.(V.K.stores[r.o+1:r.o+r.tree.b])); append!(sets, separate ? [l, n - k .+ B.caps] : [[l; n - k .+ B.caps]]); end
            b = reduce(vcat, sets); @test length(sets) == (region == 99 ? 1 : 3) * (separate ? 2 : 1); i = setdiff(1:n, b); E = zeros(n, n); E[b, b] .= M[b, b] .- M[b, i] * (Symmetric(M[i, i]) \ M[i, b])
            I0 = zeros(n, n); for q in sets; I0[q, q] .= inv(Symmetric(E[q, q])); end; w[4] = max(w[4], maximum(abs, s[b] .* (Q[b, b] .- I0[b, b]) .* s[b]') / maximum(abs, Qs))
        end
        # the coarse space of the levels on top of the blocks: a symmetric positive part more, of one direction per label and step; the same bits with any number of threads; the same centre
        wz = zeros(2); for zones in (1, 2), tiny in (false, true)
            h = exp.(3 .* randn(rng, m)); whole(; o...) = (V = BR.Joint(F; region=1, tiny, o...); BR.matrix!(V, h); Q = zeros(n, n); z = zeros(n); for j in 1:n; BR.approx!(z, V, collect(1.0I[1:n, j])); Q[:, j] .= z; end; (Q, V))
            (Q0, V0), (Q1, V1), (Q2, _) = whole(ntask=2), whole(; zones, split=true, few=2, ntask=2), whole(; zones, split=true, few=2, ntask=1); @test Q1 == Q2; A = D[V1.pl.lperm, V1.pl.S.perm]; s = sqrt.(vec(sum(h .* A .^ 2; dims=1)))
            Qs = s .* Q1 .* s'; more = s .* (Q1 .- Q0) .* s'; top = maximum(abs, Qs); wz[1] = max(wz[1], maximum(abs, Qs .- Qs') / top); e = eigvals(Symmetric((more .+ more') ./ 2)); most = maximum(e); wz[2] = max(wz[2], -minimum(e) / most)
            @test eigmin(Symmetric((Qs .+ Qs') ./ 2)) > 0; @test 0 < count(>(1e-8most), e) <= V1.K.coarse.r * d.T
            u0 = P.A * F.x0 .+ P.a0; r0, r1 = map((V0, V1)) do W; W = BR.Joint(F; region=1, tiny, tol=1e-9, rel=0.0, (W === V1 ? (; zones, split=true, few=2) : (;))...); pl = W.pl; r = BR.weighted_centre(W, ones(m), F.x0[pl.S.perm], u0[pl.lperm], 1 ./ u0[pl.lperm]; tol=1e-8, dual=1e-9); @test r.ok && W.gave == 0; r.u; end
            @test r0 ≈ r1 rtol = 1e-6
        end
        # projected instead of added: z = y + Q (b - M y) and the start against their formulas with dense matrices, symmetric and positive on what the start leaves, with few and with capped limits; the largest eigenvalue; the same centre
        wp = zeros(5); for zones in (1, 2), few in (2, 999), weight in (0.0, 1e8)
            h = exp.(3 .* randn(rng, m)); o = (; region=1, tiny=true); W = BR.Joint(F; o..., ntask=2); lp = W.K.lp; for t in (2, 3); weight > 0 && (h[(t-1)*lp.mx+findfirst(a -> lp.step.Ap[a+1] - lp.step.Ap[a] >= 2, 1:length(lp.step.a0))] = weight * maximum(h)); end
            dense(V; start=false) = (local G = zeros(n, n); local z = zeros(n); for j in 1:n; BR.approx!(z, V, collect(1.0I[1:n, j]); start); G[:, j] .= z; end; G); z_ = (; zones, split=true, few)
            Va, Vp, V1 = BR.Joint(F; o..., z_..., ntask=2), BR.Joint(F; o..., z_..., project=true, ntask=2), BR.Joint(F; o..., z_..., project=true, ntask=1); foreach(V -> BR.matrix!(V, h), (W, Va, Vp, V1)); A = big.(D[W.pl.lperm, W.pl.S.perm]); M = A' * (h .* A); s = 1 ./ sqrt.(diag(inv(M))); big_(X) = maximum(abs, s .* X .* s')
            P0 = dense(W); Q = dense(Va) .- P0; Pp = dense(Vp); @test Pp == dense(V1); nl = lp.nx * lp.T; H = zeros(BigFloat, n, n); H[1:nl, 1:nl] .= inv(M[1:nl, 1:nl]); S0 = dense(Vp; start=true); weight == 0 && (wp[1] = max(wp[1], big_(Pp .- (P0 .+ Q * (I - M * P0))) / big_(Pp)));      # at a weight of 1e8 M times the round-off of P0 is no reference
            wp[2] = max(wp[2], big_(S0 .- H .- Q) / big_(S0))
            U = cholesky(Symmetric(M)).U; R = U' .- M * (S0 * U'); X = R' * Pp * R; X = Float64.(X); weight == 0 && (e = eigvals(Symmetric((X .+ X') ./ 2)); wp[3] = max(wp[3], maximum(abs, X .- X') / maximum(abs, X)); wp[4] = max(wp[4], -minimum(e) / maximum(e)); @test maximum(e) < 1.5)
            weight > 0 && @test BR.capped(Vp.K) > 0; b = Float64.(A' * (sqrt.(h) .* randn(rng, m))); for V in (W, Vp); y = BR.solve(V, b; tol=0.0, rel=1e-9); r = y .- M \ b; wp[5] = max(wp[5], sqrt(abs(dot(r, M * r)) / dot(b, M \ b))); end; @test Vp.gave == 0
        end
        V = BR.Joint(F; region=1, tiny=true, zones=2, split=true, few=2, project=true, tol=1e-9, rel=0.0, lag=2); pl = V.pl; u0 = P.A * F.x0 .+ P.a0; r1 = BR.weighted_centre(V, ones(m), F.x0[pl.S.perm], u0[pl.lperm], 1 ./ u0[pl.lperm]; tol=1e-8, dual=1e-9); @test r1.ok && V.gave == 0
        V = BR.Joint(F; region=1, tiny=true, tol=1e-9, rel=0.0, lag=2); r0 = BR.weighted_centre(V, ones(m), F.x0[pl.S.perm], u0[pl.lperm], 1 ./ u0[pl.lperm]; tol=1e-8, dual=1e-9); @test r0.u ≈ r1.u rtol = 1e-6
        @printf("   projected: against its formula %.1e, the start %.1e, asymmetry on what the start leaves %.1e, smallest eigenvalue there / largest %.1e, error of tight solves %.1e\n", wp[1], wp[2], wp[3], -wp[4], wp[5]); @test all(wp .< (1e-9, 1e-6, 1e-9, 1e-9, 1e-5))
        @printf("   with a coarse space of the levels: asymmetry %.1e, smallest eigenvalue of what it adds / largest %.1e\n", wz[1], -wz[2]); @test all(wz .< 1e-8)
        # tiny rooms: in steps 2, 3 and 5 one or three limits with several coordinates at `weight` times the largest weight of the step and more. The whole P^-1 against its formula in BigFloat, in the metric of its own diagonal;
        # and U P^-1 U', M = U'U: 1 for one block, symmetric and positive. (The products M y and the diagonal of M have no digits left at these weights.)
        tw = zeros(4); caps = full = 0; levels = Set{Int}()
        for weight in (1e8, 1e10, 1e14), several in (1, 3), region in (99, 1), separate in (false, true)
            V = BR.Joint(F; region, separate, tiny=true, ntask=2); lp = V.K.lp; st = lp.step; m0 = length(st.a0); A = D[V.pl.lperm, V.pl.S.perm]; rng = Xoshiro(2); h = exp.(3 .* randn(rng, m)); shared = [a for a in 1:m0 if st.Ap[a+1] - st.Ap[a] >= 2]
            for t in (2, 3, 5); o = (t - 1) * lp.mx; top = maximum(view(h, o+1:o+m0)); for a in shuffle(rng, shared)[1:several]; h[o+a] = weight * top * exp(randn(rng)); end; end
            BR.matrix!(V, h); X = filter(!isnothing, V.K.tiny); caps += BR.capped(V.K); full += V.again; @test BR.capped(V.K) >= 2 && all(z -> all(<=(m0), z.a), X) && all(isempty, V.K.Y) && all(isempty, V.Y) && V.lost == 0 && all(z -> z.lost == 0, X)
            @test all(z -> size(z.X, 2) == length(V.K.stores) + length(V.g), X); union!(levels, q for z in X for G in z.g for (q, _) in G if q > length(V.K.stores))      # capped limits that a capacity moves
            Q = zeros(n, n); z = zeros(n); for j in 1:n; BR.approx!(z, V, collect(1.0I[1:n, j])); Q[:, j] .= z; end; B = big.(A); M = B' * (h .* B); U = cholesky(Symmetric(M)).U
            lev(q) = [BR.level_at(lp, q, t) for t in 1:lp.T]; sets = Vector{Int}[]; for (G, r) in zip(V.blocks, V.K.regions); l = reduce(vcat, lev.(V.K.stores[r.o+1:r.o+r.tree.b])); append!(sets, separate ? [l, n - k .+ G.caps] : [[l; n - k .+ G.caps]]); end
            b = reduce(vcat, sets); i = setdiff(1:n, b); R = M[i, i] \ M[i, b]; E = M[b, b] .- M[b, i] * R; ref = zeros(BigFloat, n, n); for q in sets; J = indexin(q, b); ref[q, q] .= inv(E[J, J]); end      # levels and capacities: the inverse of whole principal blocks
            I0 = ref[b, b]; ref[i, b] .= -R * I0; ref[b, i] .= ref[i, b]'; ref[i, i] .= inv(M[i, i]) .+ R * I0 * R'; e = 1 ./ sqrt.(diag(ref)); d_ = abs.(e .* (Q .- ref) .* e'); tw[1] = max(tw[1], maximum(d_[b, b])); tw[2] = max(tw[2], maximum(d_))
            Z = zeros(BigFloat, n, n); for j in 1:n; BR.approx!(z, V, Float64.(U[j, :])); Z[:, j] .= z; end; S = Float64.(U * Z); tw[3] = max(tw[3], maximum(abs, S .- S')); @test eigmin(Symmetric((S .+ S') ./ 2)) > 0.1; region == 99 && !separate && (tw[4] = max(tw[4], opnorm(S - I)))
        end
        @test full > 0 && !isempty(levels)                     # some joint blocks came from the full answers with capped weights, and some capped limits are moved by capacities
        @printf("   with capped limits (%d, %d joint blocks from full answers): blocks against BigFloat %.1e, the whole P^-1 %.1e, P^-1 symmetric to %.1e, one block P^-1 M = 1 to %.1e, in the metric of the matrix\n", caps, full, tw...); @test all(tw .< 1e-6)
        # the centre: against Newton steps with dense algebra in BigFloat; threads change nothing; bounds of the cost, and the optimum by HiGHS
        out = map(((99, false, 1, false), (1, false, 1, false), (1, false, 2, false), (1, true, 2, false), (1, false, 1, true), (1, false, 2, true))) do (region, separate, ntask, tiny)
            V = BR.Joint(F; region, separate, ntask, tiny, tol=1e-9, rel=0.0, lag=2); pl = V.pl; r = BR.weighted_centre(V, ones(m), F.x0[pl.S.perm], (P.A*F.x0.+P.a0)[pl.lperm], 1 ./ (P.A*F.x0.+P.a0)[pl.lperm]; tol=1e-8, dual=1e-9); @test r.ok && V.gave == 0
            (x=r.x[invperm(pl.S.perm)], p=r.p[invperm(pl.lperm)], u=r.u[invperm(pl.lperm)])
        end
        @test out[2] == out[3] && out[5] == out[6]; Db, bc = big.(D), big(P.beta) .* big.(P.c); x = big.(out[1].x); step = big(1.0)
        for _ in 1:6; u = Db * x .+ big.(P.a0); g = bc .- Db' * (1 ./ u); y = (Db' * (Db ./ u .^ 2)) \ g; step = sqrt(dot(g, y)); x .-= y; end; @test step < 1e-30
        u = Db * x .+ big.(P.a0); for r in out; w[5] = max(w[5], Float64(maximum(abs, r.u ./ u .- 1))); end
        z, _ = BR.solve_lp(P, P.c; scale=F.scale, rows=F.width); best = BR.total_cost(F, z); cost = BR.total_cost(F, Float64.(x)); low = cost - m / P.beta; @test low < best < cost
        F2 = BR.free_system(d; factor=1e4); cold, warm = map((false, true)) do tiny
            V = BR.Joint(F2; tiny, tol=1e-6, rel=0.0); pl = V.pl; u0 = (P.A*F.x0.+P.a0)[pl.lperm]; r = BR.weighted_centre(V, ones(m), F.x0[pl.S.perm], u0, 1 ./ u0; tol=0.01); c = BR.total_cost(F2, r.x[invperm(pl.S.perm)]); @test r.ok && best < c < best + 1.02m / F2.P.beta; c
        end
        @test abs(cold - warm) < 0.02n / F2.P.beta
        @printf("   dispatch and capacities (%d coordinates, %d capacities, %d limits): products %.1e, P^-1 symmetric to %.1e, one block P^-1 M = 1 to %.1e, blocks against the dense eliminated matrix %.1e, centre against BigFloat %.1e; cost above HiGHS / (coordinates / beta) %.2f, at 1e4 beta %.2f\n", n, k, m, w..., (cost - best) / (n / P.beta), (cold - best) / (n / F2.P.beta))
        @test all(w .< (1e-13, 1e-9, 1e-6, 1e-6, 1e-6))
    end

    @testset "moving capacities: constants, prices against finite differences, the jump, reflection, a step back, restart, threads" begin
        d = merge(small_free(), (; c_dump=300.0)); caps = BR.free_caps(d); nk = length(caps); lo, hi = [q.lo for q in caps], [q.hi for q in caps]; c0, c1 = lo .+ 0.5 .* (hi .- lo), lo .+ 0.3 .* (hi .- lo); rng = Xoshiro(6); w = zeros(7)
        for burn in (true, false)                          # the constants and the cost at other capacities: a system built there
            F, G = BR.free_dispatch(d, c0; burn), BR.free_dispatch(d, c1; burn); @test BR.constants!(copy(F.a00), F, c1) ≈ G.R.sys.P.a0 rtol = 1e-12; x = 100 .* randn(rng, BR.ncoord(F.R.sys.P)); @test BR.total_cost(F, x, c1) ≈ BR.total_cost(G, x, c1) rtol = 1e-11
            @test G.R.sys.P.A == F.R.sys.P.A && G.R.sys.P.c == F.R.sys.P.c && [s.kink for s in G.R.sys.lines] == [s.kink for s in F.R.sys.lines]      # nothing else knows them
        end
        B = BR.free_system(d); @test [q.carrier for q in B.caps] == [q.carrier for q in caps] && BR.capacities(B, B.x0) ≈ c0; @test BR.free_dispatch(d, c0).K ≈ B.P.c[end-nk+1:end]
        F = BR.free_dispatch(d, c0); x0 = BR.unburnt(F.R, B.R, B.x0[1:end-nk]); make(; ntask=2, region=1, kw...) = BR.LongSteps(F, c0, x0; k=20, alpha=0.7, r=1e-2, learn=10, region, ntask, kw...)
        # a round's prices: from the Gaussian's mean by dense algebra, and the noise by its formula; the mean's price sums: minus the slope of the smallest value of the exponent in the capacities
        L = make(tol=1e-8); BR.force!(L, c0); G = L.G; C = G.C; pl = C.pl; m, n = length(C.u), length(C.x); L.calm, seen = 0, 0; k, kap = 20.0, 1.7 / 0.3
        for i in 1:6
            BR.price_round!(L); S = G.cg; W = G.W; on = findall(!=(0.0), W.h); seen += length(on); A = big.([Matrix(pl.P.A)[pl.lperm, pl.S.perm]; [q == W.j[a] ? 1.0 : q == W.i[a] ? -1.0 : 0.0 for a in on, q in 1:n]]); h = big.([C.r ./ sqrt(k); W.h[on] ./ sqrt(k)])      # walls: signed
            a0 = big.([pl.a0; [-W.inflow[a] - sign(W.h[a]) * W.s[a] for a in on]]); one_ = sqrt(big(k)); bc = big.(pl.bc)      # a wall: h and the distance both signed; the exponent: bc.x + |one - h u|^2 / 2
            low(a0) = (x = (A' * (h .^ 2 .* A)) \ (A' * (h .* (one_ .- h .* a0)) .- bc); (dot(bc, x) + sum(abs2, one_ .- h .* (A * x .+ a0)) / 2, h .* (one_ .- h .* (A * x .+ a0))))
            _, lam = low(a0); z = zeros(m + length(W.h)); BR.normals!(z, C, C.round, (1 << 28) + 1); v = big.([z[1:m]; z[m .+ on]]); v .-= h .* (A * ((A' * (h .^ 2 .* A)) \ (A' * (h .* v)))); own = lam .+ h .* v ./ sqrt(big(kap)); e = [S.e[1:m]; S.e[m .+ on] .* sign.(W.h[on])] ./ 2
            w[1] = max(w[1], Float64(maximum(abs.(e .- own) ./ (abs.(own) .+ h)))); lp(v) = (y = zeros(m); y[pl.lperm] .= Float64.(v[1:m]); y); s, = BR.price_sums(F, lp(lam), c0); sc = zeros(nk)
            for j in 1:nk; e1 = zeros(nk); e1[j] = 1; H = [big.(BR.constants!(zeros(m), F, e1))[pl.lperm]; zeros(BigFloat, length(on))]; q = big(1e-6); s1 = -(low(a0 .+ q .* H)[1] - low(a0 .- q .* H)[1]) / 2q; w[2] = max(w[2], Float64(abs(s1 - s[j]) / dot(abs.(H), abs.(lam)))); end
        end
        @test seen > 0
        a = zeros(m); a[F.parts[3][1][1][:, 2]] .= [5.0, -3.0]; s, cut, hit = BR.price_sums(F, a, c0; big=1.5); g = d.free.gens[3].avail[2]; @test BR.price_sums(F, -a, c0; big=1.5)[1:2] == (-s, -cut); @test BR.price_sums(F, a, c0; big=1.5, small=3 * c0[3] * g)[1][3] ≈ 2g; @test size(F.parts[3][1][1], 1) == 2; @test s[3] ≈ 1.5 * d.free.gens[3].avail[2]; @test cut[3] ≈ 0.5 * d.free.gens[3].avail[2]; @test sum(hit) == 1      # the two branches of a dump as one price
        # the centre after a jump: that of a solve from scratch at the new capacities; its prices against finite differences of its value
        tight = (; stop=1e-9, acc=1e-12, relax=0); L = make(; tight...); BR.jump!(L, c1); F1 = BR.free_dispatch(d, c1); B1 = BR.free_system(d; start=0.3); L1 = BR.LongSteps(F1, c1, BR.unburnt(F1.R, B1.R, B1.x0[1:end-nk]); k=20, region=1, tight...); BR.jump!(L1, c1); w[3] = maximum(abs, L.u ./ L1.u .- 1)
        val(L) = dot(big.(pl.bc), big.(L.x)) - sum(log.(big.(L.u))); BR.force!(L, c1); f = (L.force .- 1) ./ c1 ./ L.r .+ pl.P.beta .* F.K; for j in 1:nk; e1 = zeros(nk); e1[j] = 0.02; BR.jump!(L, c1 .+ e1); a = val(L); BR.jump!(L, c1 .- e1); b = val(L); w[4] = max(w[4], abs(Float64(-(a - b) / 0.04) / f[j] - 1)); end
        # reflection, and steps back: without noise, the velocity turned round, forces from the centre's prices
        c, v = [-1.0, 5.0, 12.0, 23.0], ones(4); BR.reflect!(c, v, zeros(4), fill(10.0, 4)); @test c == [1.0, 5.0, 8.0, 3.0] && v == [-1.0, 1.0, -1.0, 1.0]
        L = make(; tight..., eps=0.5); BR.force!(L, c0); L.sig .= log.(L.hi ./ L.lo) ./ 3; a = copy(L.kap); L.v .= [1.5, -1, 1.5, 1, -1, -1.5, 1]; b = copy(L.v); L.learn = 0; for _ in 1:6; BR.capacity_step!(L; noise=false); end; far = maximum(abs.(log.(L.kap ./ a))); turned = any(sign.(L.v) .!= sign.(b)); L.v .*= -1
        for _ in 1:6; BR.capacity_step!(L; noise=false); end; w[5] = maximum(abs.(log.(L.kap ./ a))); w[6] = maximum(abs, L.v .+ b); @test far > 0.1 && turned
        # the coordinate that is log kappa near zero and kappa above w, and a width of its own for the sum of the gas capacities
        ws = [10.0^z for z in range(0, 4; length=nk)]; cs = lo .+ [1e-4, 0.01, 0.1, 0.3, 0.5, 0.9, 0.99][mod1.(1:nk, 7)] .* (hi .- lo); z = BR.place(ws, cs); @test BR.capacity(ws, z) ≈ cs rtol = 1e-10; f0 = randn(rng, nk); H(z) = (c = big.(z); [log(1 + exp(c[i] / ws[i])) * ws[i] for i in 1:nk])
        logd(z) = (c = H(z); sum(f0 .* c) + sum(z .- log.(exp.(z)) .+ log.(1 .- exp.(-c ./ ws)))); fd = [(e = zeros(BigFloat, nk); e[j] = 1e-6 * ws[j]; Float64((logd(big.(z) .+ e) - logd(big.(z) .- e)) / 2e[j])) for j in 1:nk]; @test BR.on_place(ws, cs, f0) ≈ fd rtol = 1e-6
        L = make(; tight..., eps=0.5, w=ws); D = 0.2 .* (BR.place(ws, L.hi) .- BR.place(ws, L.lo)); kind = caps[1].carrier; ag = [Float64(q.carrier == kind) for q in caps]; BR.set_widths!(L, D, kind, 0.1 * norm(D .* ag)); v, f = randn(rng, nk), randn(rng, nk); @test L.rho ≈ 0.1
        @test dot(ag, BR.stride_(L, v)) ≈ L.rho * norm(D .* ag) * dot(L.q, v); @test dot(BR.pull(L, f), v) ≈ dot(f, BR.stride_(L, v))
        q1, r1 = copy(L.q), L.rho; BR.set_widths!(L, D, q1, r1); @test L.q == q1 && L.rho == r1; @test BR.stride_(L, v) ≈ D .* (v .- 0.9 .* dot(q1, v) .* q1) rtol = 1e-9; @test_throws ErrorException BR.set_widths!(L, D, 2 .* q1, r1)
        # the steep direction from forces and positions alone: a planted one is found, from two runs with other means; the width balances spread and frequency
        qp = normalize(randn(rng, nk)); Dp = 10.0 .^ range(0, 3; length=nk); Hs = I + 399 .* qp * qp'; A_ = cholesky(Symmetric(inv(Hs))).L; runs = map((0.0, 5.0)) do m; local z, F; z = A_ * randn(rng, nk, 20000); F = -(Hs * z); no = fill(2.0, nk, 20000) ./ Dp .^ 2; (; Z=Dp .* (z .+ m), F=F ./ Dp .+ sqrt.(no) .* randn(rng, nk, 20000) .+ m, N=no); end
        sd = BR.stiff_direction(runs, Dp); @test abs(dot(sd.q, qp)) > 0.999; @test sd.freq ≈ 20 rtol = 0.02; @test sd.spread ≈ 1 / 20 rtol = 0.02; @test sd.rho ≈ 1 / 20 rtol = 0.02; @test sd.values[2] ≈ 1 rtol = 0.1
        for part in (0.0, 0.1), w0 in (ws, Float64[])      # six steps and back, through reflections
            L = make(; tight..., eps=0.5, w=w0); D = 0.2 .* (BR.place(w0, L.hi) .- BR.place(w0, L.lo)); BR.set_widths!(L, D, kind, part * norm(D .* ag)); BR.force!(L, c0); L.learn = 0; a = copy(L.kap); L.v .= [1.5, -1, 1.5, 1, -1, -1.5, 1]; b = copy(L.v)
            y = BR.place(w0, a); q = copy(L.v); BR.drift!(L, y, 20.0); @test norm(L.v) ≈ norm(q) && all(BR.place(w0, L.lo) .<= y .<= BR.place(w0, L.hi)); L.v .*= -1; BR.drift!(L, y, 20.0); @test BR.capacity(w0, y) ≈ a rtol = 1e-7; L.v .= b      # many reflections, and back
            for _ in 1:6; BR.capacity_step!(L; noise=false); end; far = maximum(abs.(L.kap .- a) ./ (hi .- lo)); L.v .*= -1; for _ in 1:6; BR.capacity_step!(L; noise=false); end; @test far > 0.1 && maximum(abs.(L.kap .- a) ./ (hi .- lo)) < 1e-5 && maximum(abs, L.v .+ b) < 1e-4
        end
        one_(rho1) = (L = make(calm=1, learn=0, w=Float64[]); s = copy(L.sig); rho1 && (BR.set_widths!(L, s, kind, norm(s .* ag))); BR.force!(L, c0); for _ in 1:4; BR.capacity_step!(L); end; L.kap); @test one_(true) ≈ one_(false) rtol = 1e-9      # a sum with the width it has anyway changes nothing
        # threads and restart, bit by bit, widths learned on the way
        pl_(L) = L.G.C.pl; L = make(along=true); BR.force!(L, c0); C = L.G.C; x, u, s, su = copy(L.x), copy(L.u), copy(C.x), copy(C.u); BR.jump!(L, c1); th = BR.move_along!(L, x, u); @test 0 < th <= 1 && C.x ≈ L.x .+ th .* (s .- x); @test minimum(C.u) > 0; @test C.u ≈ BR.slack!(similar(C.u), pl_(L), C.x) rtol = 1e-9
        run(nt, cut, on=true, side=0) = (L = make(ntask=nt, along=on, calm=1); BR.force!(L, c0); for i in 1:12; i == cut && (s = deepcopy(BR.state(L)); L = make(ntask=nt, along=on, calm=1); BR.restore!(L, s)); BR.capacity_step!(L); side > 0 && i % side == 0 && push!(chk, BR.side_check!(L; rounds=20)); end; (BR.state(L), copy(L.G.z), L.G.accepted)); chk = []; s1 = run(1, 0)[1]; @test s1 == run(3, 0)[1] == run(2, 6)[1] == run(2, 12)[1]; @test run(1, 0, false)[1] == run(2, 7, false)[1];
        for on in (true, false); @test run(2, 0, on) == run(2, 0, on, 3) && run(2, 0, on)[1] == run(1, 7, on, 3)[1] == run(3, 6, on, 3)[1]; a = chk[end-3:end]; @test chk[end-7:end-4] == a == chk[end-11:end-8]; @test all(c -> all(isfinite, c.b) && all(c.se .> 0), a); end      # side checks leave no trace, nor does a restart in them
        @test s1.sig != make().sig && all(max.(lo, 0.1) .<= s1.kap .<= hi)
        w[7] = maximum(abs, s1.v)
        @printf("   moving capacities: a round's prices against the Gaussian's mean and the formula of their noise %.1e, slopes in the capacities %.1e; centre after a jump against one from scratch %.1e, its prices %.1e; six steps and back: logarithms of the capacities %.1e, velocities %.1e\n", w[1:6]...); @test all(w .< (1e-5, 1e-6, 1e-5, 1e-3, 1e-5, 1e-4, 10))
    end

    @testset "a problem from a data file: against the energy model, at other capacities, a state inside" begin
        rng = Xoshiro(5); N = 6; at = [1, 2, 3, 4, 5, 6]; f(m, a, b) = a .+ (b - a) .* rand(rng, m); wind = [2, 4, 5]; day(a, b) = Float32.(a .+ (b - a) .* rand(rng, 1, 8760, 2))
        table(bus, car, free, k, bar, mc) = Dict{Symbol,Any}(:bus => bus, :carrier => fill(car, length(bus)), :invest => fill(free, length(bus)), :k => k, :kbar => bar, :mc => mc, :capex => f(length(bus), 4e4, 9e4)); join_(a...) = Dict{Symbol,Any}(k => reduce(vcat, [z[k] for z in a]) for k in keys(a[1]))
        gen = join_(table(wind, "onwind", 1.0, zeros(3), f(3, 100, 900), f(3, 0, 1)), table([1, 3], "solar", 0.0, f(2, 100, 200), f(2, 300, 400), f(2, 0, 1)), table(at, "gas", 1.0, zeros(6), f(6, 500, 900), f(6, 100, 160)), table([6], "ror", 0.0, [40.0], [40.0], [0.1])); gen[:avail] = [ones(11); 0.4]; gen[:ef] = f(12, 0, 0.3)
        stor = join_(table(at, "battery", 1.0, zeros(6), f(6, 100, 300), zeros(6)), table([2, 5], "hydro", 0.0, [50.0, 9.0], [50.0, 9.0], zeros(2)), table([1], "PHS", 0.0, [70.0], [70.0], [0.0])); stor[:hours] = [fill(6.0, 6); 2000.0; 900.0; 40.0]; stor[:eta_in] = [fill(0.9, 6); 0.0; 0.0; 0.8]; stor[:eta_out] = fill(0.9, 9); stor[:inflow] = [zeros(6); 0.3; 0.3; 0.0]
        weather = Dict{Symbol,Tuple{Vector{Int},Array{Float32,3}}}(:load => (at, 200 .* reduce(vcat, [day(0.5, 1.5) for _ in at])), :onwind => (wind, reduce(vcat, [day(-0.1, 1.05) for _ in wind])), :solar => ([1, 3], reduce(vcat, [day(0, 0.4) for _ in 1:2])))
        ML = ESMSampling; ML.completion_keys!(gen); sys = ML.System(N, string.(at), ["A", "A", "A", "B", "B", "C"], zeros(N), zeros(N), [1, 2, 3, 4, 1], [2, 3, 4, 5, 3], f(5, 1, 3), f(5, 100, 200), [5], [6], [80.0], gen, stor, weather, [2012, 2013], zeros(5), [1.0], Dict{Symbol,Any}(), 100.0)
        cfg = ML.Config(; data="", levels=[(3, 24), (6, 24)], weather_year=2013, co2_price=150.0); d = series_problem(sys, cfg); E = ML.energy_model(cfg, sys); W = ML.datamapped(E, ML.historical_weather(E, ML.Layout(E.vspecs, 6, 24), 2013)); w = 0.0; un = [(g, i) for g in E.gens if g.vf > 0 for i in eachindex(g.bus)]
        @test (d.unode, d.ucar, d.mc, d.gav) == ([g.bus[i] for (g, i) in un], [g.carrier for (g, _) in un], [g.mc[i] for (g, i) in un], [g.avail[i] for (g, i) in un]); st = [(s, i) for s in E.stors for i in eachindex(s.bus)]; @test (d.snode, d.scar, d.h, d.qt) == ([s.bus[i] for (s, i) in st], [s.carrier for (s, _) in st], [s.hours[i] for (s, i) in st], [s.qt[i] for (s, i) in st])
        fr = [(g, i) for g in E.gens if g.kf > 0 for i in eachindex(g.bus)]; @test [(z.carrier, z.node, z.hi, z.cost, z.mc) for z in d.free.gens] == [(g.carrier, g.bus[i], E.kspecs[g.kf].hi[i], g.capex[i], g.mc[i]) for (g, i) in fr]; @test all(z.avail == (g.wf > 0 ? W[g.wf][i, :] : ones(365)) for (z, (g, i)) in zip(d.free.gens, fr)); @test [(z.node, z.store) for z in d.free.stores] == [(n, n) for n in at]
        c = [q.lo + (0.1 + 0.8rand(rng)) * (q.hi - q.lo) for q in BR.free_caps(d)]; p = BR.fixed_problem(d, c); net = copy(W[1]); cost = 0.0      # load less renewables and their cost, straight from the energy model
        for g in E.gens; g.wf > 0 || continue; for (i, n) in enumerate(g.bus); k = g.kf > 0 ? c[findfirst(z -> (z.carrier, z.node) == (g.carrier, n), d.free.gens)] : g.kfix[i]; net[n, :] .-= k .* W[g.wf][i, :]; cost += 24 * g.mc[i] * k * sum(W[g.wf][i, :]); end; end
        @test p.dnet[1, :, :] ≈ net' rtol = 1e-13; @test all(≈(cost), p.cren); @test p.Acap[end] == 40.0 * 0.4 && p.obsq == [7, 8, 9] && p.pairs == [(7, 2, 2), (8, 5, 5), (9, 1, 1)]
        @test d.cuts[1] == ([1, 2, 3, 4, 5], [6]) || sort(vcat(d.cuts[1]...)) == at; @test length(d.cuts) == 14 && all(isempty(intersect(A, B)) for (A, B) in d.cuts) && all(!=(0), d.phi) && allequal(d.phi[1:3]) && d.phi[1] == -d.phi[6]
        for burn in (true, false); R = BR.real_system(p; burn); @test minimum(BR.slacks(R.sys.P, BR.from_device(R, p.states[1], 1; inner=0.02))) > 0; end; @test_throws ErrorException series_problem(sys, ML.Config(; data="", levels=[(6, 24)], weather_year=1999)); @test BR.free_system(d).P.beta ≈ cfg.beta_v
    end
    @testset "threads" begin
        sys = BR.meshed(36, 6; every=6); x0 = BR.references(sys).starts[1]; pl = BR.Plan(BR.weigh(sys, "level"); order=sys.order)
        run(nt, store, rounds) = (C = BR.Chain(pl, x0; k=4 .* pl.P.b, seed=5, store, ntask=nt); for _ in 1:rounds; BR.step!(C, 1); end; BR.coordinates(C))
        @test run(1, false, 12) == run(3, false, 12) == run(4, false, 12) && run(1, true, 12) == run(3, true, 12)
        @test isapprox(run(1, false, 1), run(1, true, 1); rtol=1e-9)      # directions in blocks against one by one: other round-off, which grows with the rounds
    end
end
