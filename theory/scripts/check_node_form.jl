# 33 §33.8, Lemma 118: limits of a step whose rows over the coordinates are multiples of one vector o act as ONE limit on o'x plus a small form in the stores alone. So the stores act on a step by one number per such group (a node), and a step's half solves are
# needed once per group, not once per store. Counts (pattern), and the digits of the product F d: as built, and by groups, against 200 bits. One real state, a random round, every EVERY-th step.
#   julia --project=. -t 32 theory/scripts/check_node_form.jl PROBLEM.jls RECORD.jls [zones=16] [thin=Z,KW] [every=20] [steps=8760: for the counts]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics, Random; const BR = Barrier; BLAS.set_num_threads(1)
"groups of the limits of a step that stores and coordinates share: (first limit, its row the measure; limits, factors)"
function groups(st, g, m0)
    D = Dict{Any,Int}(); G = Vector{Tuple{Int,Float64}}[]; seen = Set{Int}(); for l in g, (a, _) in l; a <= m0 && push!(seen, a); end
    for a in sort!(collect(seen)); J = st.Ap[a]:st.Ap[a+1]-1; f = st.Av[J[1]]; key = (st.Ai[J], round.(st.Av[J] ./ f; sigdigits=11)); k = get!(() -> (push!(G, []); length(G)), D, key); push!(G[k], (a, f)); end
    return [[(a, f / l[1][2]) for (a, f) in l] for l in G]      # rows = factor times the row of the first
end
"factor and solve on the pattern of L, any number type"
function chol(S, A, W, st, m0, ::Type{F}) where F
    n = length(S.parent); L = zeros(F, length(S.Li)); at = [Dict(S.Li[p] => p for p in S.Lp[j]:S.Lp[j+1]-1) for j in 1:n]
    for a in 1:m0; W[a] == 0 && continue; J = st.Ap[a]:st.Ap[a+1]-1; for p in J, q in J; i, j = st.Ai[p], st.Ai[q]; i >= j && (L[at[j][i]] += F(W[a]) * F(st.Av[p]) * F(st.Av[q])); end; end
    for j in 1:n; P = S.Lp[j]:S.Lp[j+1]-1; d = sqrt(L[P[1]]); L[P[1]] = d; for p in P[2:end]; L[p] /= d; end; for x in 2:length(P), y in 2:x; L[at[S.Li[P[y]]][S.Li[P[x]]]] -= L[P[x]] * L[P[y]]; end; end; return L
end
function solve(S, L::Vector{F}, b) where F
    v = F.(b); n = length(v); for j in 1:n; s = v[j] /= L[S.Lp[j]]; s == 0 && continue; for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= L[p] * s; end; end
    for j in n:-1:1; s = v[j]; for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= L[p] * v[S.Li[p]]; end; v[j] = s / L[S.Lp[j]]; end; return v
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); C = BR.Chain(lp, x0; k=s.k, seed=5, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=(; q.tol, region=haskey(q, :chosen) ? q.chosen.blocks : q.region, zones=parse(Int, get(o, "zones", "16")), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true, fixed=1))
    G.z .= g.z; G.cg.ref .= q.ref; BR.step!(G); K = G.cg.P; B = K.coarse; st = lp.step; S = st.S; T = lp.T; ns = length(K.stores); m0 = length(st.a0); nx = lp.nx; Ap, Ai, Av = st.Ap, st.Ai, st.Av; col = diff(S.Lp); Tc = parse(Int, get(o, "steps", "8760"))
    gr = groups(st, K.g, m0); of = zeros(Int, m0); fac = zeros(m0); for (k, l) in enumerate(gr), (x, f) in l; of[x] = k; fac[x] = f; end; mine = [unique(of[x] for (x, _) in K.g[i] if x <= m0) for i in 1:ns]; len(x) = Ap[x+1] - Ap[x]; shared_ = sum(length, gr)
    @printf("%s: %d stores, %d coordinates; limits that stores and coordinates share: %d with %d numbers; groups: %d with %d numbers; stores that act through one group: %d, groups per step with several stores: %d\n", basename(a[1]), ns, nx, shared_, sum(x -> len(x), (x for l in gr for (x, _) in l)), length(gr), sum(l -> len(l[1][1]), gr), count(m -> length(m) == 1, mine), count(k -> count(m -> k in m, mine) > 1, eachindex(gr)))
    reach(x) = (v = falses(nx); for i in Ai[Ap[x]:Ap[x+1]-1]; j = i; while j != 0 && !v[j]; v[j] = true; j = S.parent[j]; end; end; findall(v)); rg = [reach(l[1][1]) for l in gr]; fl(I) = 2sum(j -> col[j], I); one_ = sum(i -> isempty(mine[i]) ? 0 : fl(BR.reached(st, m0, K.g[i:i])), 1:ns); all_ = sum(fl, rg)
    high = zeros(Int, nx); for j in 1:nx; high[j] = max(high[j], 1); p = S.parent[j]; p == 0 || (high[p] = max(high[p], high[j] + 1)); end; order = sortperm(high; rev=true); top = falses(nx); top[order[1:min(256, nx ÷ 3)]] .= true; ntop = count(top)
    labels = sum(k -> length(rg[k]) * length(unique(B.zone[i] for i in 1:ns if k in mine[i])), eachindex(gr)); sup = [BR.reached(st, m0, K.g[findall(==(z), B.zone)]) for z in 1:B.r]
    @printf("half solves, thousand millions of operations in %d steps: per store %.0f, per group %.0f, of these in the uppermost %d coordinates %.0f; the coarse vectors by themselves (%d, both sides) %.0f, as sums of the groups' %.1f\n", Tc, one_ * Tc / 1e9, all_ * Tc / 1e9, ntop, sum(I -> 2sum(j -> top[j] ? col[j] : 0, I), rg) * Tc / 1e9, B.r, 2sum(fl, sup) * Tc / 1e9, 2 * 2labels * Tc / 1e9); flush(stdout)
    steps = 1:parse(Int, get(o, "every", "20")):T; err = zeros(length(steps), 2); cap = zeros(Bool, length(steps))
    Threads.@threads :dynamic for z in eachindex(steps); setprecision(BigFloat, 200) do
        t = steps[z]; ou = (t - 1) * lp.mx; w = BR.weights(K, C, t); W = [w[x]^2 / C.q[ou+x] for x in 1:lp.mx]; Lx = (C.loc::BR.Local).steps[t].Lx; at = [(j, i) for (j, Q) in enumerate(K.regions) for i in 1:Q.tree.b]; rng = Xoshiro(z); cap[z] = K.tiny[t] !== nothing
        y = [rand(rng, (-1, 1)) / sqrt(max(K.regions[at[i][1]].own[at[i][2], t], 1e-300)) for i in 1:ns]
        function rows(::Type{F}, L) where F      # as built: every limit by itself
            u = zeros(F, lp.mx); for i in 1:ns, (x, e) in K.g[i]; u[x] += F(e) * F(y[i]); end; b = zeros(F, nx); for x in 1:m0, p in Ap[x]:Ap[x+1]-1; b[Ai[p]] -= F(W[x]) * u[x] * F(Av[p]); end
            v = solve(S, L, b); for x in 1:m0, p in Ap[x]:Ap[x+1]-1; u[x] += F(Av[p]) * v[Ai[p]]; end; return [sum(((x, e),) -> F(e) * F(W[x]) * u[x], K.g[i]; init=zero(F)) for i in 1:ns]
        end
        exact = rows(BigFloat, chol(S, nothing, W, st, m0, BigFloat)); built = rows(Float64, Lx)
        h = zeros(ns); f = zeros(length(gr)); b = zeros(nx); keep = Vector{Any}(undef, length(gr))
        for (k, l) in enumerate(gr)      # beta, a (store => mean change), and what is left of each limit's change
            be = sum(((x, c),) -> W[x] * c^2, l); who = [i for i in 1:ns if k in mine[i]]; ge = Dict(i => Dict(K.g[i]) for i in who); am = [be == 0 ? 0.0 : sum(((x, c),) -> W[x] * c * get(ge[i], x, 0.0), l) / be for i in who]
            left = [(x, [sum(((x2, c2),) -> W[x2] * c2 * (c2 * get(ge[i], x, 0.0) - c * get(ge[i], x2, 0.0)), l) / (be == 0 ? 1.0 : be) for i in who]) for (x, c) in l]      # g_a - s_a a as a mean of differences: no digits lost
            keep[k] = (be, who, am, left); v = sum(am[m] * y[i] for (m, i) in enumerate(who); init=0.0); f[k] = v; x1 = l[1][1]; for p in Ap[x1]:Ap[x1+1]-1; b[Ai[p]] -= be * v * Av[p]; end
        end
        v = solve(S, Lx, b); for i in 1:ns, (x, e) in K.g[i]; x > m0 && (h[i] += e^2 * W[x] * y[i]); end
        for (k, l) in enumerate(gr); be, who, am, left = keep[k]; x1 = l[1][1]; u = f[k] + sum(p -> Av[p] * v[Ai[p]], Ap[x1]:Ap[x1+1]-1); for (m, i) in enumerate(who); h[i] += am[m] * be * u; end; for (x, e) in left; c = W[x] * sum(e[m] * y[i] for (m, i) in enumerate(who); init=0.0); for (m, i) in enumerate(who); h[i] += e[m] * c; end; end; end
        en = Float64(sum(exact .* y)); un = [sqrt(max(K.regions[at[i][1]].own[at[i][2], t], 1e-300) * en) for i in 1:ns]; err[z, 1] = maximum(abs.(Float64.(built .- exact)) ./ un); err[z, 2] = maximum(abs.(Float64.(h .- exact)) ./ un)
    end; end
    for (i, n) in enumerate(("as built", "by groups")); @printf("  F d %-10s: error over sqrt(E_ii d'Fd), median %.1e, 90 %% %.1e, largest %.1e; in the %d steps with capped limits largest %.1e\n", n, quantile(err[:, i], (0.5, 0.9, 1.0))..., count(cap), maximum(err[cap, i]; init=0.0)); end
end
main(ARGS)
