# 33 §33.7, Lemma 116: is a step's solve by layers (partial inverses, `check_passes.jl`) as right as substitution? Every step's factor of one real round, a random right-hand side b = L z; error of x = (L L')^-1 b in the energy norm,
# |L'(x - x*)| over |L^-1 b|, x* from the same factor in 160 bits (every EVERY-th step).
#   julia --project=. -t 32 theory/scripts/check_passes_error.jl PROBLEM.jls RECORD.jls [zones=64] [thin=Z,KW] [every=20] [passes=3,4,6,8]
include(joinpath(@__DIR__, "check_passes.jl")); using Random; BLAS.set_num_threads(1)
"the layers' partial inverses as columns (rows, values): v <- P v layer by layer is v <- L^-1 v"
function partial(S, Lx, layer)
    n = length(S.parent); P = Vector{Tuple{Vector{Int},Vector{Float64}}}(undef, n); x = zeros(n)
    for j in 1:n      # column j: the elimination steps of its own layer on its path, applied to the unit vector
        k = j; x[j] = 1.0; rows = Int[]; vals = Float64[]; hit = Int[]
        while true
            s = x[k] /= Lx[S.Lp[k]]; push!(rows, k); push!(vals, s); for p in S.Lp[k]+1:S.Lp[k+1]-1; x[S.Li[p]] -= Lx[p] * s; push!(hit, S.Li[p]); end
            x[k] = 0.0; q = S.parent[k]; (q == 0 || layer[q] != layer[j]) && break; k = q
        end
        for i in unique(hit); layer[i] == layer[j] && continue; push!(rows, i); push!(vals, x[i]); x[i] = 0.0; end; x[hit] .= 0.0; P[j] = (rows, vals)
    end; return P
end
function by_layers(P, order, b)      # order: the coordinates of each layer; within a layer every number that is read is one from before the layer
    v = copy(b); for I in order; old = v[I]; for j in I; v[j] = 0.0; end; for (m, j) in enumerate(I); r, x = P[j]; @inbounds for q in eachindex(r); v[r[q]] += x[q] * old[m]; end; end; end
    for I in reverse(order); new = [sum(((i, x),) -> x * v[i], zip(P[j]...)) for j in I]; v[I] .= new; end; return v
end
function plain(S, Lx::AbstractVector{F}, b) where F
    v = F.(b); n = length(v); for j in 1:n; s = v[j] /= Lx[S.Lp[j]]; for p in S.Lp[j]+1:S.Lp[j+1]-1; v[S.Li[p]] -= Lx[p] * s; end; end; y = copy(v)
    for j in n:-1:1; s = v[j]; for p in S.Lp[j]+1:S.Lp[j+1]-1; s -= Lx[p] * v[S.Li[p]]; end; v[j] = s / Lx[S.Lp[j]]; end; return v, y
end
function main2(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); C = BR.Chain(lp, x0; k=s.k, seed=5, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=(; q.tol, region=haskey(q, :chosen) ? q.chosen.blocks : q.region, zones=parse(Int, get(o, "zones", "64")), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true, fixed=1))
    G.z .= g.z; G.cg.ref .= q.ref; BR.step!(G); S = lp.step.S; n = lp.nx; high = zeros(Int, n); for j in 1:n; high[j] = max(high[j], 1); p = S.parent[j]; p == 0 || (high[p] = max(high[p], high[j] + 1)); end
    steps = 1:parse(Int, get(o, "every", "20")):lp.T; ways = parse.(Int, split(get(o, "passes", "3,4,6,8"), ",")); c = cuts(layers(S.parent, diff(S.Lp), high), maximum(ways)); err = zeros(length(steps), 1 + length(ways)); size_ = zeros(length(steps)); spread_ = zeros(length(steps))
    Threads.@threads :dynamic for i in eachindex(steps); setprecision(BigFloat, 160) do
        Lx = (C.loc::BR.Local).steps[steps[i]].Lx; L_ = BigFloat.(Lx); rng = Xoshiro(i); z = randn(rng, n); b = zeros(n); for j in 1:n, p in S.Lp[j]:S.Lp[j+1]-1; b[S.Li[p]] += Lx[p] * z[j]; end; x, y = plain(S, L_, b); den = sqrt(sum(abs2, y)); dg = [Lx[S.Lp[j]] for j in 1:n]; spread_[i] = maximum(dg) / minimum(dg)
        off(v) = (e = v .- x; r = zeros(BigFloat, n); for j in 1:n; for p in S.Lp[j]:S.Lp[j+1]-1; r[j] += L_[p] * e[S.Li[p]]; end; end; Float64(sqrt(sum(abs2, r)) / den))
        err[i, 1] = off(plain(S, Lx, b)[1]); for (w, k) in enumerate(ways); ends = c[k][2]; layer = [searchsortedfirst(ends, high[j]) for j in 1:n]; P = partial(S, Lx, layer); err[i, 1+w] = off(by_layers(P, [findall(==(l), layer) for l in eachindex(ends)], b)); end
    end; end
    @printf("%s, %d steps; largest over smallest diagonal of L: median %.1e, largest %.1e\n", basename(a[1]), length(steps), median(spread_), maximum(spread_))
    for (w, k) in enumerate(["substitution"; string.(ways, " passes")]); @printf("  %-13s: error in the energy norm, median %.1e, 90 %% %.1e, largest %.1e\n", k, quantile(err[:, w], (0.5, 0.9, 1.0))...); end
end
main2(ARGS)
