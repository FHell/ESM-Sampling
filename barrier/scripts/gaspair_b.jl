# E51, stage B, b = 0 on the grids of one step (B3), with N gas exchanges per round between two random nodes of the whole grid (the present
# sampler's :gpair): node i gives one unit more, node j one less, the angles follow by the voltage law, links held; at each end gas or dump takes
# it, by a coin. Nothing depends on the state, each draw is a heat bath of pi itself: exact. O(N) limits per draw, O(N^2) per step and round.
#   nice -n 19 julia --project=. -t 3 barrier/scripts/gaspair_b.jl grid:256 K PASSES [SEED] [LIMIT_S] [check]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, SparseArrays, Random, LinearAlgebra
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
function setup(sys, pl)
    A = sys.P.A; N = length(sys.q[:gas]); g = [a.i[1] for a in sys.q[:gas]]; ref = cld(N, 2); th = [n < ref ? n : n - 1 for n in 1:N if n != ref]
    dump = findall(==(:dump), sys.kind); K = Matrix(A[dump, th])                       # dump_n = own_n - outflow_n(theta)
    X = zeros(size(A, 1), N); W = zeros(N - 1, N); F = lu(K[setdiff(1:N, ref), :])
    for n in 1:N; n == ref && continue; e = zeros(N); e[n] = -1; W[:, n] = F \ e[setdiff(1:N, ref)]; end    # own_n + 1: outflow 1 more at n, 1 less at ref
    X .= Matrix(A[:, th] * W); X[dump, :] .= 0                                          # dump cancels except for the ends' coins
    ip, il = invperm(pl.S.perm), invperm(pl.lperm)
    lines = findall(==(:line), sys.kind); glo, ghi = findall(==(:gas_lo), sys.kind), findall(==(:gas_hi), sys.kind)
    return (; N, X=X[lines, :], lines=il[lines], W, th=ip[th], g=ip[g], glo=il[glo], ghi=il[ghi], dump=il[dump], cg=pl.bc[ip[g]], pl)
end
"unit more leaves i, unit less at j"
function gpair!(C, Z, i, j, gi, gj, rng)
    u = C.u; X = Z.X; z = 0.0; up = dn = 0.0                # up, dn: largest and smallest relative change per unit
    L = Z.lines
    @inbounds for q in eachindex(L)
        d = X[q, i] - X[q, j]; r = ifelse(abs(d) > 1e-12, d / u[L[q]], 0.0); up = ifelse(r > up, r, up); dn = ifelse(r < dn, r, dn)
    end
    for (a, d) in (gi ? ((Z.glo[i], 1.0), (Z.ghi[i], -1.0)) : ((Z.dump[i], -1.0), (Z.dump[i], -1.0))); up = max(up, d / u[a]); dn = min(dn, d / u[a]); end
    for (a, d) in (gj ? ((Z.glo[j], -1.0), (Z.ghi[j], 1.0)) : ((Z.dump[j], 1.0), (Z.dump[j], 1.0))); up = max(up, d / u[a]); dn = min(dn, d / u[a]); end
    lo = up > 0 ? -1 / up : -Inf; hi = dn < 0 ? -1 / dn : Inf
    gi && (z += Z.cg[i]); gj && (z -= Z.cg[j])
    # the cost of dump sits in the coordinates' costs: per unit of dump cd, through own and the angles
    z += Z.pl.P.beta * CD[] * ((gi ? 0.0 : -1.0) + (gj ? 0.0 : 1.0) - (gi ? 1.0 : 0.0) + (gj ? 1.0 : 0.0))
    lo < hi || return
    t = lo; n = 0
    while !(lo < t < hi); t = BR.trunc_exp(1 - rand(rng), -z, lo, hi); (n += 1) > 100 && return; end
    @inbounds for q in eachindex(L); u[L[q]] += t * (X[q, i] - X[q, j]); end
    @inbounds for q in eachindex(Z.th); C.x[Z.th[q]] += t * (Z.W[q, i] - Z.W[q, j]); end
    if gi; u[Z.glo[i]] += t; u[Z.ghi[i]] -= t; C.x[Z.g[i]] += t; else u[Z.dump[i]] -= t; end
    if gj; u[Z.glo[j]] -= t; u[Z.ghi[j]] += t; C.x[Z.g[j]] -= t; else u[Z.dump[j]] += t; end
end
const CD = Ref(BR.PRICE.dump * BR.HOURS)
function run(sys, pl, R, Z, x0; k, n, seed, lim)
    C = BR.Chain(pl, x0; k, seed); rng = Xoshiro(hash((seed, :gp))); X = zeros(length(R.names) + 2, n); t0 = time(); done = 0; tw = 0.0
    for i in 1:n
        BR.step!(C, 1)
        tw += @elapsed for _ in 1:Z.N; a = rand(rng, 1:Z.N); b = rand(rng, 1:Z.N-1); b += b >= a; gpair!(C, Z, a, b, rand(rng, Bool), rand(rng, Bool), rng); end
        BR.record!(@view(X[:, i]), R, C); done = i; time() - t0 > lim && break
    end
    return X[:, 1:done], C, sum(C.time) / done, tw / done
end
function main(a)
    sys = make(a[1]); k = parse(Float64, a[2]); n = parse(Int, a[3]); seed = parse(Int, get(a, 4, "1")); lim = parse(Float64, get(a, 5, "250"))
    ref = BR.references(sys); P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); R = BR.Record(sys, pl, ref); Z = setup(sys, pl)
    if "check" in a
        C = BR.Chain(pl, ref.starts[1]; k=8, seed=1); rng = Xoshiro(3); u0 = copy(C.u); w = 0.0
        for _ in 1:20000                                  # slope of the cost: the draw's z against the polytope's cost along the same move
            i = rand(rng, 1:Z.N); j = mod1(i + rand(rng, 1:Z.N-1), Z.N); gi, gj = rand(rng, Bool), rand(rng, Bool); x = copy(C.x)
            gpair!(C, Z, i, j, gi, gj, rng); t = gi ? C.x[Z.g[i]] - x[Z.g[i]] : gj ? x[Z.g[j]] - C.x[Z.g[j]] : NaN
            z = pl.P.beta * (BR.HOURS * BR.PRICE.gas * (gi - gj) + CD[] * (gi - gj)) ; isnan(t) || abs(t) < 1 || (w = max(w, abs(dot(pl.bc, C.x .- x) / t - z) / 1e-3))
        end
        v = BR.slack!(similar(C.u), pl, C.x); println("check: distances kept to $(maximum(abs, v .- C.u)) MW; largest move $(maximum(abs, C.u .- u0)); slope of the cost off by $(w * 1e-3) (scale $(pl.P.beta * BR.HOURS * BR.PRICE.gas))")
    end
    rs = [run(sys, pl, R, Z, ref.starts[s]; k, n, seed=100seed + s, lim) for s in 1:2]
    f = "results/barrier/runs/$(sys.name)_zerogpair_kappa$(k)_np1_s$seed.jls"
    c = (n=length(pl.bc), m=length(pl.a0), height=BR.height(pl.S), nnzL=0, factor=0, directions=0, touched=0, terms=0, evals=0.0, s_gamma=0.0, s_factor=0.0, s_pass=0.0)
    serialize(f, (; system=sys.name, weights="zerogpair", kappa=k, np=1, seed, names=R.names, nobs=length(sys.obs) + 1, X=[Float32.(r[1]) for r in rs], cost=c, drift=0.0, shift=false,
        kept=sum(r[2].kept for r in rs), lost=sum(r[2].lost for r in rs), pass_s=[r[3] for r in rs], T=sys.T))
    @printf("%s: %d + %d passes; ms per pass: rounds %.2f, pairs %.2f\n", basename(f), size(rs[1][1], 2), size(rs[2][1], 2), 1e3rs[1][3], 1e3rs[1][4])
end
main(ARGS)
