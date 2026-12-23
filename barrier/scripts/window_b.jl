# E51, stage B, b = 0 with shifts of windows of the store level (B2 only): besides the draw along the whole level path, each round draws
# along the level on windows of 2, 4, 8, ... T/2 steps, tiled over the cycle with a random offset. At its two ends the store takes up and gives
# back the energy: by charge or by release, balanced by gas or by dump, each chosen by a coin. Windows and coins do not look at the state,
# and each draw is a heat bath of pi itself: exact. O(T log T) per round and store. Output as stage_b.jl, weights "zerowin".
# With "pairs" (weights "zeropair"): instead T windows per round with a uniform start and a log-uniform length in 1..T/2, so a store's energy is
# moved between T pairs of steps of every distance (the present sampler's :upair). O(T^2 / log T) per round here; O(T log^2 T) with a tree of
# range minima.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/window_b.jl short:1024|season:1024 K PASSES [SEED] [LIMIT_S] [check] [pairs]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, SparseArrays, Random, LinearAlgebra
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
const ETA = 0.87
# coordinates of one_store: levels 1:T, then per step charge, gas, shed
ch(T, t) = T + 3(t - 1) + 1; gas(T, t) = T + 3(t - 1) + 2
"level +1 on the steps s, ..., s+l-1 (cyclic); energy in during step s-1, out during step s+l-1"
function window!(I, V, T, s, l, c1, g1, c2, g2)
    empty!(I); empty!(V); put(i, v) = (push!(I, i); push!(V, v))
    for t in s:s+l-1; put(mod1(t, T), 1.0); end
    a, z = mod1(s - 1, T), mod1(s + l - 1, T)
    # in: by charge (+1/eta, release fixed) or by less release (-eta); out: by less charge or by more release
    if c1; put(ch(T, a), 1 / ETA); g1 && put(gas(T, a), 1 / ETA); elseif g1; put(gas(T, a), ETA); end
    if c2; put(ch(T, z), -1 / ETA); g2 && put(gas(T, z), -1 / ETA); elseif g2; put(gas(T, z), -ETA); end
end
"Shift from sparse coordinates (as Shift(pl, w), without passing over the whole polytope)"
function quick(pl, ip, il, I, V)
    A = pl.P.A; w = sparsevec(I, V, size(A, 2)); d = A * w; dropzeros!(d)
    a = il[d.nzind]; BR.Shift(ip[w.nzind], w.nzval, a, d.nzval, pl.b[a], pl.P.beta * dot(pl.P.c[w.nzind], w.nzval))
end
# limits of one_store, 10 per step: level lo hi, charge lo hi, release lo hi, gas lo hi, shed, dump
const LIM = (level=1, charge=3, release=5, gas=7, dump=10)
"One end of a window: energy h (+1 in, -1 out per unit of the level) at step t: (coordinate, change)..., (limit, change)... "
function ending!(I, V, A, D, T, t, h, bych, bygas)
    q = 10(t - 1); f = bych ? h / ETA : h * ETA                                  # what the node has to give up
    two!(k, v) = (push!(A, q + k); push!(D, v); push!(A, q + k + 1); push!(D, -v))
    if bych; push!(I, ch(T, t)); push!(V, f); two!(LIM.charge, f); else two!(LIM.release, -f); end
    if bygas; push!(I, gas(T, t)); push!(V, f); two!(LIM.gas, f); else push!(A, q + LIM.dump); push!(D, -f); end
end
"Heat bath of pi (b = 0) along one window; everything but the draw depends on random numbers only."
function pair!(C, ip, il, up, ul, I, V, A, D, T, s, l, c1, g1, c2, g2, rng)
    empty!(I); empty!(V); empty!(A); empty!(D)
    ending!(I, V, A, D, T, mod1(s - 1, T), 1.0, c1, g1); ending!(I, V, A, D, T, mod1(s + l - 1, T), -1.0, c2, g2)
    u, x = C.u, C.x; hi, lo, z = Inf, -Inf, 0.0
    @inbounds for i in eachindex(A); v = u[il[A[i]]]; D[i] < 0 ? (hi = min(hi, -v / D[i])) : (lo = max(lo, -v / D[i])); end
    @inbounds for i in eachindex(I); z += C.pl.bc[ip[I[i]]] * V[i]; end
    @inbounds for t in s:s+l-1; m = t > T ? t - T : t; lo = max(lo, -u[ul[1, m]]); hi = min(hi, u[ul[2, m]]); z += C.pl.bc[up[m]]; end
    lo < hi || return
    t0 = lo; n = 0
    while !(lo < t0 < hi); t0 = BR.trunc_exp(1 - rand(rng), -z, lo, hi); (n += 1) > 100 && return; end
    @inbounds for i in eachindex(A); u[il[A[i]]] += t0 * D[i]; end
    @inbounds for i in eachindex(I); x[ip[I[i]]] += t0 * V[i]; end
    @inbounds for t in s:s+l-1; m = t > T ? t - T : t; u[ul[1, m]] += t0; u[ul[2, m]] -= t0; x[up[m]] += t0; end
end
function run_win(sys, pl, R, x0; k, n, seed, limit_s, win=true, pairs=false)
    T = sys.T; C = BR.Chain(pl, x0; k, seed, shifts=BR.level_shifts(sys)); base = copy(C.shifts)
    ip, il = invperm(pl.S.perm), invperm(pl.lperm); rng = Xoshiro(hash((seed, :win))); I = Int[]; V = Float64[]; tw = 0.0
    A = Int[]; D = Float64[]; up = ip[1:T]; ul = [il[10(t - 1) + j] for j in 1:2, t in 1:T]; coin() = rand(rng, Bool)
    X = zeros(length(R.names) + 2, n); t0 = time(); done = 0
    for i in 1:n
        tw += @elapsed if pairs
            for _ in 1:T
                l = clamp(floor(Int, exp(rand(rng) * log(T ÷ 2 + 1))), 1, T ÷ 2); s = rand(rng, 1:T)
                easy = coin(); pair!(C, ip, il, up, ul, I, V, A, D, T, s, l, !easy && coin(), easy || coin(), !easy && coin(), easy || coin(), rng)
            end
        elseif win
            C.shifts = copy(base); l = 2
            while l <= T ÷ 2
                o = rand(rng, 0:T-1)
                for q in 0:T÷l-1; window!(I, V, T, 1 + o + q * l, l, rand(rng, Bool), rand(rng, Bool), rand(rng, Bool), rand(rng, Bool)); push!(C.shifts, quick(pl, ip, il, I, V)); end
                l *= 2
            end
        end
        BR.step!(C, 1); BR.record!(@view(X[:, i]), R, C); done = i; time() - t0 > limit_s && break
    end
    return X[:, 1:done], C, C.time ./ done, tw / done
end
function main(a)
    sys = make(a[1]); k = parse(Float64, a[2]); n = parse(Int, a[3]); seed = length(a) > 3 ? parse(Int, a[4]) : 1; lim = length(a) > 4 ? parse(Float64, a[5]) : 250.0
    ref = BR.references(sys); P = BR.weigh(sys, "zero"); pl = BR.Plan(P; order=sys.order); R = BR.Record(sys, pl, ref); T = sys.T
    if "check" in a                                      # directions: quick = Shift, and the balances they keep
        ip, il = invperm(pl.S.perm), invperm(pl.lperm); I = Int[]; V = Float64[]; worst = 0.0
        for c in Iterators.product((true, false), (true, false), (true, false), (true, false)), (s, l) in ((3, 4), (T - 1, 8), (1, T ÷ 2))
            window!(I, V, T, s, l, c...); q = quick(pl, ip, il, I, V); w = zeros(size(P.A, 2)); for (i, v) in zip(I, V); w[i] += v; end; f = BR.Shift(pl, w)
            qa = sortperm(q.a); fa = sortperm(f.a); keep = abs.(f.d[fa]) .> 1e-12; keepq = abs.(q.d[qa]) .> 1e-12
            f.a[fa][keep] == q.a[qa][keepq] || error("limits differ"); worst = max(worst, maximum(abs, f.d[fa][keep] .- q.d[qa][keepq]), abs(f.s - q.s) / max(abs(f.s), 1e-12) * (abs(f.s) > 1e-9))
            nlev = count(x -> 1 <= x <= T, I); nl = length(q.a); nl <= 2nlev + 14 || error("window touches $nl limits")
        end
        # the pairs: after 200 000 draws the distances must equal those of the coordinates; one direction moves the limits as the polytope says
        C = BR.Chain(pl, ref.starts[1]; k=8, seed=1); A = Int[]; D = Float64[]; up = ip[1:T]; ul = [il[10(t - 1) + j] for j in 1:2, t in 1:T]; rng = Xoshiro(1)
        for j in 1:200000; pair!(C, ip, il, up, ul, I, V, A, D, T, rand(rng, 1:T), rand(rng, 1:T÷2), rand(rng, Bool), rand(rng, Bool), rand(rng, Bool), rand(rng, Bool), rng); end
        v = BR.slack!(similar(C.u), pl, C.x); println("check: pairs keep the distances to $(maximum(abs, v .- C.u)) MW, smallest distance $(minimum(C.u)), moved $(maximum(abs, C.x .- ref.starts[1][pl.S.perm])) MW")
        println("check: quick directions = full ones to $worst")
    end
    rs = [run_win(sys, pl, R, ref.starts[s]; k, n, seed=100seed + s, limit_s=lim, win=!("pairs" in a), pairs="pairs" in a) for s in 1:2]
    wn = "pairs" in a ? "zeropair" : "zerowin"
    c = (n=length(pl.bc), m=length(pl.a0), height=BR.height(pl.S), nnzL=0, factor=0, directions=0, touched=0, terms=0, evals=0.0, s_gamma=rs[1][3][1], s_factor=rs[1][3][2], s_pass=rs[1][3][3])
    f = "results/barrier/runs/$(sys.name)_$(wn)_kappa$(k)_np1_s$seed.jls"
    serialize(f, (; system=sys.name, weights=wn, kappa=k, np=1, seed, names=R.names, nobs=length(sys.obs) + 1, X=[Float32.(r[1]) for r in rs], cost=c, drift=maximum(r[2].drift for r in rs),
        shift=true, kept=sum(r[2].kept for r in rs), lost=sum(r[2].lost for r in rs), pass_s=[sum(r[3]) for r in rs], T))
    @printf("%s: %d + %d passes; ms per pass: shifts+Gamma %.2f, factor %.2f, levels %.2f, building windows %.2f\n", basename(f), size(rs[1][1], 2), size(rs[2][1], 2), (1e3 .* rs[1][3])..., 1e3rs[1][4])
end
main(ARGS)
