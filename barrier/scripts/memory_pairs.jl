# E66 (X20 of theory/NEXT_EXPERIMENTS.md, theory/25 Prop. 25): the correlation time of every kind of coordinate from pairs of chains with equal random numbers. Two chains of the
# Gaussian rounds (conjugate gradients, as campaign H45) start from two independent equilibrium states; D(t) = difference in one function of the state. Then
# E D(0) D(t) = 2 Cov(f(X_0), f(X_t)) for every f, whether the chains meet or not.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/memory_pairs.jl run X1.jls X2.jls like=C.jls data=FILE [seed=1] [rounds=300] [form=net|burn] [pairs=on|off] [dir=DIR] [tag=TEXT]
#   nice -n 19 julia --project=. -t 1 barrier/scripts/memory_pairs.jl report DIR [long=DIR]
# X1, X2: records of stage_c.jl of the same system and form (any sampler: their last states, which must be arrived and from different runs). like: a record of H45: k, alpha, accuracy, blocks,
# the spread of every coordinate, the fixed state from which all solves start (that run's state before round 1: independent of X1 and X2), and coordinates.h5 beside it for the kinds.
# pairs=on (default): before every round the random pairs in time of every store, each pair with a generator of its own (`own`, src/pairs.jl).
# Both chains get one seed and one round counter; every generator is keyed by seed, round and purpose, as in coupled.jl.
# Written: DIR/memory_<tag>_s<seed>.jls: per kind and round sum D(0)D(t)/(2 sd^2), sum D(t)^2/(2 sd^2); all observables of both chains; accepted.
# report: tau = 1 + 2 sum over t of c(t)/c(0), pooled over the pairs of a tag, to the last round and to the first W >= 5 tau; error: jackknife over the pairs. rms: root of the mean D(t)^2/(2 sd^2).
# "stores K <carrier>": the same pooled over the half-year contrasts of the single stores. long: tau of the long runs, mean over the random directions ("scaled") and over the stores.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, Random, HDF5
const BR = Barrier
BLAS.set_num_threads(1)
function run(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); opt(k, v) = String(get(o, k, v)); files = filter(z -> !occursin("=", z), args); length(files) == 2 && files[1] != files[2] || error("two different records")
    seed, n = parse.(Int, (opt("seed", "1"), opt("rounds", "300"))); net = opt("form", "net") == "net"; dir = opt("dir", "/p/tmp/hellmann/esm/runs/E66"); mkpath(dir); tag = opt("tag", "x"); pairs = opt("pairs", "on") == "on"; opt("pairs", "on") in ("on", "off") || error("pairs")
    L = deserialize(o["like"]); g = L.gauss; g.solver == "cg" || error("like: not a run with conjugate gradients"); sd = Float64.(L.spread); isempty(sd) && error("like: no spread")
    kind = h5open(joinpath(dirname(o["like"]), "coordinates.h5"), "r") do f; nm(k) = read(f["$(k)_names"])[read(f[k])]; [isempty(c) ? k : "$k $c" for (k, c) in zip(nm("kind"), nm("carrier"))]; end
    d = deserialize(o["data"]); R = BR.real_system(d; burn=!net); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); PM = BR.PairMoves(lp.pl, sys.lines); sh = BR.level_shifts(sys); nc = BR.ncoord(P)
    length(sd) == nc == length(kind) || error("like: another system")
    ends = []; G = map(Tuple(files)) do f
        s = deserialize(f); C = BR.Chain(lp, state(s, lp, nc); k=L.k, seed=1000 + seed, shifts=sh); push!(ends, (f, s.names, s.X[:, end], BR.coordinates(C)))
        q = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; tol=g.cg.tol, region=g.cg.region)); q.cg.ref .= g.cg.ref; q
    end
    G[1].z == G[2].z || error("the first scores differ"); names = vcat([q.first for q in sys.obs], collect(BR.EXTRA)); F = permutedims(reduce(hcat, [BR.dense(q.second, nc) for q in sys.obs])); f0 = [q.second.c for q in sys.obs]
    for (f, nm, y, z) in ends, (i, q) in enumerate(sys.obs); a, b = y[findfirst(==(q.first), nm)], dot(F[i, :], z) + f0[i]; abs(a - b) <= 1e-6 * (abs(a) + abs(f0[i])) + 1e-9 || error("$f: $(q.first) is $b, recorded $a"); end
    kinds = unique(kind); at = [findfirst(==(c), kinds) for c in kind]; cross = zeros(length(kinds), n + 1); own = zeros(length(kinds), n + 1); X = zeros(length(names), n + 1, 2); acc = zeros(Bool, 2, n); its = zeros(Int, 2, n)
    x = [BR.coordinates(q.C) for q in G]; D0 = (x[1] .- x[2]) ./ sd
    function look(r)
        for (i, q) in enumerate(G); x[i] .= BR.coordinates(q.C); X[1:length(f0), r+1, i] .= F * x[i] .+ f0; X[length(f0)+1:end, r+1, i] .= BR.extras(R, x[i]); end
        for j in 1:nc; e = (x[1][j] - x[2][j]) / sd[j]; cross[at[j], r+1] += D0[j] * e / 2; own[at[j], r+1] += e^2 / 2; end
    end
    save_(r) = serialize(joinpath(dir, "memory_$(tag)_s$seed.jls"), (; tag, seed, pairs, rounds=r, files, like=o["like"], k=L.k, alpha=g.alpha, kinds, count=[count(==(i), at) for i in eachindex(kinds)], cross=cross[:, 1:r+1], own=own[:, 1:r+1], names, X=X[:, 1:r+1, :], acc=acc[:, 1:r], its=its[:, 1:r]))
    look(0); t0 = time(); @printf("%s seed %d: n %d, k %g alpha %g, %d threads, process %.1f GB; first distance %.2f (1 if independent)\n", tag, seed, nc, L.k, g.alpha, Threads.nthreads(), Sys.maxrss() / 2^30, sqrt(sum(own[:, 1]) / nc)); flush(stdout)
    for r in 1:n
        for (i, q) in enumerate(G); pairs && BR.pairs!(q.C, PM; own=true); acc[i, r] = BR.step!(q); its[i, r] = q.cg.its; end
        G[1].C.round == G[2].C.round || error("the counters differ"); look(r)
        r % 20 == 0 && (@printf("round %4d: rms %.3f, correlation %.3f\n", r, sqrt(sum(own[:, r+1]) / nc), sum(cross[:, r+1]) / sum(cross[:, 1])); flush(stdout)); r % 100 == 0 && save_(r)
    end
    save_(n); @printf("%d rounds, %.2f s per round of both; accepted %.3f, %.3f; iterations %.1f\n", n, (time() - t0) / n, mean(acc[1, :]), mean(acc[2, :]), mean(its))
end
"the last state of a record in the order of the coordinates; it is kept in the order of the elimination (LocalPlan, any reach), which `run` checks by the observables"
state(s, lp, nc) = (length(s.x) == nc || error("another system"); x = zeros(nc); x[lp.pl.S.perm] .= s.x; x)
"tau from sums c[t] over pairs; window: whole and first W >= 5 tau"
function tau(c)
    r = c[2:end] ./ c[1]; T = 1 .+ 2 .* cumsum(r); W = something(findfirst(w -> w >= 5T[w], eachindex(T)), length(T)); return T[end], T[W]
end
function report(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); S = Dict{String,Vector{Any}}()
    for (p, _, q) in walkdir(args[1]), f in q; startswith(f, "memory_") && endswith(f, ".jls") && (s = deserialize(joinpath(p, f)); push!(get!(S, s.tag, []), s)); end
    for (tag, v) in sort!(collect(S); by=first)
        n = minimum(s.rounds for s in v); @printf("== %s: %d pairs of %d rounds, k %g; accepted %.3f\n", tag, length(v), n, v[1].k, mean(mean(s.acc) for s in v))
        rows = Pair{String,Tuple{Matrix{Float64},Matrix{Float64}}}[]; pick(i) = (reduce(hcat, [vec(sum(s.cross[i, 1:n+1]; dims=1)) for s in v]), reduce(hcat, [vec(sum(s.own[i, 1:n+1]; dims=1)) ./ sum(s.count[i]) for s in v]))
        push!(rows, "all coordinates" => pick(eachindex(v[1].kinds))); for (i, k) in enumerate(v[1].kinds); push!(rows, k => pick([i])); end
        for car in unique(split(q)[2] for q in v[1].names if startswith(q, "K ")), w in ("K", "L")
            id = findall(startswith("$w $car "), v[1].names); D = [s.X[id, 1:n+1, 1] .- s.X[id, 1:n+1, 2] for s in v]; sc = [sqrt(mean(d[i, 1]^2 for d in D)) for i in eachindex(id)]; ok = findall(>(0), sc)
            push!(rows, "stores $w $car" => (reduce(hcat, [vec(sum(d[ok, 1] .* d[ok, :] ./ sc[ok] .^ 2; dims=1)) for d in D]), reduce(hcat, [vec(mean(d[ok, :] .^ 2 ./ sc[ok] .^ 2; dims=1)) for d in D])))
        end
        for (nm, (c, w)) in rows
            m = size(c, 2); all_, win = tau(vec(sum(c; dims=2))); J = m > 1 ? [tau(vec(sum(c[:, [i for i in 1:m if i != j]]; dims=2)))[1] for j in 1:m] : [NaN]; se = sqrt((m - 1) / m * sum(abs2, J .- mean(J))); q = sqrt.(vec(mean(w; dims=2)))
            @printf("   %-22s tau %5.1f ± %4.1f  (window %5.1f)   correlation at 10, 30, 100: %6.3f %6.3f %6.3f   rms at 0, 30, 100, end: %.2f %.3f %.3f %.3f\n", nm, all_, se, win, (sum(c[t+1, :]) / sum(c[1, :]) for t in (10, 30, min(100, n)))..., (q[t+1] for t in (0, 30, min(100, n), n))...)
        end
    end
    haskey(o, "long") || return; G = Dict{String,Vector{String}}()
    for (p, _, q) in walkdir(o["long"]), f in q; m = match(r"^C_[AB]_(.*)\.jls$", f); m === nothing || push!(get!(G, replace(m[1], r"_s\d+" => ""), String[]), joinpath(p, f)); end
    for (nm, fs) in sort!(collect(G); by=first)          # mean correlation over a group of rows, all runs together, about the common mean
        s = [deserialize(f) for f in fs]; Y = [Float64.(z.X[:, z.burn+2:end]) for z in s]; names = s[1].names; μ = mean(mean(y; dims=2) for y in Y); vr = mean(mean(abs2, y .- μ; dims=2) for y in Y); print("== long runs $nm ($(length(fs)) runs):")
        for g in vcat("scaled", ["$w $c" for c in unique(split(q)[2] for q in names if startswith(q, "K ")) for w in ("K", "L")])
            id = [i for i in findall(startswith(g * " "), names) if vr[i] > 0]; isempty(id) && continue
            rho(ys, t) = mean(mean((y[i, 1:end-t] .- μ[i]) .* (y[i, 1+t:end] .- μ[i])) / vr[i] for y in ys, i in id); f(ys) = (T = 1.0; for t in 1:200; T += 2rho(ys, t); t >= 5T && break; end; T)
            J = length(Y) > 1 ? [f(Y[[i for i in eachindex(Y) if i != j]]) for j in eachindex(Y)] : [NaN]; m = length(J); @printf("  %s %.1f ± %.1f", g, f(Y), sqrt((m - 1) / m * sum(abs2, J .- mean(J))))
        end
        println(); flush(stdout)
    end
end
let a = copy(ARGS)                  # through hpc/run.sh the first argument is the run directory's config.toml: then DIR is that directory
    d = endswith(a[1], ".toml") ? ["dir=$(dirname(abspath(popfirst!(a))))"] : String[]; popfirst!(a) == "run" ? run(vcat(a, d)) : report(a)
end
