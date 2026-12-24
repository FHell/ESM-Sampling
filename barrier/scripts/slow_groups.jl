# Which coordinates carry the slowest of the 20 random directions (E63)? For every pair of starts A, B of a directory of Gaussian or line-draw runs (stage_c.jl): the direction
# w that is slowest by tau, and its parts w restricted to one group of coordinates (levels and charge by carrier, output by carrier, link flows, angles = AC flows, shed),
# from the kept states (every 10th round). tau in rounds, 10 times that of the kept states, so nothing below 10 can be seen. share: covariance of the part with the
# whole over the variance of the whole (they add up to 1). Last column: the slowest and the median part of the group over all 20 directions.
#   nice -n 19 julia --project=. -t 1 barrier/scripts/slow_groups.jl DIR [data=FILE] [name=REGEX] [skip=0]        skip: kept states left out at the start of each run
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, Random, HDF5, Mmap
const BR = Barrier
function groups(file)
    h5open(file, "r") do f
        nm(k) = read(f["$(k)_names"])[read(f[k])]; kind, car = nm("kind"), nm("carrier")
        g = [k in ("level", "charge", "output") ? "$k $c" : k == "angle" ? "angles (AC flows)" : k for (k, c) in zip(kind, car)]; [(q, findall(==(q), g)) for q in sort(unique(g))]
    end
end
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); dir = args[1]; want = Regex(get(o, "name", ".")); skip = parse(Int, get(o, "skip", "0")); d = deserialize(get(o, "data", "/p/projects/coen/esm/campaigns/H35/data/n40_t24.jls"))
    runs = Dict{String,Dict{Char,String}}(); W = Dict{Bool,Any}()
    for (p, _, q) in walkdir(dir), f in q; m = match(r"^snapshot_C_([AB])_(.*)\.states\.f32$", f); m === nothing || !occursin(want, m[2]) || (get!(runs, m[2], Dict())[m[1][1]] = joinpath(p, f)); end
    for (name, r) in sort!(collect(runs); by=first)
        length(r) == 2 || continue; net = occursin(r"_s\d+net", name); L = groups(joinpath(dirname(r['A']), "coordinates.h5"))
        w = get!(W, net) do; s = BR.real_system(d; burn=!net).sys; nc = length(s.scale); rng = Xoshiro(77); permutedims(reduce(hcat, [randn(rng, nc) ./ s.scale ./ sqrt(nc) for _ in 1:20])); end      # as in stage_c.jl
        n = size(w, 2); X = [begin z = fld(filesize(r[c]), 4n); S = mmap(r[c], Matrix{Float32}, (n, z)); [w[:, i] * Float64.(S[i, skip+1:end]) for (_, i) in L] end for c in "AB"]      # run, group: directions x states
        any(x -> size(x[1], 2) < 260, X) && (println("== $name: fewer than 260 kept states"); continue)
        T(xs) = (t = BR.tau_of(xs); (τ=10t.τ, se=10t.se, flag=t.flag)); whole = [sum(x) for x in X]; tq = [T([x[q, :] for x in whole]) for q in 1:20]; q = argmax([t.τ for t in tq]); one = [x[q, :] for x in whole]
        @printf("== %s: %s kept states; slowest direction: random %d, tau %.0f±%.0f%s; median of the 20: %.0f\n", name, join((size(x[1], 2) for x in X), ", "), q, tq[q].τ, tq[q].se, tq[q].flag, median(t.τ for t in tq))
        for (j, (g, i)) in enumerate(L)
            t = [T([x[j][p, :] for x in X]) for p in 1:20]; v = [cov(x[j][q, :], y) for (x, y) in zip(X, one)]
            @printf("   %-20s %6d coordinates: tau %4.0f±%.0f%-2s share %5.2f   slowest of 20 %4.0f, median %4.0f\n", g, length(i), t[q].τ, t[q].se, t[q].flag, sum(v) / sum(var, one), maximum(z.τ for z in t), median(z.τ for z in t))
        end
        flush(stdout)
    end
end
main(ARGS)
