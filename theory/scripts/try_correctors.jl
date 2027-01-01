# theory/43 §43.5 (k): more solves with one matrix (correctors of centrality, Gondzio 1996) on a real cut: sectors/src/centre.jl, patched in memory at its step, nothing else changed.
#   julia theory/scripts/try_correctors.jl NETWORK.nc steps=1:2920 every=365 tied=TIES.txt beta=0.95 tries=0,1,2,3 [wide=0.3] [rough=1e-6: accuracy of the solves that only steer] [noise=0: error put into them instead] [bundle=1: several right sides a pass] [year=1: solver through time on the processor] [only=K steps]
using SparseArrays, LinearAlgebra, Printf, Serialization
const S = joinpath(@__DIR__, "..", "..", "sectors", "src"); include(joinpath(S, "network.jl")); using .SectorNetwork; include(joinpath(S, "year.jl")); import .Years
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
const TRIES = Ref(0); const WIDE = Ref(parse(Float64, option("wide", "0.3"))); const LOG = Any[]; const FRAC = Ref(0.995)
text = read(joinpath(S, "centre.jl"), String); old = "ap, ad = min(1, 0.995most_(s, ds)), min(1, 0.995most_(z, dz));"; @assert count(old, text) == 1
# bundle=1: two passes with several right sides at once steer a step: first the way to zero and the way to equal products; then three corrections (second order of the first way, second order of the mixed way, Gondzio's). Their shares are chosen for the longest steps; the sum is then made exact by the usual repetition
const BUNDLE = Ref(option("bundle", "0") == "1")
new = """if Main.BUNDLE[] && comp > 1.5mu_; way(w) = (q = bad(vcat(Gt * (w ./ s), zeros(ne)), H); e = G * q[1:nx]; (q[1:nx], .-q[nx+1:end], e, (w .- z .* e) ./ s)); mix(a, b, k) = map((u, v) -> u .+ k .* v, a, b); a0 = step(0.0, 0.0); a1 = way(ones(m)); ap, ad = most_(s, a0[3]), most_(z, a0[4]); aff = dot(s .+ ap .* a0[3], z .+ ad .* a0[4]) / m; t = max(mu_, comp * clamp((aff / comp)^3, 1e-3, 1.0)); b0 = mix(a0, a1, t)
                ap, ad = most_(s, b0[3]), most_(z, b0[4]); v_ = (s .+ min(1, ap + Main.WIDE[]) .* b0[3]) .* (z .+ min(1, ad + Main.WIDE[]) .* b0[4]); ways = [way(.-a0[3] .* a0[4]), way(.-b0[3] .* b0[4]), way(max.(clamp.(v_, 0.1t, 10t) .- v_, -10t))]; best = (ap + ad, (0.0, 0.0, 0.0))
                grid = 0:0.25:1; for k1 in grid, k2 in grid, k3 in grid; k1 + k2 > 1 && continue; f3 = b0[3] .+ k1 .* ways[1][3] .+ k2 .* ways[2][3] .+ k3 .* ways[3][3]; f4 = b0[4] .+ k1 .* ways[1][4] .+ k2 .* ways[2][4] .+ k3 .* ways[3][4]; q = min(most_(s, f3), 1.0) + min(most_(z, f4), 1.0); q > best[1] && (best = (q, (k1, k2, k3))); end
                f = b0; for (k, w) in zip(best[2], ways); f = mix(f, w, k); end; dx, dy, ds, dz = f; end
            ap, ad = most_(s, ds), most_(z, dz); first_step = (ap, ad); used = 0; t_ = t
            for _ in 1:Main.TRIES[]; min(ap, ad) > 0.9 && break; bp, bd = min(1, ap + Main.WIDE[]), min(1, ad + Main.WIDE[]); v_ = (s .+ bp .* ds) .* (z .+ bd .* dz); want = max.(clamp.(v_, 0.1t_, 10t_) .- v_, -10t_); w = want ./ s
                e_ = solve(vcat(Gt * w, zeros(ne)), H); used += 1; es = G * e_[1:nx]; ez = (want .- z .* es) ./ s; fs, fz = ds .+ es, dz .+ ez; fp, fd = most_(s, fs), most_(z, fz); fp + fd < ap + ad + 0.1Main.WIDE[] && break
                dx = dx .+ e_[1:nx]; dy = dy .- e_[nx+1:end]; ds, dz, ap, ad = fs, fz, fp, fd; end
            push!(Main.LOG, (; comp, t=t_, first_step, step=(ap, ad), used)); ap, ad = min(1, Main.FRAC[] * ap), min(1, Main.FRAC[] * ad);"""
# rough: the solves that only steer (the first of a step, and the correctors) end when a pass moves the answer by less than this (rough=1: after the first pass, whatever is left); the one that carries the equations keeps CLOSE = 1e-6
const ROUGH = Ref(parse(Float64, option("rough", "1e-6"))); first_ = "dx, dy, ds, dz = step(comp > 1.5mu_ ? 0.0 : mu_, 0.0); t = mu_"; @assert count(first_, text) == 1
text = replace(text, first_ => "comp > 1.5mu_ && (Main.ROUGH[] >= 1 ? (ENOUGH[] = Inf) : (CLOSE[] = Main.ROUGH[])); $first_; CLOSE[] = 1e-6; ENOUGH[] = 1e-11")
new = replace(new, "e_ = solve(vcat(Gt * w, zeros(ne)), H);" => "Main.ROUGH[] >= 1 ? (ENOUGH[] = Inf) : (CLOSE[] = Main.ROUGH[]); e_ = solve(vcat(Gt * w, zeros(ne)), H); CLOSE[] = 1e-6; ENOUGH[] = 1e-11;", "used)); ap" => "used, passes=year === nothing ? 0 : Int(year.CLOCK[4]))); ap")
# noise: for the direct solver of small cuts: an error of this share of the answer's own length (in spreads), random, in the same solves
const NOISE = Ref(parse(Float64, option("noise", "0"))); using Random; const DICE = Xoshiro(1); head = "            function step(target, corr);"; @assert count(head, text) == 1
text = replace(text, head => """            function bad(r, H); d = solve(r, H); e = Main.NOISE[]; e == 0 && return d; u = randn(Main.DICE, m); l = e * norm(sqrt.(D.diag) .* (G * d[1:nx])) / norm(u); return d .+ solve(vcat(Gt * (sqrt.(D.diag) .* u .* l), zeros(ne)), H); end
            rough_ = Ref(false)
$head""")
text = replace(text, "d = solve(r, H); dx = d[1:nx]" => "d = rough_[] ? bad(r, H) : solve(r, H); dx = d[1:nx]", "comp > 1.5mu_ && (Main.ROUGH[]" => "rough_[] = comp > 1.5mu_; comp > 1.5mu_ && (Main.ROUGH[]", "CLOSE[] = 1e-6; ENOUGH[] = 1e-11" => "rough_[] = false; CLOSE[] = 1e-6; ENOUGH[] = 1e-11"); new = replace(new, "e_ = solve(" => "e_ = bad(")
include_string(Main, replace(text, old => new), "centre.jl (patched)"); using .Centres
steps = (r = parse.(Int, split(option("steps", "1:24"), ":")); collect(r[1]:parse(Int, option("every", "1")):r[end])); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(option("tied", "")), '\t')]; BLAS.set_num_threads(Threads.nthreads())
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), steps), 30000.0); beta = parse(Float64, option("beta", "0.95")); ref = nothing
for k in parse.(Int, split(option("tries", "0,1,2,3"), ",")); TRIES[] = k; empty!(LOG); Centres.SOFT[] = 1e-6; io = IOBuffer(); global q = nothing
    took = @elapsed global q = centre(n, [beta]; io, year=option("year", "0") == "1" ? Years : nothing, only=parse(Int, option("only", "0")))
    short = count(l -> min(l.step...) < 0.15, LOG); extra = sum(l -> l.used, LOG); @printf("tries %d: matrices %d, solves %d (extra %d), steps below 0.15: %d, %.0f s", k, length(LOG), 2length(LOG) + extra, extra, short, took); @printf("; passes %d (most in a step %d)", sum(l -> l.passes, LOG), maximum(l -> l.passes, LOG))
    isempty(q) || @printf("; cost %.9e, off %.1e", q[1].cost, q[1].off); println(); option("show", "0") == "1" && println("   ", join((@sprintf("%.2f/%.2f", l.step...) for l in LOG), " ")); flush(stdout); end
