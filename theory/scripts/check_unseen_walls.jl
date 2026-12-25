# theory/31 par. 31.12: are the limits WITHOUT a variable really far away? On saved states: draw the variables, run the rule of barrier/src/thin.jl, and for every level limit it leaves out compare the true room u with the
# estimate e and the spread s of the witness that implied it (e > z s). Score (u - e) / s: standard normal if the estimates were right. A limit is dangerous for the Gaussian step if u < s although e > 5 s. Expected misses of the Gaussian step: sum over the limits left out of the normal tail beyond e / s.
# Printed per kind of store: limits left out per state, spread of the score, shares below -3, -4; number per state with u < s and with u < 2 s; the same by the number of steps between limit and witness.
#   julia --project=. -t 4 theory/scripts/check_unseen_walls.jl PROBLEM.jls STATES.f32 [states=40] [draws=0: Gaussian level paths per state] [k=36] [z=5] [kw=50]          (40 nodes: daily 20 s, 3 hours 50 s)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays, Random; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
let s = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "thin.jl"), String), i = findfirst("function Thin(pl::Plan", s)[1], j = findnext("\nend", s, i)[end]; Base.include_string(BR, replace(s[i:j], "pl::Plan" => "pl")); end
"level path of one store drawn nd times from its own Gaussian given the variables (limits of the change and named level limits only; no cost, no grid; rooms below 1e-5 of the size are taken as that, misses by less than 1e-4 of it not counted): draws with a miss at a limit left out, and at a named one; misses at limits left out"
function paths(H, r, s, out, nd, rng, bad, badn)
    T = size(s.lev, 2); E = s.E; B = s.boxes[1]; length(s.boxes) == 1 || error("one box"); I_, J_, V_ = Int[], Int[], Float64[]; b = zeros(T); add(i, j, v) = (push!(I_, i); push!(J_, j); push!(V_, v))
    for t in 1:T; top = H.k / (1e-5E)^2; pu, pl = min(top, (r[B.up[t]] * B.gu)^2 / H.k), min(top, (r[B.lo[t]] * B.gl)^2 / H.k); p = pu + pl; c = (pu * (B.yu[t] - H.k / (r[B.up[t]] * B.gu)) + pl * (B.yl[t] + H.k / (r[B.lo[t]] * B.gl))) / p; q = mod1(t + 1, T); add(t, t, p); add(q, q, p); add(t, q, -p); add(q, t, -p); b[q] += p * c; b[t] -= p * c
        for f in 1:2; out[f, t][3] == -1 || continue; w = min(top, r[s.lev[f, t]]^2 / H.kw); d = H.kw / r[s.lev[f, t]]; add(t, t, w); b[t] += w * (f == 1 ? d : E - d); end; end
    F = cholesky(Symmetric(sparse(I_, J_, V_, T, T))); m = F \ b; n = 0
    for i in 1:nd; x = m .+ (F.UP \ randn(rng, T)); for t in 1:T, f in 1:2; (f == 1 ? x[t] : E - x[t]) < -1e-4E || continue; if out[f, t][3] == -1; badn[i] = true; else; bad[i] = true; n += 1; end; end; end; return n
end
"normal tail"
tail(x) = x > 12 ? 0.0 : exp(-x^2 / 2) / sqrt(2pi) / (x + 1 / (x + 2 / (x + 3 / (x + 4 / (x + 5 / x)))))
draw(c, q) = q[min(searchsortedfirst(c, rand()), length(q))]
"as `needed!`, but returns for every limit left out (estimate, spread, steps to the witness)"
function rule(H, r, s, order, shift, out)
    T = size(s.lev, 2); E = s.E; z2 = H.z^2; step = zeros(T); var = zeros(T); lev = zeros(2, T); vl = zeros(2, T); have = zeros(Bool, 2, T)
    for B in s.boxes, t in 1:T; y, v = BR.estimate(H, B, r, t); step[t] += y; var[t] += v; end
    function says(f, t, q, by, v, h); for g in 1:2; have[g, q] || continue; e = f == 1 ? lev[g, q] + by : E - lev[g, q] - by; w = vl[g, q] + v; if e > 0 && e^2 > z2 * w; out[f, t] = (e, sqrt(w), h); return true; end; end; return false; end
    function implied(f, t)
        says(f, t, t, 0.0, 0.0, 0) && return true
        by = v = 0.0; q = t; for h in 1:T-1; q = q == 1 ? T : q - 1; by += step[q]; v += var[q]; z2 * v > E^2 && break; says(f, t, q, by, v, h) && return true; end
        by = v = 0.0; q = t; for h in 1:T-1; by -= step[q]; v += var[q]; q = q == T ? 1 : q + 1; z2 * v > E^2 && break; says(f, t, q, by, v, h) && return true; end
        return false
    end
    for o in order, f in 1:2; t = mod(o + shift, T) + 1; implied(f, t) && continue; a = s.lev[f, t]; d = H.kw / (r[a] * H.i1); lev[f, t] = f == 1 ? d : E - d; vl[f, t] = (H.rel * d)^2; have[f, t] = true; out[f, t] = (NaN, NaN, -1); end
end
function main(fp, fx; k, z, kw, ns, nd)
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; At = SparseMatrixCSC(P.A'); S = length(R.sys.lines); car = String.(d.scar[R.stores])
    H = BR.Thin((; a0=P.a0), R.sys.lines; z, k, kw); order = BR.coarse(T); q1, w1 = BR.law(k; keep=1); c1 = cumsum(w1); q2, w2 = BR.law(kw; keep=1); c2 = cumsum(w2)
    K = filesize(fx) ÷ 4n; ks = unique(round.(Int, range(ceil(Int, 0.2K) + 1, K, ns))); io = open(fx); v = Vector{Float32}(undef, n); Q = [NTuple{4,Float64}[] for _ in 1:S]; nam = zeros(Int, S); Miss = zeros(Int, S); Bad = Dict{Int,Vector{Bool}}(); Badn = Dict{Int,Vector{Bool}}(); hit = NamedTuple[]; lk = ReentrantLock()
    for j in ks; seek(io, 4n * (j - 1)); read!(io, v); u = max.(P.a0 .+ At' * Float64.(v), 1e-12)
        Threads.@threads :dynamic for i in 1:S; s = H.stores[i]; bad = zeros(Bool, nd); badn = zeros(Bool, nd); r = VecView(k, kw, u, m, c1, q1, c2, q2, s); out = fill((NaN, NaN, -1), 2, T); rule(H, r, s, order, rand(0:length(order)-1), out)
            nd > 0 && (c = paths(H, r, s, out, nd, Xoshiro(hash((j, i))), bad, badn); lock(lk) do; Miss[i] += c; get!(() -> zeros(Bool, nd), Bad, j) .|= bad; get!(() -> zeros(Bool, nd), Badn, j) .|= badn; end)
            for t in 1:T, f in 1:2; e, sd, h = out[f, t]; h < 0 && (nam[i] += 1; continue); x = u[s.lev[f, t]]; push!(Q[i], ((x - e) / sd, x / sd, h, tail(e / sd))); x < 2sd && lock(lk) do; push!(hit, (; state=j, store=i, kind=car[i], f, t, u=x, e, sd, h, E=s.E)); end; end
        end; end
    @printf("%d nodes, %d steps, %d states\n", d.N, T, length(ks))
    @printf("expected misses per round, sum of the normal tail beyond e / s over the limits left out: %.4f\n", sum(q -> sum(x -> x[4], q; init=0.0), Q) / length(ks)); for c in unique(car); o = car .== c; @printf("  %-8s expected misses %.4f, share of its level limits with a variable %.4f\n", c, sum(q -> sum(x -> x[4], q; init=0.0), Q[o]) / length(ks), sum(nam[o]) / length(ks) / (2T * count(o))); end
    nd > 0 && @printf("level paths drawn from the store's own Gaussian, %d per state: draws with a miss at a limit left out %.4f (per state: %s), at a named one %.4f; misses at limits left out per draw %.4f (%s)\n", nd, mean(mean, values(Bad)), join((round(mean(Bad[j]); digits=2) for j in ks), " "), mean(mean, values(Badn)), sum(Miss) / nd / length(ks), join(("$c $(round(sum(Miss[car .== c]) / nd / length(ks); digits=4))" for c in unique(car)), ", "))
    for c in unique(car); q = reduce(vcat, Q[car .== c]); isempty(q) && continue; y = first.(q); @printf("%-8s left out per state %.0f | score: mean %.2f, sd %.2f, below -3: %.1e, -4: %.1e (normal 1.3e-3, 3e-5) | per state with u < s: %.3f, u < 2s: %.3f | steps to the witness, median %d, 99 %% %d\n", c, length(q) / length(ks), mean(y), std(y), mean(<(-3), y), mean(<(-4), y), count(p -> p[2] < 1, q) / length(ks), count(p -> p[2] < 2, q) / length(ks), median(last.(q)), quantile(last.(q), 0.99)); end
    q = reduce(vcat, Q); for (a, b) in ((0, 0), (1, 1), (2, 3), (4, 8), (9, 30), (31, 100), (101, 300), (301, 10^6)); y = [p for p in q if a <= p[3] <= b]; isempty(y) || @printf("  witness %d to %d steps away: %.0f per state, score mean %.2f sd %.2f, below -4: %.1e, u < s per state %.3f\n", a, b, length(y) / length(ks), mean(first, y), std(first.(y)), mean(p -> p[1] < -4, y), count(p -> p[2] < 1, y) / length(ks)); end
    for h in sort(hit; by=h -> h.u / h.sd)[1:min(end, 12)]; @printf("  state %d %s store %d limit %d step %d: room %.3g, estimate %.3g, spread %.3g, witness %d steps away, size %.3g\n", h.state, h.kind, h.store, h.f, h.t, h.u, h.e, h.sd, h.h, h.E); end
end
"r = k rho of the limits of one store, drawn when first read"
struct VecView <: AbstractVector{Float64}; k::Float64; kw::Float64; u::Vector{Float64}; m::Int; c1::Vector{Float64}; q1::Vector{Float64}; c2::Vector{Float64}; q2::Vector{Float64}; lev::Set{Int}; d::Dict{Int,Float64}; end
VecView(k, kw, u, m, c1, q1, c2, q2, s) = VecView(k, kw, u, m, c1, q1, c2, q2, Set(vec(s.lev)), Dict{Int,Float64}())
Base.size(v::VecView) = (v.m,)
Base.getindex(v::VecView, a::Int) = get!(() -> a in v.lev ? v.kw * draw(v.c2, v.q2) / v.u[a] : v.k * draw(v.c1, v.q1) / v.u[a], v.d, a)
main(ARGS[1], ARGS[2]; k=opt("k", 36), z=opt("z", 5.0), kw=opt("kw", 50), ns=opt("states", 40), nd=opt("draws", 0))
