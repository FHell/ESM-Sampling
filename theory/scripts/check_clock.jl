# theory/31 par. 31.16: one store (power 1, level in [0, E], T steps, cost sum c_t d_t), exactly: crowding number of its level limits with three kinds of weights:
# clock: min(1, s^2/ubar^2), 1/s^2 = 1/e+^2 + 1/e-^2 (mean rooms of the change next to the level, the larger s of the two); lemma: min(1, 1/ubar); all: 1; cells: 1 / number of levels of the same scale (power of 2) of ubar within the same stretch 4^scale of the clock sum s^2.  Covariance times vector by one pass forward and one backward, largest eigenvalue by power iteration.
#   julia -t 4 theory/scripts/check_clock.jl [search [cells]]          (base Julia only; 40 s)
using LinearAlgebra, Printf, Random
# kernel exp(-c d) on |d| <= 1, trapezoid ends
struct Store; E::Float64; h::Float64; n::Int; K::Int; c::Vector{Float64}; a::Matrix{Float64}; b::Matrix{Float64}; p::Matrix{Float64}; z::Matrix{Float64}; ker::Matrix{Float64}; end
function conv!(y, x, k, K, n, rev) # y[i] = sum_j k[j] x[i -+ j]
    fill!(y, 0.0); @inbounds for j in -K:K; w = k[j+K+1]; s = rev ? j : -j; for i in max(1, 1 - s):min(n, n - s); y[i] += w * x[i+s]; end; end; y
end
function Store(E, c; h=min(0.05, E / 40, 0.3 / max(1, maximum(abs, c))))
    K = ceil(Int, 1 / h); h = 1 / K; n = round(Int, E / h) + 1; T = length(c); ker = [exp(-c[t] * j * h - abs(c[t])) * (abs(j) == K ? 0.5 : 1.0) for j in -K:K, t in 1:T]
    a = zeros(n, T + 1); b = zeros(n, T + 1); z = zeros(n, T); e = ones(n); e[1] = e[n] = 0.5 # weights of the grid
    a[:, 1] .= e; for t in 1:T; conv!(view(a, :, t + 1), view(a, :, t), view(ker, :, t), K, n, false); a[:, t+1] .*= e; a[:, t+1] ./= sum(view(a, :, t + 1)); end
    b[:, T+1] .= 1; for t in T:-1:1; conv!(view(z, :, t), e .* view(b, :, t + 1), view(ker, :, t), K, n, true); m = maximum(view(z, :, t)); z[:, t] ./= m; b[:, t] .= view(z, :, t); end
    p = a .* b; p ./= sum(p; dims=1); Store(E, h, n, K, c, a, b, p, z, ker)
end
"covariance of the levels x_0..x_T times a vector"
function covmul(S::Store, v)
    T = length(S.c); n = S.n; x = (0:n-1) .* S.h; m = S.p' * x; e = ones(n); e[1] = e[n] = 0.5; F = zeros(n, T + 1); B = zeros(n, T + 1); tmp = zeros(n)
    r(t) = v[t] .* (x .- m[t])
    F[:, 1] .= r(1) # F: E[sum_{s<=t} v_s dx_s | x_t]
    for t in 1:T; conv!(tmp, view(S.a, :, t) .* view(F, :, t), view(S.ker, :, t), S.K, n, false); q = zeros(n); conv!(q, view(S.a, :, t), view(S.ker, :, t), S.K, n, false); F[:, t+1] .= tmp ./ max.(q, 1e-300) .+ r(t + 1); end
    for t in T:-1:1; g = e .* view(S.b, :, t + 1); q = zeros(n); conv!(q, g, view(S.ker, :, t), S.K, n, true); conv!(tmp, g .* (view(B, :, t + 1) .+ r(t + 1)), view(S.ker, :, t), S.K, n, true); B[:, t] .= tmp ./ max.(q, 1e-300); end
    [sum(view(S.p, :, t) .* (x .- m[t]) .* (view(F, :, t) .+ view(B, :, t))) for t in 1:T+1]
end
function numbers(S::Store; its=60, only=0)
    T = length(S.c); x = (0:S.n-1) .* S.h; m = S.p' * x; d = [ (sum(j * S.h * S.ker[j+S.K+1, t] * dot(view(S.a, max(1, 1 - j):min(S.n, S.n - j), t), view(e_(S.n), max(1, 1 - j)+j:min(S.n, S.n - j)+j) .* view(S.b, max(1, 1 - j)+j:min(S.n, S.n - j)+j, t + 1)) for j in -S.K:S.K), sum(S.ker[j+S.K+1, t] * dot(view(S.a, max(1, 1 - j):min(S.n, S.n - j), t), view(e_(S.n), max(1, 1 - j)+j:min(S.n, S.n - j)+j) .* view(S.b, max(1, 1 - j)+j:min(S.n, S.n - j)+j, t + 1)) for j in -S.K:S.K)) for t in 1:T]
    dm = [q[1] / q[2] for q in d]; s2 = [1 / (1 / (1 - y)^2 + 1 / (1 + y)^2) for y in dm]; s = [max(t > 1 ? s2[t-1] : 0.0, t <= T ? s2[t] : 0.0) for t in 1:T+1]; lo = max.(m, 1e-12); up = max.(S.E .- m, 1e-12); out = Float64[]
    Th = vcat(0.0, cumsum(s2)); function cells(u); key = [(floor(Int, log2(x)), floor(Int, th / 4.0^floor(Int, log2(x)))) for (x, th) in zip(u, Th)]; c = Dict{Tuple{Int,Int},Int}(); for q in key; c[q] = get(c, q, 0) + 1; end; [1 / c[q] for q in key]; end
    for kind in 1:4; only == 0 || kind == only || continue; w(u, s) = kind == 1 ? min(1, s / u^2) : kind == 2 ? min(1, 1 / u) : 1.0; g = kind == 4 ? cells(lo) ./ lo .^ 2 .+ cells(up) ./ up .^ 2 : w.(lo, s) ./ lo .^ 2 .+ w.(up, s) ./ up .^ 2 # both walls: y = x/lo and (E-x)/up, Cov has rank of the levels: eigenvalue of g^(1/2) Cov g^(1/2)
        q = sqrt.(g); v = normalize(q .* (1 .+ 0.3 .* randn(T + 1))); la = 0.0; for _ in 1:its; y = q .* covmul(S, q .* v); l = norm(y); v = y ./ l; abs(l - la) < 1e-3 * l && (la = l; break); la = l; end; push!(out, la); end
    out
end
e_(n) = (e = ones(n); e[1] = e[n] = 0.5; e)
function prices(kind, a, T, rng)
    kind == "flat" ? zeros(T) : kind == "white" ? a .* randn(rng, T) : kind == "day" ? a .* sin.(2pi .* (1:T) ./ 24) : kind == "year" ? a .* sin.(2pi .* (1:T) ./ T) : kind == "walk" ? (w = cumsum(randn(rng, T)); a .* (w .- sum(w) / T) ./ sqrt(sum(abs2, w .- sum(w) / T) / T)) : a .* sign.(sin.(2pi .* (1:T) ./ 60 .+ 0.1))
end
function table(cases)
    R = Vector{Any}(undef, length(cases)); Threads.@threads :dynamic for i in eachindex(cases); (k, a, E, T) = cases[i]; R[i] = numbers(Store(E, prices(k, a, T, Xoshiro(7)))); end
    for (c, r) in zip(cases, R); @printf("%-6s strength %4.1f  E %5.1f  T %5d   clock %6.2f   1/u %8.2f   all %10.1f   cells %6.2f\n", c..., r...); end; println("largest with clock: ", round(maximum(r[1] for r in R); digits=2), ", with cells: ", round(maximum(r[4] for r in R); digits=2))
end
if abspath(PROGRAM_FILE) == @__FILE__
    kind_ = "cells" in ARGS ? 4 : 1; if "search" in ARGS # hill climbing for the prices with the largest clock value
        for (E, T) in ((1.0, 60), (3.0, 100), (10.0, 200)); best = Vector{Any}(undef, 4); Threads.@threads for q in 1:4; rng = Xoshiro(q); c = 1.0 .* randn(rng, T); la = numbers(Store(E, c; h=0.1); only=kind_)[1]; t0 = time()
                while time() - t0 < 12; c2 = copy(c); i = rand(rng, 1:T); j = min(T, i + rand(rng, (0, 2, 8, 30))); c2[i:j] .= rand(rng, Bool) ? c2[i:j] .+ 2randn(rng) : randn(rng) * 4; clamp!(c2, -8, 8); l2 = numbers(Store(E, c2; h=0.1); only=kind_)[1]; l2 > la && ((c, la) = (c2, l2)); end; best[q] = (la, c); end
            println("search E ", E, " T ", T, ": largest with ", kind_ == 4 ? "cells " : "clock ", round.([b[1] for b in best]; digits=2)); end
    else
        table([("flat", 0.0, E, T) for E in (1.0, 3.0, 10.0, 30.0) for T in (100, 800)]); table([(k, a, E, 400) for k in ("white", "day", "year", "walk", "block") for a in (0.3, 1.0, 3.0, 10.0) for E in (3.0, 10.0)])
    end
end
