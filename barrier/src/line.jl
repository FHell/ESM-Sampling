# Exact draw from the line density f(t) ~ exp(-s t) prod_a (1 + t rho_a)^(p_a), p_a > 0: log-concave on its interval. Adaptive rejection
# (Gilks, Wild 1992) with tangents: a tangent of log f lies above it, so the piecewise exponential hull through any tangents is an
# upper bound and accepting t with probability f/hull gives an exact independent draw, whatever the tangent points are. Newton's method and
# the choice of points affect only the number of evaluations.

const MAXT = 24
mutable struct Envelope
    n::Int
    t::Vector{Float64}; h::Vector{Float64}; g::Vector{Float64}   # points, log f, slope
    z::Vector{Float64}; A::Vector{Float64}                       # breakpoints, log areas
    big::Vector{Float64}; nb::Int; S::Vector{Float64}            # split!: the large rho, power sums of the others
    Envelope() = new(0, zeros(MAXT), zeros(MAXT), zeros(MAXT), zeros(MAXT + 1), zeros(MAXT), Float64[], 0, zeros(8))
end

const SMALL = 0.05                                               # largest |t rho| in the series: the first term left out is below 0.05^9 / 9 = 2e-13
"""
Long lines: for |t| <= tmax the limits with |rho| <= SMALL / tmax enter by eight power sums, sum log(1 + t rho) = sum_j (-1)^(j+1) t^j S_j / j, exact to
round-off; the others are collected in E.big. An evaluation then costs the large ones only.
"""
function split!(E::Envelope, rho, n, tmax)
    c = SMALL / tmax; length(E.big) < n && resize!(E.big, n); big = E.big; nb = 0; a = 1
    Base.Cartesian.@nexprs 8 j -> (S_j = 0.0)
    @inbounds while a <= n
        b = min(a + 63, n); top = 0.0
        @simd for i in a:b
            r = rho[i]; m = abs(r); top = max(top, m); y_1 = ifelse(m <= c, r, 0.0); y_2 = y_1 * y_1; y_3 = y_2 * y_1; y_4 = y_2 * y_2
            y_5 = y_4 * y_1; y_6 = y_4 * y_2; y_7 = y_4 * y_3; y_8 = y_4 * y_4; Base.Cartesian.@nexprs 8 j -> (S_j += y_j)
        end
        if top > c; for i in a:b; r = rho[i]; big[nb+1] = r; nb += abs(r) > c; end; end
        a = b + 1
    end
    E.nb = nb; Base.Cartesian.@nexprs 8 j -> (E.S[j] = S_j)
    return
end
"The same for the piece rho[o+1:o+n] of a line, |rho| <= c counting as small: sums, smallest and largest rho to P[1:10, i]; the large ones to big[o+1:...], their number is returned."
function piece!(P, i, big, rho, o, n, c)
    Base.Cartesian.@nexprs 8 j -> (S_j = 0.0); nb = 0; a = 1; lo = hi = 0.0
    @inbounds while a <= n
        b = min(a + 63, n); mi = ma = 0.0
        @simd for z in a:b
            r = rho[o+z]; mi = min(mi, r); ma = max(ma, r); y_1 = ifelse(abs(r) <= c, r, 0.0); y_2 = y_1 * y_1; y_3 = y_2 * y_1; y_4 = y_2 * y_2
            y_5 = y_4 * y_1; y_6 = y_4 * y_2; y_7 = y_4 * y_3; y_8 = y_4 * y_4; Base.Cartesian.@nexprs 8 j -> (S_j += y_j)
        end
        if max(ma, -mi) > c; for z in a:b; r = rho[o+z]; big[o+nb+1] = r; nb += abs(r) > c; end; end
        lo = min(lo, mi); hi = max(hi, ma); a = b + 1
    end
    @inbounds begin; Base.Cartesian.@nexprs 8 j -> (P[j, i] = S_j); P[9, i] = lo; P[10, i] = hi; end
    return nb
end
"Draw on a line given in pieces (piece!, at offsets off[i], cnt[i] large ones each) with exponents p > 0: the sums are added in the order of the pieces, whoever computed them."
function draw_pieces!(rng, E::Envelope, rho, n, p, s, P, off, cnt, np, tmax)
    lo = hi = 0.0; E.S .= 0.0; nb = 0; big = E.big
    @inbounds for i in 1:np
        for j in 1:8; E.S[j] += P[j, i]; end; lo = min(lo, P[9, i]); hi = max(hi, P[10, i])
        for z in 1:cnt[i]; big[nb+z] = big[off[i]+z]; end; nb += cnt[i]
    end
    E.nb = nb; g, c = slopes(big, nb, p, E.S, 0, 0.0)
    return sample_line!(rng, E, rho, n, p, E.S, 0, s, lo, hi, g + p * E.S[1] - s, c - p * E.S[2], tmax)
end
"sum over the small ones of log(1 + t rho), its first and its second derivative"
function series(S, t)
    f = g = h = 0.0; @inbounds for j in 8:-1:1; e = isodd(j) ? S[j] : -S[j]; f = f * t + e / j; g = g * t + e; j > 1 && (h = h * t + (j - 1) * e); end
    return f * t, g, h
end

"splitmix64: independent streams by (seed, round, pass, index); makes the result independent of the threads"
mix(z::UInt64) = (z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9; z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb; z ⊻ (z >> 31))
function keyed(seed, round, pass, i)
    g = 0x9e3779b97f4a7c15
    z = mix(mix(mix(UInt64(seed) * g + g) + UInt64(round) * g) + UInt64(pass) * g + 0x632be59bd9b4e019) + UInt64(i) * g
    return Xoshiro(mix(z), mix(z + g), mix(z + 2g), mix(z + 3g))
end

"Gamma(k, rate 1), k >= 1 (Marsaglia, Tsang 2000); k < 1 by the usual power"
function rand_gamma(rng, k)
    k < 1 && return rand_gamma(rng, k + 1) * exp(-randexp(rng) / k)
    d = k - 1 / 3; c = 1 / sqrt(9d)
    while true
        x = randn(rng); v = (1 + c * x)^3
        v > 0 && randexp(rng) > -(x^2 / 2 + d - d * v + d * log(v)) && return d * v
    end
end

"sum of p_a log(1 + t rho_a); the products are collected 16 at a time, which saves logarithms"
function logprod(rho, n, p, q, o, t)
    s = 0.0
    if p > 0
        i = 1
        @inbounds while i + 15 <= n
            q = 1.0
            @simd for j in i:i+15; q *= 1 + t * rho[j]; end
            if 1e-280 < q < 1e280; s += log(q) else for j in i:i+15; s += log(1 + t * rho[j]); end; end
            i += 16
        end
        @inbounds while i <= n; s += log(1 + t * rho[i]); i += 1; end
        return p * s
    end
    @inbounds for i in 1:n; s += q[o+i] * log(1 + t * rho[i]); end
    return s
end

"first and second derivative of the sum"
function slopes(rho, n, p, q, o, t)
    g = 0.0; h = 0.0
    if p > 0
        @inbounds @simd for i in 1:n; y = rho[i] / (1 + t * rho[i]); g += y; h += y * y; end
        return p * g, -p * h
    end
    @inbounds @simd for i in 1:n; y = rho[i] / (1 + t * rho[i]); e = q[o+i]; g += e * y; h += e * y * y; end
    return g, -h
end

"log of the integral of exp(h + g (t - t0)) over [a, b] (one of them may be infinite)"
function log_area(h, g, t0, a, b)
    a < b || return -Inf
    if isinf(b); return g < 0 ? h + g * (a - t0) - log(-g) : Inf; end
    if isinf(a); return g > 0 ? h + g * (b - t0) - log(g) : Inf; end
    y = g * (b - a)
    abs(y) < 1e-8 && return h + g * ((a + b) / 2 - t0) + log(b - a)
    return y > 0 ? h + g * (b - t0) + log(-expm1(-y) / g) : h + g * (a - t0) + log(-expm1(y) / -g)
end

"a point of [a, b] with density ~ exp(g t), from the uniform v"
function trunc_exp(v, g, a, b)
    isinf(b) && return a - log(v) / -g
    isinf(a) && return b + log(v) / g
    y = g * (b - a)
    abs(y) < 1e-8 && return a + v * (b - a)
    return y > 0 ? b + log(v + (1 - v) * exp(-y)) / g : a + log(v + (1 - v) * exp(y)) / g
end

function hull!(E::Envelope, lo, hi)
    n = E.n; t, h, g, z = E.t, E.h, E.g, E.z
    @inbounds begin
        z[1] = lo; z[n+1] = hi
        for i in 1:n-1
            dg = g[i] - g[i+1]
            x = dg > 1e-12 * (abs(g[i]) + abs(g[i+1])) ? (h[i+1] - h[i] - t[i+1] * g[i+1] + t[i] * g[i]) / dg : (t[i] + t[i+1]) / 2
            z[i+1] = clamp(x, t[i], t[i+1])
        end
        top = -Inf
        for i in 1:n; E.A[i] = log_area(h[i], g[i], t[i], z[i], z[i+1]); top = max(top, E.A[i]); end
        return top
    end
end

function insert!(E::Envelope, t, h, g)
    n = E.n; i = n + 1
    @inbounds while i > 1 && E.t[i-1] > t; E.t[i] = E.t[i-1]; E.h[i] = E.h[i-1]; E.g[i] = E.g[i-1]; i -= 1; end
    @inbounds E.t[i] = t; E.h[i] = h; E.g[i] = g; E.n = n + 1
    return
end

"Exact draw of t. p > 0: all exponents equal p; p = 0: exponents q[o+i]. Returns t and the number of passes over the limits."
function draw_line!(rng, E::Envelope, rho, n, p, q, o, s)
    rmin = 0.0; rmax = 0.0
    @inbounds @simd for i in 1:n; rmin = min(rmin, rho[i]); rmax = max(rmax, rho[i]); end
    g0, c0 = slopes(rho, n, p, q, o, 0.0); tmax = p > 0 && n >= 64 && c0 < 0 ? 8 / sqrt(-c0) : -1.0; tmax > 0 && split!(E, rho, n, tmax)
    return sample_line!(rng, E, rho, n, p, q, o, s, rmin, rmax, g0 - s, c0, tmax)
end
"The same with the smallest and largest rho, slope g0 and curvature c0 at t = 0 known, and the small terms in E for |t| <= tmax."
function sample_line!(rng, E::Envelope, rho, n, p, q, o, s, rmin, rmax, g0, c0, tmax)
    lo = rmax > 0 ? -1 / rmax : -Inf; hi = rmin < 0 ? -1 / rmin : Inf
    inside(x, y) = clamp(y, isinf(lo) ? -Inf : lo + 0.1 * (x - lo), isinf(hi) ? Inf : hi - 0.1 * (hi - x))   # of y, seen from x
    ev = 1; t0 = 0.0; c0 < 0 || error("a direction that no limit sees")
    slope(t) = if abs(t) <= tmax; _, a, b = series(E.S, t); g, c = slopes(E.big, E.nb, p, q, o, t); (g + p * a - s, c + p * b); else; g, c = slopes(rho, n, p, q, o, t); (g - s, c); end
    logf(t) = abs(t) <= tmax ? logprod(E.big, E.nb, p, q, o, t) + p * series(E.S, t)[1] - s * t : logprod(rho, n, p, q, o, t) - s * t
    walls = p == 0 && any(==(0.0), @view q[o+1:o+n])      # an exponent 0: a wall with finite density, where the mode can lie
    for _ in 1:60                                         # damped Newton to the neighbourhood of the mode
        lam = g0 / sqrt(-c0)
        abs(lam) < 0.4 && break
        walls && abs(g0) * (g0 > 0 ? hi - t0 : t0 - lo) < 1 && break
        t0 = inside(t0, t0 - g0 / c0 / (abs(lam) > 1 ? 1 + abs(lam) / 3 : 1)); g0, c0 = slope(t0); ev += 1
    end
    sd = 1 / sqrt(-c0); mode = t0 - g0 / c0
    E.n = 0
    insert!(E, t0, logf(t0), g0); ev += 1
    for sg in (-1.0, 1.0)
        dist = 1.3 * sd; t = inside(t0, mode + sg * dist)
        g, _ = slope(t); insert!(E, t, logf(t), g); ev += 2
        while sg * g >= 0 && isinf(sg > 0 ? hi : lo) && E.n < MAXT - 2     # an unbounded side needs a slope towards the mode
            dist *= 2; t = mode + sg * dist
            g, _ = slope(t); insert!(E, t, logf(t), g); ev += 2
        end
    end
    top = hull!(E, lo, hi)
    top < Inf || error("the line density has no finite integral")
    while true
        tot = 0.0
        @inbounds for i in 1:E.n; tot += exp(E.A[i] - top); end
        v = rand(rng) * tot; i = 1
        @inbounds while i < E.n && v > exp(E.A[i] - top); v -= exp(E.A[i] - top); i += 1; end
        @inbounds t = trunc_exp(1 - rand(rng), E.g[i], E.z[i], E.z[i+1])
        lo < t < hi || continue
        f = logf(t); ev += 1
        @inbounds f - (E.h[i] + E.g[i] * (t - E.t[i])) > -randexp(rng) && return t, ev
        if E.n < MAXT; g, _ = slope(t); ev += 1; insert!(E, t, f, g); top = hull!(E, lo, hi); end
    end
end
