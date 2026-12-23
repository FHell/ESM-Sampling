# Exact draw from the line density f(t) ~ exp(-s t) prod_a (1 + t rho_a)^(p_a), p_a > 0: log-concave on its interval. Adaptive rejection
# (Gilks, Wild 1992) with tangents: a tangent of log f lies above it, so the piecewise exponential hull through any tangents is an
# upper bound and accepting t with probability f/hull gives an exact independent draw, whatever the tangent points are. Newton's method and
# the choice of points affect only the number of evaluations.

const MAXT = 24
mutable struct Envelope
    n::Int
    t::Vector{Float64}; h::Vector{Float64}; g::Vector{Float64}   # points, log f, slope
    z::Vector{Float64}; A::Vector{Float64}                       # breakpoints, log areas
    Envelope() = new(0, zeros(MAXT), zeros(MAXT), zeros(MAXT), zeros(MAXT + 1), zeros(MAXT))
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
    lo = rmax > 0 ? -1 / rmax : -Inf; hi = rmin < 0 ? -1 / rmin : Inf
    inside(x, y) = clamp(y, isinf(lo) ? -Inf : lo + 0.1 * (x - lo), isinf(hi) ? Inf : hi - 0.1 * (hi - x))   # of y, seen from x
    slope(t) = ((g, c) = slopes(rho, n, p, q, o, t); (g - s, c))
    logf(t) = logprod(rho, n, p, q, o, t) - s * t
    ev = 1; t0 = 0.0; g0, c0 = slope(0.0)
    c0 < 0 || error("a direction that no limit sees")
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
