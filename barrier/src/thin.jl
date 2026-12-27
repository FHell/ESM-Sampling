# Which level limits of the stores get a variable in a Gaussian round (gauss.jl; theory/26_skipping_walls.md, Prop. 22; experiment E63).
#
# From coarse to fine over the cyclic year, from a random step on, a limit "level >= 0" or "level <= E" is skipped if one that already has a variable, at
# whatever step, implies it by z standard deviations: level(t) = level(s) + changes between, with level(s) from its own variable and the changes from the variables
# of the charge and release limits. The round is exact for every rule that reads nothing but the rho drawn so far. So `needed!` gets no state and no distances, and
# it reads the rho of a level limit only once that limit has its variable. rho is passed as r = k rho.
#
# Two biases are taken out by tables: E 1/t > 1, and the estimate of a change from the two limits of its box.
# Cost per store: T times the steps searched. The search ends at the first witness, and where the changes alone are less certain than E / z: after about
# 2k (E / (z x rating))^2 steps whatever T is. Of these only the steps that have a variable are looked at: a large store has one or two in the whole year. The kinks' walls (gauss.jl) are not used as further information.

"One term of the change of a level, in [yl, yu] per step: limit `up` is gu (yu - y) >= 0, limit `lo` gl (y - yl) >= 0."
struct Box
    up::Vector{Int}; lo::Vector{Int}; gu::Float64; gl::Float64; yu::Vector{Float64}; yl::Vector{Float64}
end
struct ThinStore
    lev::Matrix{Int}; E::Float64; boxes::Vector{Box}      # limits level >= 0, level <= E per step
end
struct Thin
    z::Float64; k::Float64; kw::Float64; i1::Float64; rel::Float64      # kw: k of the level limits; mean and relative deviation of 1/t there
    y0::Float64; hy::Float64; ratio::Vector{Float64}; sd::Vector{Float64}      # box: true / raw distance to the nearer end and relative deviation, by the log of the raw one
    stores::Vector{ThinStore}; wall::Vector{Bool}         # is the limit a level limit?
    on::Vector{Bool}; count::Vector{Int}                  # this round: has the limit a variable? level limits with one, per store
end

"points and weights of the law of t"
function law(k; n=4001, keep=8)
    y = range(log(1e-9), log(1 + 9 / sqrt(k)); length=n); q = exp.(y); w = @. exp(-k * (1 - q)^2 / 2) * -expm1(-2k * q); i = findall(>(0.15), q)[1:keep:end]
    return q[i], w[i] ./ sum(w[i])
end
"distance to the lower end in half widths, from a = rho gu h of the upper and b = rho gl h of the lower limit: 2 - 1/a and 1/b, weighted by the squares"
raw(a, b) = (b + a * (2a - 1)) / (a^2 + b^2)
function Thin(pl::Plan, lines::Vector{StoreLines}; z, k, kw)
    z > 0 && kw > z^2 || error("thin: kw = $kw must be above z^2 = $(z^2)"); q, w = law(kw); i1 = dot(w, 1 ./ q); rel = sqrt(dot(w, (1 ./ q .- i1) .^ 2)) / i1
    q, w = law(k); ys = 10 .^ range(-6, 0; length=121); m1(y, p) = sum(w[i] * w[j] * raw(q[i] / (2 - y), q[j] / y)^p for i in eachindex(q), j in eachindex(q))
    m = m1.(ys, 1); sd = @. sqrt(max(m1(ys, 2) - m^2, 0)) / ((m1(1.01ys, 1) - m1(0.99ys, 1)) / 0.02); all(diff(m) .> 0) || error("thin: the table is not monotone")
    lm = log.(m); hy = (lm[end] - lm[1]) / 400; at(v, l) = (i = clamp(searchsortedlast(lm, l), 1, length(lm) - 1); f = clamp((l - lm[i]) / (lm[i+1] - lm[i]), 0, 1); v[i] + f * (v[i+1] - v[i])); g = lm[1] .+ hy .* (0:400)
    a0 = pl.a0; box(u, l, gu, gl) = Box(u, l, gu, gl, a0[u] ./ gu, -a0[l] ./ gl)
    stores = map(lines) do s
        change = box(s.lim[5, :], s.lim[6, :], isempty(s.dump) ? s.eout : 1 / s.ein, s.eout)      # without burning the whole change; else what release and inflow make
        ThinStore(s.lim[1:2, :], a0[s.lim[1, 1]] + a0[s.lim[2, 1]], s.lim[3, 1] == 0 ? [change] : [change, box(s.lim[4, :], s.lim[3, :], 1 / s.ein, 1 / s.ein)])
    end
    wall = zeros(Bool, length(a0)); for s in stores; wall[s.lev] .= true; end
    return Thin(z, k, kw, i1, rel, lm[1], hy, at.(Ref(ys ./ m), g), at.(Ref(sd), g), stores, wall, ones(Bool, length(a0)), zeros(Int, length(stores)))
end

"estimate and variance of a term of the change at step t"
function estimate(H::Thin, B::Box, r, t)
    @inbounds begin
        h = (B.yu[t] - B.yl[t]) / 2; a, b = r[B.up[t]] * B.gu * h / H.k, r[B.lo[t]] * B.gl * h / H.k
        low = raw(a, b) <= 1; v = max(low ? raw(a, b) : raw(b, a), 1e-12); p = (log(v) - H.y0) / H.hy; d = h * v * between(H.ratio, p)
        return low ? B.yl[t] + d : B.yu[t] - d, (d * between(H.sd, p))^2
    end
end

"0, then the odd multiples of T/2, T/4, ... (powers of two)"
coarse(T) = vcat(0, [i for e in floor(Int, log2(max(T - 1, 1))):-1:0 for i in 2^e:2^(e+1):T-1])
"Sets on[a] for the level limits of store s; the order starts at step `shift`. Reads r of the charge and release limits, and of the level limits that got a variable. Returns their number."
function needed!(on, H::Thin, r, s::ThinStore, order, shift)
    T = size(s.lev, 2); E = s.E; z2 = H.z^2; step = zeros(T); var = zeros(T); lev = zeros(2, T); vl = zeros(2, T); have = zeros(Bool, 2, T); n = 0
    for B in s.boxes, t in 1:T; y, v = estimate(H, B, r, t); step[t] += y; var[t] += v; end
    P = zeros(T + 1); V = zeros(T + 1); for t in 1:T; P[t+1] = P[t] + step[t]; V[t+1] = V[t] + var[t]; end      # sums from step 1 on
    at = Int[]                                             # the steps with a variable, in order: only they can be witnesses
    says(f, t, by, v) = @inbounds any(g -> have[g, t] && (e = f == 1 ? lev[g, t] + by : E - lev[g, t] - by; e > 0 && e^2 > z2 * (vl[g, t] + v)), 1:2)
    function implied(f, t)
        says(f, t, 0.0, 0.0) && return true
        n1 = length(at); lo = searchsortedfirst(at, t) - 1; hi = searchsortedlast(at, t); own = hi - lo
        @inbounds for i in 0:n1-own-1                      # witnesses before t, around the year
            m = lo - i; q = at[m > 0 ? m : m + n1]; back = m > 0 ? 0 : T + 1; v = V[t] - V[q] + (back > 0 ? V[back] : 0.0); z2 * v > E^2 && break
            says(f, q, P[t] - P[q] + (back > 0 ? P[back] : 0.0), v) && return true
        end
        @inbounds for i in 1:n1-own                        # and after it
            m = hi + i; q = at[m <= n1 ? m : m - n1]; on_ = m <= n1 ? 0 : T + 1; v = V[q] - V[t] + (on_ > 0 ? V[on_] : 0.0); z2 * v > E^2 && break
            says(f, q, P[t] - P[q] - (on_ > 0 ? P[on_] : 0.0), v) && return true
        end
        return false
    end
    for o in order, f in 1:2
        t = mod(o + shift, T) + 1; a = s.lev[f, t]; on[a] = !implied(f, t); on[a] || continue
        d = H.kw / (r[a] * H.i1); lev[f, t] = f == 1 ? d : E - d; vl[f, t] = (H.rel * d)^2; n += 1
        have[3-f, t] || Base.insert!(at, searchsortedfirst(at, t), t); have[f, t] = true
    end
    return n
end
"The rule for all stores, then r = 0 where there is no variable."
function thin!(C::Chain, H::Thin)
    order = coarse(size(H.stores[1].lev, 2)); r = C.r
    run_free(min(C.ntask, length(H.stores)), length(H.stores)) do i, _      # the stores differ a hundredfold in time
        s = H.stores[i]; H.count[i] = needed!(H.on, H, r, s, order, rand(keyed(C.seed, C.round, (1 << 28) + 4, i), 0:length(order)-1))
        for a in s.lev; H.on[a] || (r[a] = 0.0); end
    end
end
