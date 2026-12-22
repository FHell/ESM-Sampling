# The tilt chart and the one-dimensional draws.
#
# Slot x in [l, l+wd], u = (x-l)/wd, z = logit u. A group A is raised by E by ONE common shift a of its z's with
# sum_A x_j(z_j + a) = S_A + E. With w_j = wd_j u_j (1-u_j) = dx_j/dz_j, W = sum w_j, in the coordinates
# (S_A, differences of z) the volume is  prod dx = (prod w_j / W) dS_A d(shape),  so x -> x(E) has
# log-Jacobian J_A(E) - J_A(0), J_A = sum log w_j - log W (the constant sum log wd_j is dropped). The shifts compose.
# A slot on or outside its box, or with an empty box, is FROZEN: it is not added to any group, and stays frozen along
# the whole line (this is where soft walls plug in later).

const FROZEN_TOL = 0.0

mutable struct Workspace
    # slots of the current move (structure of arrays)
    l::Vector{Float64}
    wd::Vector{Float64}
    z::Vector{Float64}
    x0::Vector{Float64}
    xn::Vector{Float64}
    c::Vector{Float64}
    id::Vector{Int}
    n::Int
    # per group: slot range, initial sum, initial J
    g1::Vector{Int}
    g2::Vector{Int}
    gS::Vector{Float64}
    gJ::Vector{Float64}
    ng::Int
    # per window position
    pos_slot::Vector{Int}
    pos_group::Vector{Int}
    pos_step::Vector{Int}
    delta::Vector{Float64}
    # counters
    slot_evals::Int
    slice_evals::Int
    draws::Int
end

function Workspace(cap::Int)
    f() = zeros(Float64, cap)
    i() = zeros(Int, cap)
    Workspace(f(), f(), f(), f(), f(), f(), i(), 0, i(), i(), f(), f(), 0, i(), i(), i(), f(), 0, 0, 0)
end

@inline function reset!(ws::Workspace)
    ws.n = 0
    ws.ng = 0
    return ws
end

"Add a slot with value x in [l,h] and cost c; returns its index, or 0 if frozen."
@inline function add_slot!(ws::Workspace, x, l, h, c, id)
    a = x - l
    b = h - x
    (a > FROZEN_TOL && b > FROZEN_TOL) || return 0
    i = ws.n += 1
    @inbounds begin
        ws.l[i] = l
        ws.wd[i] = h - l
        ws.z[i] = log(a) - log(b)
        ws.x0[i] = x
        ws.xn[i] = x
        ws.c[i] = c
        ws.id[i] = id
    end
    return i
end

# u = sigma(t), v = u(1-u), log(v), without cancellation
@inline function sig(t)
    if t >= 0
        q = exp(-t)
        u = 1 / (1 + q)
        return u, q * u * u
    else
        q = exp(t)
        u = q / (1 + q)
        return u, u / (1 + q)
    end
end
@inline logv(t) = -abs(t) - 2 * log1p(exp(-abs(t)))

@inline function Jof(ws::Workspace, r::UnitRange{Int}, a)
    s = 0.0
    W = 0.0
    @inbounds for i in r
        t = ws.z[i] + a
        s += logv(t)
        _, v = sig(t)
        W += ws.wd[i] * v
    end
    return s - log(W)
end

"Close the group of the slots added since `first`; returns the group index (0 if empty)."
@inline function close_group!(ws::Workspace, first::Int)
    first > ws.n && return 0
    g = ws.ng += 1
    r = first:ws.n
    S = 0.0
    @inbounds for i in r
        S += ws.x0[i]
    end
    @inbounds begin
        ws.g1[g] = first
        ws.g2[g] = ws.n
        ws.gS[g] = S
        ws.gJ[g] = Jof(ws, r, 0.0)
    end
    return g
end

"Bounds (sum of lower, sum of upper) of a group."
@inline function group_box(ws::Workspace, g)
    L = 0.0
    U = 0.0
    @inbounds for i in ws.g1[g]:ws.g2[g]
        L += ws.l[i]
        U += ws.l[i] + ws.wd[i]
    end
    return L, U
end

"Set xn of group g to total S0 + E by the common logit shift; returns the log-Jacobian (-Inf if unreachable)."
function tilt!(ws::Workspace, g::Int, E::Float64)::Float64
    r = ws.g1[g]:ws.g2[g]
    if E == 0.0
        @inbounds for i in r
            ws.xn[i] = ws.x0[i]
        end
        return 0.0
    end
    m = length(r)
    target = ws.gS[g] + E
    L, U = group_box(ws, g)
    (target > L && target < U) || return -Inf
    if m == 1
        @inbounds ws.xn[r[1]] = target
        ws.slot_evals += 1
        return 0.0                              # J = log w - log w
    end
    lo, hi = -800.0, 800.0
    tol = 1e-13 * (U - L)
    # first Newton step from a = 0
    s = 0.0
    W = 0.0
    @inbounds for i in r
        _, v = sig(ws.z[i])
        W += ws.wd[i] * v
    end
    E > 0 ? (lo = 0.0) : (hi = 0.0)
    a = E / W
    (lo < a < hi) || (a = clamp(a, -30.0, 30.0))
    # Newton with bisection as the safeguard (rtsafe): bisect when the step leaves the bracket or does not at least
    # halve the previous one; this cannot creep, unlike "Newton while inside the bracket".
    it = 0
    step = hi - lo
    while true
        s = 0.0
        W = 0.0
        @inbounds for i in r
            u, v = sig(ws.z[i] + a)
            s += ws.l[i] + ws.wd[i] * u
            W += ws.wd[i] * v
        end
        it += 1
        d = s - target
        (abs(d) <= tol || it >= 200) && break
        d > 0 ? (hi = a) : (lo = a)
        an = a - d / W
        prev = step
        if lo < an < hi && 2abs(d) <= abs(prev * W)
            step = an - a
            a = an
        else
            step = (hi - lo) / 2
            a = lo + step
        end
        hi - lo <= 1e-15 * (1 + abs(a)) && break
    end
    ws.slot_evals += (it + 2) * m
    big = first(r)
    wb = -1.0
    s = 0.0
    lv = 0.0
    W = 0.0
    @inbounds for i in r
        t = ws.z[i] + a
        u, v = sig(t)
        ws.xn[i] = ws.l[i] + ws.wd[i] * u
        s += ws.xn[i]
        lv += logv(t)
        wv = ws.wd[i] * v
        W += wv
        wv > wb && (wb = wv; big = i)
    end
    abs(target - s) <= 1e-8 * (U - L) || error("tilt solve did not converge: residual $(target - s), target $target in ($L, $U)")
    @inbounds ws.xn[big] += target - s            # conservation to round-off
    return lv - log(W) - ws.gJ[g]
end

@inline function group_cost(ws::Workspace, g)
    c = 0.0
    @inbounds for i in ws.g1[g]:ws.g2[g]
        c += ws.c[i] * ws.xn[i]
    end
    return c
end

"Shrinkage slice draw of E from density exp(f(E)) on the bounded interval (lo, hi) containing 0. Returns (E, accepted)."
function slice_draw(rng, ws::Workspace, f::F, lo, hi) where {F}
    y = f(0.0) - randexp(rng)
    ws.draws += 1
    for _ in 1:200
        E = lo + (hi - lo) * rand(rng)
        ws.slice_evals += 1
        f(E) >= y && return E, true
        E < 0 ? (lo = E) : (hi = E)
    end
    return 0.0, false
end

"Exact draw from density exp(-k*x) on [lo, hi]."
@inline function trunc_exp(rng, k, lo, hi)
    d = hi - lo
    u = rand(rng)
    kd = k * d
    abs(kd) < 1e-12 && return lo + u * d
    if kd > 0
        return lo - log1p(u * expm1(-kd)) / k
    else
        return hi - log1p(u * expm1(kd)) / k        # mirror: k<0
    end
end
