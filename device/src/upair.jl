# Unit-rule random pairs in time (`:upair`), array form on host node arrays (C chains), the ground truth of a possible
# device version. Not scheduled in any driver. Check: device/scripts/upair_check.jl; test: device/test/test_upair.jl.
#
# Site: long storage column q, the gas column g of its node n, steps a ≠ b of the cycle. The state of charge rises by t
# at the cyclic instants a+1 … b (the plateau of `:slong`: energy from step a to step b), so only the steps a and b
# change power. The follower is the gas unit alone, with the linear unit rule of device/src/ehmm.jl: at each of the two
# steps the invariant c = y − j(e)/κ_g is kept (y the gas utilization, j the storage load, κ_g the gas capacity in MW),
# so the node's injection is unchanged while y stays in [0, 1] and otherwise the node's residual takes the rest.
#
# Measure. (e, y) → (e, c) is a triangular shear, y = c + j(e)/κ_g, piecewise linear with unit Jacobian determinant
# a.e., so π(e, y) de dy = π(e, c + j(e)/κ_g) de dc; the move is a translation of e along the indicator of the raised
# instants at fixed c: a line in (e, c) with flat measure, no Jacobian factor.
#
# Region. As `:slong` (docs/system/moves/storage.md, "first-exit region"): t is restricted to R = [−min e_j, 1 − max e_j]
# over the raised instants j, on which the interior steps (both instants raised) do not change. R is a property of the
# line (R(s(t′)) = R(s) − t′), and every point of the line outside R has a raised instant outside its box, so the Gibbs
# draw restricted to R for states in R and the identity for the other states (box guard) leave π invariant.
#
# Potential on R: F(t) = φ_a(t) + φ_b(t), the step potentials of ehmm.jl (`soc_c` of the step, `gen_c` of the gas unit,
# `bal_val` of the node), piecewise linear in t. The draw is exact: the breakpoints, F at each, piecewise exponential
# inverse CDF.
#
# Cost per draw: min/max of e over the raised instants by a plain scan, O(T) (a segment tree would make it O(log T));
# the line itself O(1) (at most `UPAIR_NB` breakpoints). Per unit and sweep with ndraw = T: O(T²) scan reads (cheap next
# to the line at T = 365; outside the scaling rule at fine steps without the tree).

"Upper bound of the number of breakpoints of a line (two steps × 8 kinks + the two ends)."
const UPAIR_NB = 18

"Scalar parameters of the pair (unit q, gas g) for chain c, from `ehmm_site_params` (the `gen_c`/`soc_c` arguments)."
function upair_params(M, ks, kg, q::Int, g::Int, n::Int)
    p = ehmm_site_params(M, ks, kg, EhmmSite(q, g, n, 1, 0.0))
    return [(; Δt=p.Δt, cv=p.cv, cshed=p.cshed, cdump=p.cdump, h=p.h, ηin=p.ηin, ηout=p.ηout, qt=p.qt, smc=p.smc, mc=p.mc,
              clo=p.clo, chi=p.chi, hv=p.hv, ks=p.ks[c], ws=p.ws[c], κg=p.κg[c], wg=p.wg[c], plo=p.plo[c]) for c in eachindex(p.ks)]
end

"Step potential (EUR) of SoC x → y with invariant cg and residual base rb (scalar parameters p)."
@inline upair_phi(p, x, y, cg, rb) =
    traj_phi(p.Δt, p.cv, p.cshed, p.cdump, p.h, p.ηin, p.ηout, p.qt, p.smc, p.ks, p.ws, p.κg, p.wg, p.mc, p.clo, p.chi,
             p.plo, p.hv, x, y, cg, rb)
@inline upair_load(p, x, y) = soc_j(soc_d(p.Δt, x, y, p.h, p.qt), p.ks, p.ηin, p.ηout)

"One line of a chain: ends of the two steps, invariants and residual bases."
struct UpairLine
    ea::Float64; ea1::Float64; eb::Float64; eb1::Float64
    cga::Float64; rba::Float64; cgb::Float64; rbb::Float64
    lo::Float64; hi::Float64      # the first-exit region R (0, 0 when the box guard holds the site)
    inbox::Bool
end

"Minimum and maximum of e[c, j] over the cyclic instants j = a+1 … b."
function upair_range(e, c::Int, a::Int, b::Int)
    T = size(e, 2)
    mn, mx = Inf, -Inf
    j = a
    @inbounds while j != b
        j = j == T ? 1 : j + 1
        v = e[c, j]
        mn = min(mn, v); mx = max(mx, v)
    end
    return mn, mx
end

"The line of chain c: e (C, T) SoC of the unit, y (C, T) gas utilization, r (C, T) residual of the node."
function upair_line(p, e, y, r, c::Int, a::Int, b::Int)
    T = size(e, 2)
    a1 = mod1(a + 1, T); b1 = mod1(b + 1, T)
    @inbounds begin
        ea, ea1, eb, eb1 = e[c, a], e[c, a1], e[c, b], e[c, b1]
        ya, yb, ra, rb = y[c, a], y[c, b], r[c, a], r[c, b]
    end
    ja, jb = upair_load(p, ea, ea1), upair_load(p, eb, eb1)
    cga, cgb = ya - ja / p.κg, yb - jb / p.κg
    rba = ra - ja + p.κg * clamp01(ya)
    rbb = rb - jb + p.κg * clamp01(yb)
    mn, mx = upair_range(e, c, a, b)
    lo, hi = -mn, 1.0 - mx
    inbox = lo <= 0.0 <= hi
    inbox || ((lo, hi) = (0.0, 0.0))
    return UpairLine(ea, ea1, eb, eb1, cga, rba, cgb, rbb, lo, hi, inbox)
end

"F(t) = φ_a(t) + φ_b(t) (EUR), valid for t in R."
@inline upair_F(p, l::UpairLine, t) = upair_phi(p, l.ea, l.ea1 + t, l.cga, l.rba) + upair_phi(p, l.eb + t, l.eb1, l.cgb, l.rbb)

"""
The kinks of one step in the storage power d (fraction of the rating): d = 0 (charge/discharge), the discharge limit
−1/ηout, the charge limit ηin, and the d at which the storage load j reaches: gas at 0, at capacity, at the vintage
split, and the residual's sign change below 0 or above capacity. Superfluous points only split a linear piece.
"""
function upair_dkinks!(d, p, cg, rb)
    d[1] = 0.0
    d[2] = p.ηout > 0 ? -1.0 / p.ηout : 0.0
    d[3] = p.ηin > 0 ? p.ηin : 0.0
    js = (-cg * p.κg, (1.0 - cg) * p.κg, (p.plo / p.κg - cg) * p.κg, -rb, p.κg - rb)
    for (i, j) in enumerate(js)
        x = j / p.ks
        d[3+i] = x > 0 ? (p.ηin > 0 ? x * p.ηin : 0.0) : (p.ηout > 0 ? x / p.ηout : 0.0)
    end
    return d
end

"Sorted breakpoints of F on [lo, hi] into ts (length ≥ UPAIR_NB); returns their number (lo and hi included)."
function upair_breaks!(ts, d, p, l::UpairLine)
    ts[1] = l.lo; n = 1
    (l.hi > l.lo) || return n
    ec, ec1 = clamp01(l.ea), clamp01(l.eb1)
    upair_dkinks!(d, p, l.cga, l.rba)
    for x in d
        t = (x + p.qt) * p.Δt / p.h + ec - l.ea1                 # step a: d = h (e_{a+1} + t − ē_a)/Δt − qt
        l.lo < t < l.hi && (n += 1; ts[n] = t)
    end
    upair_dkinks!(d, p, l.cgb, l.rbb)
    for x in d
        t = ec1 - l.eb - (x + p.qt) * p.Δt / p.h                 # step b: d = h (ē_{b+1} − e_b − t)/Δt − qt
        l.lo < t < l.hi && (n += 1; ts[n] = t)
    end
    n += 1; ts[n] = l.hi
    for i in 3:n-1                                               # insertion sort of the interior points
        v = ts[i]; k = i - 1
        while k >= 2 && ts[k] > v
            ts[k+1] = ts[k]; k -= 1
        end
        ts[k+1] = v
    end
    return n
end

"Log of ∫ exp(−β F) over a segment of width w on which F is linear from F0 to F1."
@inline function upair_logseg(F0, F1, w, β)
    s = β * abs(F1 - F0)
    return w > 0 ? -β * min(F0, F1) + log(w) + (s > 1e-8 ? log(-expm1(-s) / s) : -s / 2) : -Inf
end

"""
Inverse CDF at u ∈ (0, 1) of the density ∝ exp(−β F) with F piecewise linear through (ts[i], F[i]), i = 1…n.
lw: work vector of length ≥ n.
"""
function upair_invcdf(ts, F, n::Int, β, u, lw)
    m = -Inf
    @inbounds for i in 1:n-1
        lw[i] = upair_logseg(F[i], F[i+1], ts[i+1] - ts[i], β)
        m = max(m, lw[i])
    end
    tot = 0.0
    @inbounds for i in 1:n-1
        lw[i] = exp(lw[i] - m); tot += lw[i]
    end
    x = u * tot
    i = 1
    @inbounds while i < n - 1 && x >= lw[i]
        x -= lw[i]; i += 1
    end
    @inbounds v = lw[i] > 0 ? clamp(x / lw[i], 0.0, 1.0) : 0.0
    @inbounds w, s = ts[i+1] - ts[i], β * (F[i+1] - F[i])
    # fraction v of the segment's mass, density ∝ exp(−s z), z ∈ [0, 1]; for s < 0 mirrored (no overflow)
    z = if abs(s) <= 1e-8
        v
    elseif s > 0
        -log1p(v * expm1(-s)) / s
    else
        1.0 + log1p((1.0 - v) * expm1(s)) / (-s)
    end
    return @inbounds ts[i] + w * clamp(z, 0.0, 1.0)
end

"Work arrays of one thread."
struct UpairWork
    ts::Vector{Float64}; F::Vector{Float64}; lw::Vector{Float64}; d::Vector{Float64}
end
UpairWork() = UpairWork(zeros(UPAIR_NB), zeros(UPAIR_NB), zeros(UPAIR_NB), zeros(8))

"""
    upair_move!(e, y, r, p, c, a, b, β, u, W) -> (t, ΔF, inbox)

One draw of chain c at the site: e (C, T) the unit's states of charge, y (C, T) the gas unit's utilization, r (C, T)
the node's residual (all updated in place), p the chain's parameters (`upair_params`), u the uniform.
"""
function upair_move!(e, y, r, p, c::Int, a::Int, b::Int, β, u, W::UpairWork)
    l = upair_line(p, e, y, r, c, a, b)
    (l.hi > l.lo) || return (0.0, 0.0, l.inbox)
    n = upair_breaks!(W.ts, W.d, p, l)
    for i in 1:n
        W.F[i] = upair_F(p, l, W.ts[i])
    end
    t = upair_invcdf(W.ts, W.F, n, β, u, W.lw)
    t == 0.0 && return (0.0, 0.0, l.inbox)
    ΔF = upair_F(p, l, t) - upair_F(p, l, 0.0)
    upair_commit!(e, y, r, p, l, c, a, b, t)
    return (t, ΔF, l.inbox)
end

"Write the state at t: the raised instants, the gas utilization and the residual of the steps a and b."
function upair_commit!(e, y, r, p, l::UpairLine, c::Int, a::Int, b::Int, t)
    T = size(e, 2)
    j = a
    @inbounds while j != b
        j = j == T ? 1 : j + 1
        e[c, j] += t
    end
    for (τ, x0, x1, cg, rbase) in ((a, l.ea, l.ea1 + t, l.cga, l.rba), (b, l.eb + t, l.eb1, l.cgb, l.rbb))
        jn = upair_load(p, x0, x1)
        yn = cg + jn / p.κg
        @inbounds y[c, τ] = yn
        @inbounds r[c, τ] = rbase + jn - p.κg * clamp01(yn)
    end
    return nothing
end

"A unit of the sweep: storage column, gas column, node."
struct UpairUnit
    q::Int
    g::Int
    n::Int
end

"Tallies of a sweep per unit (all chains): draws, box-guarded draws, Σ|t| E (MWh), the moved energies sampled."
struct UpairStats
    draws::Vector{Int}
    guarded::Vector{Int}
    moved::Vector{Float64}
    sample::Vector{Vector{Float32}}   # |t| E in MWh of every `keep`-th draw
    dcost::Vector{Float64}            # Σ ΔF (EUR) per chain
end
UpairStats(nu, C) = UpairStats(zeros(Int, nu), zeros(Int, nu), zeros(nu), [Float32[] for _ in 1:nu], zeros(C))

"""
    upair_sweep!(e, ω, r, M, ks, kg, units, β, rngs; ndraw, keep) -> UpairStats

`ndraw` draws per unit and chain: a uniform on 1…T, the separation b − a uniform on 1…T−1. Units at one node share
the gas unit and the residual and are drawn one after another in a random interleaving; nodes run in parallel (their
columns are disjoint). `rngs`: one generator per node (length N). e (C,T,U_s), ω (C,T,U_g), r (C,T,N) updated in place.
"""
function upair_sweep!(e, ω, r, M, ks, kg, units::Vector{UpairUnit}, β, rngs; ndraw::Int=size(e, 2), keep::Int=37)
    C, T = size(e, 1), size(e, 2)
    st = UpairStats(length(units), C)
    dc = zeros(C, length(units))
    nodes = unique(u.n for u in units)
    Threads.@threads for n in nodes
        rng = rngs[n]
        mine = [i for i in eachindex(units) if units[i].n == n]
        ps = [upair_params(M, ks, kg, units[i].q, units[i].g, units[i].n) for i in mine]
        W = UpairWork()
        order = Random.shuffle!(rng, repeat(1:length(mine), ndraw))
        for k in order
            i = mine[k]; u = units[i]
            es, ys, rs_ = view(e, :, :, u.q), view(ω, :, :, u.g), view(r, :, :, u.n)
            for c in 1:C
                a = rand(rng, 1:T)
                b = mod1(a + rand(rng, 1:T-1), T)
                p = ps[k][c]
                t, ΔF, inbox = upair_move!(es, ys, rs_, p, c, a, b, β, rand(rng), W)
                MWh = abs(t) * p.ks * p.h
                st.draws[i] += 1
                st.guarded[i] += !inbox
                st.moved[i] += MWh
                st.draws[i] % keep == 0 && push!(st.sample[i], MWh)
                dc[c, i] += ΔF
            end
        end
    end
    st.dcost .= vec(sum(dc; dims=2))
    return st
end
