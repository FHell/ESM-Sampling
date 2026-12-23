# Gas exchanges between nodes with the flows re-routed (`:gpair`, `:rupair`), array form on host node arrays (C chains),
# the ground truth of a possible device version. Not scheduled in any driver. Models without line and link losses only.
# Check: device/scripts/gpair_check.jl; test: device/test/test_gpair.jl.
#
# Transfer templates. For every node i a fixed column: the angle change θ_i = L⁺(e_i − e_ref) (`ML.reroute!`, computed
# once) for a node of the reference AC component; for a node of another component one column per link that leads from its
# component towards the reference component (over the fewest links): the AC transfer to that link's end, the link
# (utilization ±1/cap), and the other end's first column (so components several links away are reached; a component with
# one node and direct links gets the column "link, then AC"). Moving 1 MW of injection from node n
# to node m changes θ and the link utilizations by (column of n) − (column of m); the column choice is drawn without
# looking at the state.
#
# `:gpair`, one step τ, gas units at two nodes n ≠ m: the output of the unit at n rises by t MW, that at m falls by t MW,
# and the flows carry t from n to m. y_n + t/κ_n, y_m − t/κ_m, θ + t Dθ, u + t Du at step τ.
# Invariant: while both units stay in their box every nodal residual is unchanged; beyond it the residual takes what the
# clamped output does not (the soft walls of the other linear moves of the sampler: the whole line, no hard region).
# Measure: a translation by t along a direction that does not depend on the state: Jacobian 1, and the exact draw from
# exp(−β F(t)) on the line is a Gibbs step. No storage enters, so no efficiency question.
#
# `:rupair`, the `:upair` line with the gas unit of any node m (uniform over the gas nodes, the storage node n included).
# The state of charge of unit q rises by t at the instants a+1 … b; at the steps a and b the unit's grid load changes by
# x_τ(t) = j_τ(t) − j_τ(0); the gas unit at m produces x_τ more and the flows carry x_τ from m to n:
# y_m + x_τ/κ_m, θ + x_τ (Dθ_m − Dθ_n), u + x_τ (Du_m − Du_n).
# Invariant: c = y_m − j_q/κ_m, θ − (Dθ_m − Dθ_n) j_q, u − (Du_m − Du_n) j_q at both steps. (e, y, θ, u) → (e, c, θ', u')
# is a triangular shear with unit Jacobian determinant a.e. (j is piecewise linear and only enters the other
# coordinates), so the move is a translation of e along the raised instants at fixed (c, θ', u'): no Jacobian factor.
# Efficiencies: the gas covers the grid-side load x_τ, which includes η_in and η_out, so no residual appears from them;
# x_a ≠ −x_b in general, and the fuel difference is part of F. With m = n the move is `:upair`.
# Region: the storage box as `:upair` (first-exit region of the raised instants, identity outside); the gas box soft.
#
# End kinds. Each end of a line is "gas" (the unit at the node follows, as above) or "residual" (no unit follows: the
# node's residual takes the change). The kinds are drawn uniformly and independently of the state (`kinds = true` in the
# sweeps). `:gpair`: the two ends n, m in the four combinations. `:rupair`: the followers of the two steps, each with its
# own node and kind — `follow = :own` both at the storage node (`:upair` with end kinds), `:free` independent nodes
# (uniform; gas ends over the gas nodes, residual ends over all nodes), `:same` one node for both steps (`:rupair`).
# Measure with kinds: the residual is not a coordinate (it is a function of the state). At a residual end y is left alone,
# so the invariant is θ − Dθ·x, u − Du·x (x = t for `:gpair`, the load change x_τ for the storage steps) with y itself
# fixed; the change of variables is again the identity on (y) and a shear in (θ, u): a translation along a
# state-independent direction (gpair) or along the raised instants of e (storage) at fixed invariants, Jacobian 1.
#
# A saturating link (|u| > 1) delivers cap·clamp(u) while the angles carry the nominal transfer: the residuals of its ends
# take the difference (part of F and of the cache; only templates through links, i.e. nodes of another AC component).
#
# Potential: piecewise linear in t (the generator terms and node balances of the changed steps, the line overloads and
# link limits of those steps, for `:rupair` also the two storage terms). Exact draw: all breakpoints, F at each, piecewise
# exponential inverse CDF (with the two exponential tails for `:gpair`).
#
# Cost per draw: the flows are dense, O(L log L) with L ∝ N lines (O(N) accepted for this test). `:gpair` with T·N_gas
# draws per sweep: O(T N² log N) per chain; `:rupair` with T draws per unit: O(T² N) range scans and O(T N² log N) lines.
# Both are outside the scaling rule in N.

"Transfer templates of a model without losses: columns (angles, line flows, link utilizations) per unit of injection."
struct GridTemplates
    Dθ::Matrix{Float64}            # (N, K)
    Df::Matrix{Float64}            # (L, K) line flows
    Du::Matrix{Float64}            # (U_l, K) link utilizations
    cols::Vector{Vector{Int}}      # columns of each node
    bus0::Vector{Int}; bus1::Vector{Int}
    lb::Vector{Float64}; ls::Vector{Float64}
    cap::Vector{Float64}           # link capacities
    lbus0::Vector{Int}; lbus1::Vector{Int}
    ψU::Vector{Float64}; ψd::Vector{Float64}; ψs0::Float64     # line overload s·ψ(|f|/s), the hinge sum of the model
end

function grid_templates(M, sys)
    (maximum(M.lα; init=0.0) == 0 && all(==(1.0), M.η)) || error("gpair: models without line and link losses only")
    N = M.N
    GS = ML.GridSolver(sys)
    ref = 1; rc = GS.comp[ref]
    lb, ls = Float64.(M.lb), Float64.(M.ls)
    bus0, bus1 = collect(Int, sys.line_bus0), collect(Int, sys.line_bus1)
    Ul = length(M.kcap)
    θs, us = Vector{Float64}[], Vector{Float64}[]
    cols = [Int[] for _ in 1:N]
    angle(i, a) = (x = zeros(N); i == a || ML.reroute!(x, GS, i, a); x)        # injection at i, withdrawal at a
    # distance of every AC component from the reference component over the links
    ends = collect(zip(collect(Int, sys.link_bus0), collect(Int, sys.link_bus1)))
    depth = Dict(rc => 0)
    d = 0
    while true
        new = Int[]
        for (a, b) in ends, (x, y) in ((a, b), (b, a))
            get(depth, GS.comp[x], -1) == d && !haskey(depth, GS.comp[y]) && push!(new, GS.comp[y])
        end
        isempty(new) && break
        d += 1
        foreach(c -> depth[c] = d, new)
    end
    # the columns of node i, the components nearer to the reference first
    for i in sort(1:N; by=i -> (get(depth, GS.comp[i], typemax(Int)), i))
        c = GS.comp[i]
        haskey(depth, c) || error("gpair: node $i has no path of links to the reference component")
        if c == rc
            push!(θs, angle(i, ref)); push!(us, zeros(Ul)); push!(cols[i], length(θs))
            continue
        end
        for k in 1:Ul                                   # one column per link towards the reference component
            a, b = ends[k]
            near, far, sgn = GS.comp[a] == c ? (a, b, 1.0) : (b, a, -1.0)       # sgn: shipping from `near` to `far`
            (GS.comp[near] == c && get(depth, GS.comp[far], -1) == depth[c] - 1) || continue
            M.kcap[k] > 0 || continue
            j = cols[far][1]                            # one fixed way on from `far`
            u = copy(us[j]); u[k] += sgn / M.kcap[k]
            push!(θs, angle(i, near) .+ θs[j]); push!(us, u); push!(cols[i], length(θs))
        end
        isempty(cols[i]) && error("gpair: node $i has no usable link towards the reference component")
    end
    Dθ = reduce(hcat, θs); Du = reduce(hcat, us)
    Df = [lb[e] * (Dθ[bus0[e], k] - Dθ[bus1[e], k]) for e in eachindex(lb), k in axes(Dθ, 2)]
    Df[abs.(Df) .< 1e-10] .= 0.0
    return GridTemplates(Dθ, Df, Du, cols, bus0, bus1, lb, ls, Float64.(M.kcap), collect(Int, sys.link_bus0), collect(Int, sys.link_bus1),
                         Float64.(M.ψ.U), Float64.(M.ψ.d), Float64(M.ψ.s0))
end

"Gas units of the nodes: column per node (0: none) and the `gen_c` parameters per (chain, node)."
struct GasNodes{P}
    g::Vector{Int}
    nodes::Vector{Int}             # nodes with a gas unit
    p::Matrix{P}                   # (C, N)
end

function gas_nodes(M, kg, gas::Dict{Int,Int})
    C = size(kg, 1)
    mk(c, g) = begin
        oldfirst = M.gmc0[g] <= M.gmc[g]
        κ = M.gav[g] * kg[c, g]
        q = min(M.gk0[g], kg[c, g])
        (; κ, w=kg[c, g] + M.κ0, mc=M.gmc[g], clo=oldfirst ? M.gmc0[g] : M.gmc[g], chi=oldfirst ? M.gmc[g] : M.gmc0[g],
           plo=M.gav[g] * (oldfirst ? q : kg[c, g] - q), hv=Float64((M.gk0[g] > 0) & (M.gmc0[g] != M.gmc[g])))
    end
    nodes = sort([n for (n, g) in gas if all(M.gav[g] * kg[c, g] >= 1.0 for c in 1:C)])
    g = [n in nodes ? gas[n] : 0 for n in 1:M.N]
    p = [mk(c, g[n] > 0 ? g[n] : gas[nodes[1]]) for c in 1:C, n in 1:M.N]
    return GasNodes(g, nodes, p)
end

# ---------------------------------------------------------------------------
# line and link overloads along a transfer
# ---------------------------------------------------------------------------

"Λ(x): the line and link overload cost (EUR) of one step after moving x MW along a template difference; piecewise linear."
mutable struct LineFn
    f0::Vector{Float64}; u0::Vector{Float64}
    ca::Int; cb::Int
    k::Vector{Tuple{Float64,Float64}}   # (knot, slope jump)
    x::Vector{Float64}; v::Vector{Float64}
    sl::Float64; sr::Float64
    n::Int
    links::Vector{Tuple{Int,Float64}}   # (link, du per unit) of the direction
end
LineFn(L, Ul, J) = LineFn(zeros(L), zeros(Ul), 0, 0, Tuple{Float64,Float64}[], zeros(2(J * L + Ul)), zeros(2(J * L + Ul)), 0.0, 0.0,
                          0, Tuple{Int,Float64}[])

"""
What the links of the direction fail to deliver at node i after x (MW of demand added): the injection of a link is
cap·clamp(u), while the angles carry the nominal transfer, so beyond |u| = 1 the residuals of its ends take the rest.
"""
@inline function link_short(G::GridTemplates, F::LineFn, i, x)
    s = 0.0
    @inbounds for (k, du) in F.links
        sgn = i == G.lbus0[k] ? -1.0 : i == G.lbus1[k] ? 1.0 : 0.0
        sgn == 0.0 && continue
        u0, u1 = F.u0[k], F.u0[k] + x * du
        s += sgn * G.cap[k] * ((u1 - clamp(u1, -1.0, 1.0)) - (u0 - clamp(u0, -1.0, 1.0)))
    end
    return s
end

"Line overload of flow f on line e, in units of power (s ψ(|f|/s))."
@inline function line_over(G::GridTemplates, e, f)
    a = abs(f); s = G.ls[e]
    v = G.ψs0 * a
    @inbounds for j in eachindex(G.ψU)
        v += G.ψd[j] * max(a - G.ψU[j] * s, 0.0)
    end
    return v
end

"Direct evaluation at x: (line overload, link overload) in EUR."
function line_cost(G::GridTemplates, F::LineFn, x, cvdt)
    l = 0.0; u = 0.0
    @inbounds for e in eachindex(G.ls)
        l += line_over(G, e, F.f0[e] + x * (G.Df[e, F.ca] - G.Df[e, F.cb]))
    end
    @inbounds for k in eachindex(G.cap)
        u += G.cap[k] * max(abs(F.u0[k] + x * (G.Du[k, F.ca] - G.Du[k, F.cb])) - 1.0, 0.0)
    end
    return cvdt * l, cvdt * u
end

"Set up Λ of step τ of chain c (θ (C,T,N), u (C,T,U_l)) for the direction column ca − column cb."
function linefn!(F::LineFn, G::GridTemplates, θ, u, c::Int, τ::Int, ca::Int, cb::Int, cvdt)
    F.ca = ca; F.cb = cb
    empty!(F.k); empty!(F.links)
    @inbounds for e in eachindex(G.ls)
        f = G.lb[e] * (θ[c, τ, G.bus0[e]] - θ[c, τ, G.bus1[e]])
        F.f0[e] = f
        d = G.Df[e, ca] - G.Df[e, cb]
        abs(d) > 1e-9 || continue
        for h in eachindex(G.ψU)
            j = cvdt * G.ψd[h] * abs(d)
            push!(F.k, ((-G.ψU[h] * G.ls[e] - f) / d, j), ((G.ψU[h] * G.ls[e] - f) / d, j))
        end
        G.ψs0 != 0 && push!(F.k, (-f / d, 2cvdt * G.ψs0 * abs(d)))
    end
    @inbounds for k in eachindex(G.cap)
        F.u0[k] = u[c, τ, k]
        d = G.Du[k, ca] - G.Du[k, cb]
        d != 0 || continue
        push!(F.links, (k, d))
        j = cvdt * G.cap[k] * abs(d)
        push!(F.k, ((-1.0 - F.u0[k]) / d, j), ((1.0 - F.u0[k]) / d, j))
    end
    F.n = length(F.k)
    F.n == 0 && return F
    sort!(F.k; alg=QuickSort, by=first)
    tot = 0.0
    for (_, j) in F.k
        tot += j
    end
    F.sl, F.sr = -tot / 2, tot / 2
    # values accumulated outward from x = 0 (a knot of a nearly unaffected line lies very far out: accumulating from
    # there would cancel)
    v0 = sum(line_cost(G, F, 0.0, cvdt))
    i0 = 0                                  # number of knots below 0
    s0 = F.sl                               # slope at 0
    @inbounds for i in 1:F.n
        F.x[i] = F.k[i][1]
        F.x[i] < 0 || continue
        i0 = i; s0 += F.k[i][2]
    end
    x, v, s = 0.0, v0, s0
    @inbounds for i in i0+1:F.n
        v += s * (F.x[i] - x); x = F.x[i]; F.v[i] = v
        s += F.k[i][2]
    end
    x, v, s = 0.0, v0, s0
    @inbounds for i in i0:-1:1
        v -= s * (x - F.x[i]); x = F.x[i]; F.v[i] = v
        s -= F.k[i][2]
    end
    return F
end

"Λ(x) from the knots (binary search)."
function (F::LineFn)(x)
    n = F.n
    n == 0 && return 0.0
    @inbounds begin
        x <= F.x[1] && return F.v[1] + F.sl * (x - F.x[1])
        x >= F.x[n] && return F.v[n] + F.sr * (x - F.x[n])
        i = searchsortedlast(view(F.x, 1:n), x)
        w = F.x[i+1] - F.x[i]
        return w > 0 ? F.v[i] + (F.v[i+1] - F.v[i]) * ((x - F.x[i]) / w) : F.v[i]
    end
end

# ---------------------------------------------------------------------------
# generator + balance part of one node and step
# ---------------------------------------------------------------------------

"Output change of the gas unit (MW) when its utilization goes from y to y + x/κ."
@inline gas_dp(p, y, x) = p.κ * (clamp01(y + x / p.κ) - clamp01(y))
"gen_c of the unit at utilization y + x/κ plus the node's balance when its non-gas demand rises by dem."
@inline function gas_bal(M, p, y, r, x, dem)
    return gen_c(M.Δt, M.c_viol, y + x / p.κ, p.κ, p.w, p.mc, p.clo, p.chi, p.plo, p.hv) +
           bal_val(M.Δt, M.c_shed, M.c_dump, r + dem - gas_dp(p, y, x))
end

"Draw of x (the gas change in MW): kinks of the box, the vintage split, and the residual's sign when `follow` (dem = x) or not (dem = −x)."
@inline function gas_kinks(p, y, r)
    yc = clamp01(y)
    return (-y * p.κ, (1.0 - y) * p.κ, (p.plo / p.κ - y) * p.κ, p.κ * (1.0 - yc) - r, -r - p.κ * yc)
end

# ---------------------------------------------------------------------------
# exact draw from exp(−β F), F piecewise linear through (ts[i], F[i]), with optional exponential tails
# ---------------------------------------------------------------------------

"""
Inverse CDF at u ∈ (0, 1). sl, sr > 0: the outward slopes of the two tails (0: no tail, the line ends there).
"""
function pl_invcdf(ts, F, n::Int, sl, sr, β, u, lw)
    lL = sl > 0 ? -β * F[1] - log(β * sl) : -Inf
    lR = sr > 0 ? -β * F[n] - log(β * sr) : -Inf
    m = max(lL, lR)
    @inbounds for i in 1:n-1
        lw[i] = upair_logseg(F[i], F[i+1], ts[i+1] - ts[i], β)
        m = max(m, lw[i])
    end
    wL, wR = exp(lL - m), exp(lR - m)
    tot = wL + wR
    @inbounds for i in 1:n-1
        lw[i] = exp(lw[i] - m); tot += lw[i]
    end
    x = u * tot
    x < wL && return ts[1] + log(max(x / wL, 1e-300)) / (β * sl)
    x -= wL
    i = 1
    @inbounds while i <= n - 1 && x >= lw[i]
        x -= lw[i]; i += 1
    end
    if i > n - 1
        wR > 0 && return ts[n] - log1p(-clamp(x / wR, 0.0, 1.0 - 1e-16)) / (β * sr)
        return ts[n]
    end
    @inbounds v = lw[i] > 0 ? clamp(x / lw[i], 0.0, 1.0) : 0.0
    @inbounds w, s = ts[i+1] - ts[i], β * (F[i+1] - F[i])
    z = abs(s) <= 1e-8 ? v : s > 0 ? -log1p(v * expm1(-s)) / s : 1.0 + log1p((1.0 - v) * expm1(s)) / (-s)
    return @inbounds ts[i] + w * clamp(z, 0.0, 1.0)
end

"Work arrays of one thread."
mutable struct GpairWork
    ts::Vector{Float64}; F::Vector{Float64}; lw::Vector{Float64}; d::Vector{Float64}
    A::LineFn; B::LineFn
    sl::Float64; sr::Float64; n::Int
end
function GpairWork(G::GridTemplates)
    L, Ul = length(G.ls), length(G.cap)
    J = length(G.ψU) + 1
    nb = 4(J * L + Ul) + 80
    return GpairWork(zeros(nb), zeros(nb), zeros(nb), zeros(8), LineFn(L, Ul, J), LineFn(L, Ul, J), 0.0, 0.0, 0)
end

"Append (from ts[k+1] on) the zeros of f, linear between the sorted points ts[1:n] and beyond them; returns the new count."
function add_zeros!(ts, n, f, k=n)
    a, fa = ts[1], f(ts[1])
    for i in 2:n
        b, fb = ts[i], f(ts[i])
        fa * fb < 0 && (k += 1; ts[k] = a - fa * (b - a) / (fb - fa))
        a, fa = b, fb
    end
    for (x, dir) in ((ts[1], -1.0), (ts[n], 1.0))
        f0, s = f(x), (f(x + dir * 1000.0) - f(x)) / 1000.0
        (f0 * s < 0 && abs(s) > 1e-6) && (k += 1; ts[k] = x - dir * f0 / s)
    end
    return k
end

# ---------------------------------------------------------------------------
# :gpair
# ---------------------------------------------------------------------------

"One gpair line of chain c: the two nodes, their gas parameters and state at step τ."
struct GpairLine{P}
    τ::Int; n::Int; m::Int
    pn::P; pm::P
    yn::Float64; ym::Float64; rn::Float64; rm::Float64
    G::GridTemplates
    others::Vector{Tuple{Int,Float64}}   # (node, residual) of the link ends other than n and m
    kn::Bool; km::Bool                   # end kinds: true "gas", false "residual"
end

"The link ends of the direction that are neither n nor m, with their residuals at step τ."
function link_others(G::GridTemplates, F::LineFn, r, c, τ, n, m)
    out = Tuple{Int,Float64}[]
    for (k, _) in F.links, i in (G.lbus0[k], G.lbus1[k])
        (i == n || i == m || any(o -> o[1] == i, out)) && continue
        push!(out, (i, r[c, τ, i]))
    end
    return out
end

"Gas utilization of node n at step τ (0 without a gas unit: only residual ends use such a node)."
@inline node_y(y, N::GasNodes, c, τ, n) = N.g[n] > 0 ? y[c, τ, N.g[n]] : 0.0

function gpair_line!(W::GpairWork, G, N::GasNodes, θ, u, y, r, M, c, τ, n, m, cn, cm; kn::Bool=true, km::Bool=true)
    ((kn && N.g[n] == 0) || (km && N.g[m] == 0)) && error("gpair: a gas end at a node without a gas unit")
    linefn!(W.A, G, θ, u, c, τ, cn, cm, M.c_viol * M.Δt)
    return GpairLine(τ, n, m, N.p[c, n], N.p[c, m], node_y(y, N, c, τ, n), node_y(y, N, c, τ, m), r[c, τ, n], r[c, τ, m], G,
                     link_others(G, W.A, r, c, τ, n, m), kn, km)
end

"One end: the follower's generator term and the node's balance (gas), or the balance alone (residual); dem = x."
@inline end_bal(M, gas::Bool, p, y, r, x) = gas ? gas_bal(M, p, y, r, x, x) : bal_val(M.Δt, M.c_shed, M.c_dump, r + x)
"What the end's residual takes of the change x."
@inline end_res(gas::Bool, p, y, x) = gas ? x - gas_dp(p, y, x) : x

"Generator and balance terms of the two nodes (and of the other ends of the links) at t."
@inline function gpair_nodes(M, W::GpairWork, l::GpairLine, t)
    A = W.A
    v = end_bal(M, l.kn, l.pn, l.yn, l.rn + link_short(l.G, A, l.n, t), t) +
        end_bal(M, l.km, l.pm, l.ym, l.rm + link_short(l.G, A, l.m, t), -t)
    for (i, r) in l.others
        v += bal_val(M.Δt, M.c_shed, M.c_dump, r + link_short(l.G, A, i, t))
    end
    return v
end

"F(t): the node terms plus the line and link overloads."
@inline gpair_F(M, W::GpairWork, l::GpairLine, t) = gpair_nodes(M, W, l, t) + W.A(t)

"Breakpoints (sorted, into W.ts), F at them (W.F) and the outward slopes of the tails."
function gpair_breaks!(W::GpairWork, M, l::GpairLine)
    ts = W.ts; n = 0
    if l.kn
        for x in gas_kinks(l.pn, l.yn, l.rn)
            n += 1; ts[n] = x
        end
    else
        n += 1; ts[n] = -l.rn
    end
    if l.km
        for x in gas_kinks(l.pm, l.ym, l.rm)
            n += 1; ts[n] = -x
        end
    else
        n += 1; ts[n] = l.rm
    end
    A = W.A
    @inbounds for i in 1:A.n
        n += 1; ts[n] = A.x[i]
    end
    sort!(view(ts, 1:n); alg=QuickSort)
    if !isempty(A.links)                       # the residuals' sign changes where a link saturates: found per segment
        rn(t) = l.rn + link_short(l.G, A, l.n, t) + end_res(l.kn, l.pn, l.yn, t)
        rm(t) = l.rm + link_short(l.G, A, l.m, t) + end_res(l.km, l.pm, l.ym, -t)
        n0 = n
        n = add_zeros!(ts, n0, rn, n)
        n = add_zeros!(ts, n0, rm, n)
        for (i, r) in l.others
            n = add_zeros!(ts, n0, t -> r + link_short(l.G, A, i, t), n)
        end
        sort!(view(ts, 1:n); alg=QuickSort)
    end
    for i in 1:n
        W.F[i] = gpair_F(M, W, l, ts[i])
    end
    δ = 1000.0
    W.sl = (gpair_F(M, W, l, ts[1] - δ) - W.F[1]) / δ
    W.sr = (gpair_F(M, W, l, ts[n] + δ) - W.F[n]) / δ
    (W.sl > 0 && W.sr > 0) || error("gpair: a tail that does not rise (slopes $(W.sl), $(W.sr))")
    W.n = n
    return n
end

"Add the links' undelivered power to the residuals of their ends (call before u is moved)."
function link_residuals!(r, u, G::GridTemplates, c, τ, ca, cb, x)
    @inbounds for k in eachindex(G.cap)
        d = G.Du[k, ca] - G.Du[k, cb]
        d != 0 || continue
        u0, u1 = u[c, τ, k], u[c, τ, k] + x * d
        s = G.cap[k] * ((u1 - clamp(u1, -1.0, 1.0)) - (u0 - clamp(u0, -1.0, 1.0)))
        r[c, τ, G.lbus0[k]] -= s
        r[c, τ, G.lbus1[k]] += s
    end
    return nothing
end

"Write the state at t."
function gpair_commit!(θ, u, y, r, G, N::GasNodes, l::GpairLine, c, cn, cm, t)
    τ = l.τ
    r[c, τ, l.n] += end_res(l.kn, l.pn, l.yn, t)
    r[c, τ, l.m] += end_res(l.km, l.pm, l.ym, -t)
    link_residuals!(r, u, G, c, τ, cn, cm, t)
    l.kn && (y[c, τ, N.g[l.n]] = l.yn + t / l.pn.κ)
    l.km && (y[c, τ, N.g[l.m]] = l.ym - t / l.pm.κ)
    @inbounds for i in axes(G.Dθ, 1)
        θ[c, τ, i] += t * (G.Dθ[i, cn] - G.Dθ[i, cm])
    end
    @inbounds for k in axes(G.Du, 1)
        d = G.Du[k, cn] - G.Du[k, cm]
        d != 0 && (u[c, τ, k] += t * d)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# :rupair
# ---------------------------------------------------------------------------

"A storage unit of the sweep: column and node."
struct RUnit
    q::Int
    n::Int
end

"One rupair line: the storage ends of the two steps and the two followers' states (step a: node ma, b: node mb)."
struct RupairLine{S,P}
    p::S; pa::P; pb::P
    n::Int; ma::Int; mb::Int; a::Int; b::Int
    ka::Bool; kb::Bool                                               # follower kinds: true "gas", false "residual"
    cols_a::Tuple{Int,Int}; cols_b::Tuple{Int,Int}                   # (column of n, column of the follower) per step
    ea::Float64; ea1::Float64; eb::Float64; eb1::Float64
    ja::Float64; jb::Float64
    ya::Float64; yb::Float64; ra::Float64; rb::Float64
    lo::Float64; hi::Float64; inbox::Bool
    G::GridTemplates
    oa::Vector{Tuple{Int,Float64}}; ob::Vector{Tuple{Int,Float64}}   # other link ends of the steps a and b
    rna::Float64; rnb::Float64                                       # residuals of the storage node (links only)
end

"""
The line: the follower of step a at node m (columns cn, cm), that of step b at node mb (cnb, cmb; default the same), of
kinds ka, kb.
"""
function rupair_line!(W::GpairWork, G, N::GasNodes, p, θ, u, e, y, r, M, c, n, m, a, b, cn, cm; mb::Int=m, cnb::Int=cn,
                      cmb::Int=cm, ka::Bool=true, kb::Bool=true)
    T = size(e, 2)
    a1 = mod1(a + 1, T); b1 = mod1(b + 1, T)
    cvdt = M.c_viol * M.Δt
    ((ka && N.g[m] == 0) || (kb && N.g[mb] == 0)) && error("rupair: a gas follower at a node without a gas unit")
    for (F, mm, cc, cf, τ) in ((W.A, m, cn, cm, a), (W.B, mb, cnb, cmb, b))
        if mm != n
            linefn!(F, G, θ, u, c, τ, cf, cc, cvdt)
        else
            F.n = 0; empty!(F.links)
        end
    end
    ea, ea1, eb, eb1 = e[c, a], e[c, a1], e[c, b], e[c, b1]
    mn, mx = upair_range(e, c, a, b)
    lo, hi = -mn, 1.0 - mx
    inbox = lo <= 0.0 <= hi
    inbox || ((lo, hi) = (0.0, 0.0))
    return RupairLine(p, N.p[c, m], N.p[c, mb], n, m, mb, a, b, ka, kb, (cn, cm), (cnb, cmb), ea, ea1, eb, eb1,
                      upair_load(p, ea, ea1), upair_load(p, eb, eb1), node_y(y, N, c, a, m), node_y(y, N, c, b, mb),
                      r[c, a, m], r[c, b, mb], lo, hi, inbox, G,
                      link_others(G, W.A, r, c, a, n, m), link_others(G, W.B, r, c, b, n, mb), r[c, a, n], r[c, b, n])
end

@inline rupair_x(l::RupairLine, t) = (upair_load(l.p, l.ea, l.ea1 + t) - l.ja, upair_load(l.p, l.eb + t, l.eb1) - l.jb)

"The storage terms of the two steps (EUR)."
@inline function rupair_storage(l::RupairLine, t)
    p = l.p
    return soc_c(p.Δt, p.cv, l.ea, l.ea1 + t, p.ks, p.ws, p.h, p.ηin, p.ηout, p.qt, p.smc) +
           soc_c(p.Δt, p.cv, l.eb + t, l.eb1, p.ks, p.ws, p.h, p.ηin, p.ηout, p.qt, p.smc)
end

"Follower and balance terms of one step when the load changes by x (with a saturating link: the other ends too)."
@inline function rupair_nodes(M, l::RupairLine, F::LineFn, m, gas::Bool, pg, y0, r, rn, others, x)
    v = end_bal(M, gas, pg, y0, r + link_short(l.G, F, m, x), x)
    isempty(F.links) && return v
    l.n != m && (v += bal_val(M.Δt, M.c_shed, M.c_dump, rn + link_short(l.G, F, l.n, x)))
    for (i, ri) in others
        v += bal_val(M.Δt, M.c_shed, M.c_dump, ri + link_short(l.G, F, i, x))
    end
    return v
end

"The node terms of the two steps at the load changes xa, xb."
@inline rupair_ends(M, W::GpairWork, l::RupairLine, xa, xb) =
    rupair_nodes(M, l, W.A, l.ma, l.ka, l.pa, l.ya, l.ra, l.rna, l.oa, xa) +
    rupair_nodes(M, l, W.B, l.mb, l.kb, l.pb, l.yb, l.rb, l.rnb, l.ob, xb)

"F(t) for t in R: storage terms, the node terms and the overloads of the two steps."
@inline function rupair_F(M, W::GpairWork, l::RupairLine, t)
    xa, xb = rupair_x(l, t)
    return rupair_storage(l, t) + rupair_ends(M, W, l, xa, xb) + W.A(xa) + W.B(xb)
end

"Add the t at which the load of step a (up = true) or b changes by x, if it lies inside (lo, hi)."
@inline function rupair_push!(ts, n, l::RupairLine, x, up::Bool)
    p = l.p
    v = ((up ? l.ja : l.jb) + x) / p.ks
    d = if v > 0
        p.ηin > 0 ? v * p.ηin : return n
    elseif v < 0
        (p.ηout > 0 && v >= -1.0) ? v / p.ηout : return n
    else
        0.0
    end
    t = up ? (d + p.qt) * p.Δt / p.h + clamp01(l.ea) - l.ea1 : clamp01(l.eb1) - l.eb - (d + p.qt) * p.Δt / p.h
    l.lo < t < l.hi && (n += 1; ts[n] = t)
    return n
end

function rupair_breaks!(W::GpairWork, M, l::RupairLine)
    ts = W.ts; p = l.p
    n = 1; ts[1] = l.lo
    W.sl = 0.0; W.sr = 0.0
    if l.hi > l.lo
        d = W.d
        d1, d2, d3 = 0.0, p.ηout > 0 ? -1.0 / p.ηout : 0.0, p.ηin > 0 ? p.ηin : 0.0
        for x in (d1, d2, d3)
            t = (x + p.qt) * p.Δt / p.h + clamp01(l.ea) - l.ea1
            l.lo < t < l.hi && (n += 1; ts[n] = t)
            t = clamp01(l.eb1) - l.eb - (x + p.qt) * p.Δt / p.h
            l.lo < t < l.hi && (n += 1; ts[n] = t)
        end
        if l.ka
            for x in gas_kinks(l.pa, l.ya, l.ra)
                n = rupair_push!(ts, n, l, x, true)
            end
        else
            n = rupair_push!(ts, n, l, -l.ra, true)
        end
        if l.kb
            for x in gas_kinks(l.pb, l.yb, l.rb)
                n = rupair_push!(ts, n, l, x, false)
            end
        else
            n = rupair_push!(ts, n, l, -l.rb, false)
        end
        @inbounds for i in 1:W.A.n
            n = rupair_push!(ts, n, l, W.A.x[i], true)
        end
        @inbounds for i in 1:W.B.n
            n = rupair_push!(ts, n, l, W.B.x[i], false)
        end
        # residual sign changes where a link saturates: zeros in x, from the kinks of x, then mapped to t
        for (F, m, gas, pg, y0, r, rn, others, up) in ((W.A, l.ma, l.ka, l.pa, l.ya, l.ra, l.rna, l.oa, true),
                                                      (W.B, l.mb, l.kb, l.pb, l.yb, l.rb, l.rnb, l.ob, false))
            isempty(F.links) && continue
            xs = W.lw
            k = 0
            if gas
                for x in gas_kinks(pg, y0, r)[1:3]
                    k += 1; xs[k] = x
                end
            else
                k += 1; xs[k] = -r
            end
            for i in 1:F.n
                k += 1; xs[k] = F.x[i]
            end
            sort!(view(xs, 1:k); alg=QuickSort)
            k0 = k
            k = add_zeros!(xs, k0, x -> r + link_short(l.G, F, m, x) + end_res(gas, pg, y0, x), k)
            k = add_zeros!(xs, k0, x -> rn + link_short(l.G, F, l.n, x), k)
            for (i, ri) in others
                k = add_zeros!(xs, k0, x -> ri + link_short(l.G, F, i, x), k)
            end
            for i in k0+1:k
                n = rupair_push!(ts, n, l, xs[i], up)
            end
        end
        n += 1; ts[n] = l.hi
        sort!(view(ts, 1:n); alg=QuickSort)
    end
    for i in 1:n
        W.F[i] = rupair_F(M, W, l, ts[i])
    end
    W.n = n
    return n
end

"Write the state at t: the raised instants, the followers, the flows and the follower nodes' residuals of the steps a, b."
function rupair_commit!(θ, u, e, y, r, G, N::GasNodes, l::RupairLine, c, t)
    T = size(e, 2)
    j = l.a
    @inbounds while j != l.b
        j = j == T ? 1 : j + 1
        e[c, j] += t
    end
    xa, xb = rupair_x(l, t)
    for (τ, x, y0, m, gas, pg, (cn, cm)) in ((l.a, xa, l.ya, l.ma, l.ka, l.pa, l.cols_a), (l.b, xb, l.yb, l.mb, l.kb, l.pb, l.cols_b))
        r[c, τ, m] += end_res(gas, pg, y0, x)
        gas && (y[c, τ, N.g[m]] = y0 + x / pg.κ)
        m == l.n && continue
        link_residuals!(r, u, G, c, τ, cm, cn, x)
        @inbounds for i in axes(G.Dθ, 1)
            θ[c, τ, i] += x * (G.Dθ[i, cm] - G.Dθ[i, cn])
        end
        @inbounds for k in axes(G.Du, 1)
            d = G.Du[k, cm] - G.Du[k, cn]
            d != 0 && (u[c, τ, k] += x * d)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# which wall ends the conditional
# ---------------------------------------------------------------------------

const WALLS = ("gas box", "line limit", "link limit", "storage term", "reservoir", "open tail")

"""
For each side of the minimum of F: the first place where F is `nats`/β above it, and which part of F has risen most
there (the reservoir: the region ends first). parts(t) -> (gas and balance, lines, links, storage). Tallies into cnt.
"""
function wall_tally!(cnt, W::GpairWork, β, parts; nats=3.0)
    n = W.n
    imin = argmin(view(W.F, 1:n))
    lim = W.F[imin] + nats / β
    p0 = parts(W.ts[imin])
    for dir in (-1, 1)
        i = imin
        t = NaN
        while 1 <= i + dir <= n
            if W.F[i+dir] >= lim
                t = W.ts[i] + (W.ts[i+dir] - W.ts[i]) * (lim - W.F[i]) / (W.F[i+dir] - W.F[i])
                break
            end
            i += dir
        end
        if isnan(t)
            s = dir < 0 ? W.sl : W.sr
            if s > 0
                t = W.ts[i] + dir * (lim - W.F[i]) / s
            else
                cnt[5] += 1
                continue
            end
        end
        d = parts(t) .- p0
        cnt[argmax(collect(d))] += 1
    end
    return nothing
end

"(gas and balance, lines, links, storage) of the gpair line at t."
function gpair_parts(M, G, W, l::GpairLine, t)
    ll, lk = line_cost(G, W.A, t, M.c_viol * M.Δt)
    return (gpair_nodes(M, W, l, t), ll, lk, 0.0)
end
function rupair_parts(M, G, W, l::RupairLine, t)
    xa, xb = rupair_x(l, t)
    cvdt = M.c_viol * M.Δt
    a = W.A.n > 0 ? line_cost(G, W.A, xa, cvdt) : (0.0, 0.0)
    b = W.B.n > 0 ? line_cost(G, W.B, xb, cvdt) : (0.0, 0.0)
    return (rupair_ends(M, W, l, xa, xb), a[1] + b[1], a[2] + b[2], rupair_storage(l, t))
end

# ---------------------------------------------------------------------------
# sweeps
# ---------------------------------------------------------------------------

"Tallies of a sweep: draws, Σ moved energy (MWh), a sample of it, the wall counts and Σ ΔF per chain (EUR)."
mutable struct GStats
    draws::Int
    held::Int
    moved::Float64
    sample::Vector{Float32}
    walls::Vector{Int}
    dcost::Vector{Float64}
end
GStats(C) = GStats(0, 0, 0.0, Float32[], zeros(Int, length(WALLS)), zeros(C))

function gmerge(sts, C)
    s = GStats(C)
    for (c, x) in enumerate(sts)
        s.draws += x.draws; s.held += x.held; s.moved += x.moved; append!(s.sample, x.sample); s.walls .+= x.walls
        s.dcost[c] = x.dcost[1]
    end
    return s
end

"""
    gpair_sweep!(θ, u, ω, r, M, G, N, β, rngs; ndraw, keep, kinds) -> GStats

`ndraw` draws per step and chain (default: one per gas node), steps in order, the two nodes uniform over the gas nodes
(n ≠ m), the link columns uniform. Chains in parallel (`rngs`: one generator per chain). `kinds`: each end "gas" or
"residual" with probability 1/2 each (residual ends uniform over all nodes).
"""
function gpair_sweep!(θ, u, ω, r, M, G::GridTemplates, N::GasNodes, β, rngs; ndraw::Int=length(N.nodes), keep::Int=101,
                      kinds::Bool=false)
    C, T = size(θ, 1), size(θ, 2)
    sts = [GStats(1) for _ in 1:C]
    Threads.@threads for c in 1:C
        rng = rngs[c]; st = sts[c]; W = GpairWork(G)
        nn = length(N.nodes)
        for τ in 1:T, _ in 1:ndraw
            kn, km = kinds ? (rand(rng, Bool), rand(rng, Bool)) : (true, true)
            if !kinds
                i = rand(rng, 1:nn); j = mod1(i + rand(rng, 1:nn-1), nn)
                n, m = N.nodes[i], N.nodes[j]
            else
                n = kn ? rand(rng, N.nodes) : rand(rng, 1:M.N)
                m = n
                while m == n
                    m = km ? rand(rng, N.nodes) : rand(rng, 1:M.N)
                end
            end
            cn, cm = rand(rng, G.cols[n]), rand(rng, G.cols[m])
            l = gpair_line!(W, G, N, θ, u, ω, r, M, c, τ, n, m, cn, cm; kn, km)
            nb = gpair_breaks!(W, M, l)
            t = pl_invcdf(W.ts, W.F, nb, W.sl, W.sr, β, rand(rng), W.lw)
            st.draws += 1
            MWh = abs(t) * M.Δt
            st.moved += MWh
            if st.draws % keep == 0
                push!(st.sample, MWh)
                wall_tally!(st.walls, W, β, x -> gpair_parts(M, G, W, l, x))
            end
            st.dcost[1] += gpair_F(M, W, l, t) - gpair_F(M, W, l, 0.0)
            gpair_commit!(θ, u, ω, r, G, N, l, c, cn, cm, t)
        end
    end
    return gmerge(sts, C)
end

"The columns (of the storage node n, of the follower m) of one step, drawn uniformly; the same column when m = n."
function step_cols(rng, G::GridTemplates, n, m)
    cm = rand(rng, G.cols[m])
    return (m == n ? cm : rand(rng, G.cols[n])), cm
end

"""
    rupair_sweep!(θ, u, e, ω, r, M, ks, kg, G, N, units, β, rngs; ndraw, keep, follow, kinds) -> GStats

`ndraw` draws per unit and chain: a uniform, b − a uniform on 1…T−1, the follower's node uniform over the gas nodes;
units in a random interleaving. Chains in parallel. `follow`: `:same` (that), `:own` (both followers at the unit's node),
`:free` (a node per step); `kinds`: each step's follower "gas" or "residual" with probability 1/2.
"""
function rupair_sweep!(θ, u, e, ω, r, M, ks, kg, G::GridTemplates, N::GasNodes, units::Vector{RUnit}, β, rngs;
                       ndraw::Int=size(e, 2), keep::Int=101, follow::Symbol=:same, kinds::Bool=false)
    follow in (:same, :own, :free) || error("rupair: follow = $follow")
    C, T = size(e, 1), size(e, 2)
    sts = [GStats(1) for _ in 1:C]
    ps = [upair_params(M, ks, kg, x.q, N.g[N.nodes[1]], x.n) for x in units]     # storage fields only are used
    Threads.@threads for c in 1:C
        rng = rngs[c]; st = sts[c]; W = GpairWork(G)
        order = Random.shuffle!(rng, repeat(1:length(units), ndraw))
        for i in order
            x = units[i]; n = x.n
            a = rand(rng, 1:T)
            b = mod1(a + rand(rng, 1:T-1), T)
            ka, kb = kinds ? (rand(rng, Bool), rand(rng, Bool)) : (true, true)
            node(gas) = follow == :own ? n : gas ? rand(rng, N.nodes) : rand(rng, 1:M.N)
            m = follow == :same && !kinds ? rand(rng, N.nodes) : node(ka)
            cn, cm = step_cols(rng, G, n, m)
            mb, cnb, cmb = m, cn, cm
            if follow == :same
                kb && N.g[m] == 0 && (kb = false)
            else
                mb = node(kb)
                cnb, cmb = step_cols(rng, G, n, mb)
            end
            es = view(e, :, :, x.q)
            l = rupair_line!(W, G, N, ps[i][c], θ, u, es, ω, r, M, c, n, m, a, b, cn, cm; mb, cnb, cmb, ka, kb)
            st.draws += 1
            st.held += !l.inbox
            l.hi > l.lo || continue
            nb = rupair_breaks!(W, M, l)
            t = pl_invcdf(W.ts, W.F, nb, 0.0, 0.0, β, rand(rng), W.lw)
            MWh = abs(t) * l.p.ks * l.p.h
            st.moved += MWh
            if st.draws % keep == 0
                push!(st.sample, MWh)
                wall_tally!(st.walls, W, β, z -> rupair_parts(M, G, W, l, z))
            end
            t == 0.0 && continue
            st.dcost[1] += rupair_F(M, W, l, t) - rupair_F(M, W, l, 0.0)
            rupair_commit!(θ, u, es, ω, r, G, N, l, c, t)
        end
    end
    return gmerge(sts, C)
end
