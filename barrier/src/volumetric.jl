# The dispatch from one convex problem (theory/29, experiment E67): the centre with given weights g, the minimum of beta c.x - sum g_a log u_a(x), u = A x + a0, and the
# volumetric centre, where every limit weighs as much as its leverage sigma_a = (A'U^-2 A)^-1 seen along a_a / u_a. Its prices p = g / u balance the costs, A'p = beta c.
#
# Weighted centre by primal-dual steps with temporarily violated equations (theory/27 §27.5): distances s and prices p are unknowns of their own, both kept positive,
# while s = A x + a0 and A'p = beta c may fail on the way. Target s p = mu g, mu = min(10, max(1, largest relative violation of s)). One matrix A' diag(p / s) A and two solves
# (predicted and corrected direction) per step; the direction with the longer steps is taken, 0.95 of the way to the wall at most, for x and p separately.
# An inexact solve spoils A'p = beta c only: s and the products s p follow the direction exactly, whatever it is. So the end is tested on that equation too.
#
# The solve: conjugate gradients on the exact matrix, preconditioned by the factor of the year (`Chain` on a `Plan`: one or two iterations, refinement) or by the steps' factors
# and yearly chains of cg.jl (`Chain` on a `LocalPlan`). Positions: the coordinates and limits of the chain's plan. The form with kinks (real.jl, burn = false) is refused:
# its density is not log-concave (exp(a |d|), a > 0), and every marginal of a density exp(-linear) on a polytope is, so no extra variables with linear limits can give it.

first_guess!(z, V, R) = false                             # see capacity.jl
abstract type Centre end                                 # what `solve` and `weighted_centre` work on: `Centring`, and with free capacities `Joint` (capacity.jl)
"The coarse space of the solves of a `Centring` (theory/33 §33.10): how its preconditioner is chosen on the way. It changes the work, not the centre."
mutable struct Picking{S}
    sys::S; zones::Int; own::Int; most::Int; least::Float64; above::Int      # parts of the grid; stores with a label of their own; stores per block and `least` of `merge_blocks`; the blocks are chosen the first time that a solve needs more iterations than this
    due::Bool; times::Int; seconds::Float64; log::Vector{NamedTuple}      # choose at the next matrix; choices made, their time, what they gave
end
mutable struct Centring <: Centre
    C::Chain; K::Union{Nothing,Cheap}; B::Union{Matrix2,Year}; n::Int
    tol::Float64; rel::Float64; lag::Int; most::Int       # error of a solve in the norm of its matrix; in the steps also relative to the solution; iterations the estimate looks back; most iterations
    on::Vector{Bool}                                      # does the limit take part? Those that others imply are better left out (`implied`): they then get the weight 1e-9
    R::Vector{Float64}; z::Vector{Float64}; q::Vector{Float64}; Aq::Vector{Float64}; h::Vector{Float64}
    its::Vector{Int}; gave::Int; lost::Int; matrices::Int      # iterations of every solve, solves that ended without the accuracy, pivots lost, matrices
    range::NTuple{2,Float64}                              # smallest and largest weight h of the last matrix
    time::Vector{Float64}                                 # seconds: matrices, solves
    pick::Union{Nothing,Picking}
end
"zones > 0 (chain on a LocalPlan): a coarse space of so many parts of the grid from the first matrix on, added to blocks of `region` stores' nodes; blocks by coupling and `own` labels for single stores as `Picking` says"
function Centring(C::Chain, sys; region=4, tol=C.loc === nothing ? 1e-3 : 1e-2, rel=0.1, lag=C.loc === nothing ? 1 : 3, most=1000, on=ones(Bool, length(C.u)), zones=0, own=64, above=30)
    all(s -> s.kink == 0, sys.lines) || error("Centring: a form with kinks is not log-concave")
    zones == 0 || C.loc !== nothing || error("Centring: zones need a chain on a LocalPlan"); pick = zones == 0 ? nothing : Picking(sys, zones, min(own, length(sys.lines)), 16, 0.002, above, false, 0, 0.0, NamedTuple[])
    n, m = length(C.x), length(C.u); return Centring(C, C.loc === nothing ? nothing : pick === nothing ? Cheap(C, sys, region) : coarse_cheap(C, pick, region), product(C.pl), C.ntask, tol, rel, lag, most, on, zeros(n), zeros(n), zeros(n), zeros(m), zeros(m), Int[], 0, 0, 0, (NaN, NaN), zeros(2), pick)
end
plan(V::Centring) = V.C.pl
coarse_cheap(C, p::Picking, region; kw...) = Cheap(C, p.sys, region; zones=p.zones, dense=48, split=true, few=16, sums=true, zsums=true, forces=true, kw...)
"""
Blocks by coupling at the matrix with weights h, from at most 100 steps spread over the year, a stride that meets every hour of the day, then the stores of the slow directions (`slow_shares`) with labels of their own. A preconditioner may depend on anything that is fixed while a solve runs, and the
search for a centre is no part of the chain's law, so this may be done anywhere on the way.
"""
function choose!(V::Centring, h)
    p = V.pick; p.due = false; C = V.C; T = C.loc.lp.T; first_ = V.K; s = cld(T, 100); while s > 1 && gcd(s, 24) > 1; s += 1; end; lists = Vector{Int}[]; q = (; stores=Int[], shares=Float64[], seen=0, least=NaN)
    p.seconds += @elapsed begin
        matrix!(V, h); lists = merge_blocks(coupling(V.K, C, NOTHING, 1:s:T; half=true), p.most; least=p.least); V.K = coarse_cheap(C, p, lists; like=first_)
        if p.own > 0; matrix!(V, h); q = slow_shares(V, h; key=p.times + 1); V.K = coarse_cheap(C, p, lists; like=first_, alone=q.stores[1:p.own]); end
    end
    p.times += 1; push!(p.log, (; solves=length(V.its), blocks=length.(lists), q...)); return
end
"""
The stores by their share in the slow directions of the solver with the present matrix, weights h (as `slow_stores` in cg.jl for a round): n iterations with one random right side A'sqrt(h) z; for every Ritz vector w with a value below `below`, at most `most`,
a store's share is sum_t F_qq(t) (w_qt - w_q,t+1)^2 over the same sum of all stores. Returns the stores (numbers in sys.lines) by falling share, the shares, the number of vectors, the smallest value.
"""
function slow_shares(V::Centring, h; n=90, below=0.1, most=40, key=1, seed=1)
    K = V.K; lp = K.lp; T = lp.T; ns = length(K.stores); al, be = Float64[], Float64[]; Z = Matrix{Float32}[]; b = zeros(length(V.R)); columns!(b, V.B, sqrt.(h) .* randn(keyed(seed, key, 1 << 27, 0), length(h))[V.C.pl.lperm], V.n)
    function watch(z, new, b_, a); push!(al, a); push!(be, b_); push!(Z, Float32[z[level_at(lp, q, t)] / sqrt(new) for q in K.stores, t in 1:T]); end
    keep = (length(V.its), V.gave, V.most); V.most = n; solve(V, b; tol=0.0, rel=0.0, watch); resize!(V.its, keep[1]); V.gave, V.most = keep[2:3]
    m = something(findnext(==(0), be, 2), length(al) + 1) - 1; J = zeros(ns); m < 2 && return (; stores=copy(K.stores), shares=J, seen=0, least=NaN)      # up to a start anew
    e = eigen(SymTridiagonal([1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:m], [sqrt(be[i+1]) / al[i] for i in 1:m-1])); own = own_energies(K); nt = min(V.n, ns); seen = min(most, max(1, count(<(below), e.values)))
    for v in 1:seen
        part = zeros(ns)
        run_chunks(nt, ns) do q, _; w = zeros(T); for i in 1:m; c = (-1)^i * e.vectors[i, v]; z = Z[i]; @inbounds @simd for t in 1:T; w[t] += c * z[q, t]; end; end; part[q] = sum(own[q, t] * (w[t] - w[t == T ? 1 : t + 1])^2 for t in 1:T); end
        J .+= part ./ sum(part) ./ seen
    end
    o = sortperm(J; rev=true); return (; stores=K.stores[o], shares=J[o], seen, least=e.values[1])
end
"A'diag(h) A and what the solves need of it"
function matrix!(V::Centring, h)
    V.pick !== nothing && V.pick.due && choose!(V, h)
    V.time[1] += @elapsed begin
        C = V.C; V.h .= h; C.r .= sqrt.(C.q .* h); V.range = extrema(h); V.matrices += 1
        V.lost += V.K === nothing ? factor!(C) : setup!(V.K, C, zeros(0, 0))
    end
end
approx!(z, V::Centring, R; start=false) = V.K === nothing ? (z .= R; forward!(z, V.C); backward!(z, V.C)) : precondition!(z, V.K, V.C, R; start)
first_guess!(z, V::Centring, R) = V.K !== nothing && V.K.coarse !== nothing && (approx!(z, V, R; start=true); true)      # with a coarse space the preconditioner is symmetric only for residuals that the coarse space has answered
"after the steps' solves: too many iterations for the first time?"
watch_iterations!(V::Centre) = nothing
watch_iterations!(V::Centring) = (p = V.pick; p !== nothing && p.times == 0 && V.its[end] > p.above && (p.due = true); nothing)
"y with A'diag(h) A y = b, from 0; ends when the last `lag` iterations together moved y by less than tol, or rel times all of them, in the norm of the matrix. gains: filled with the squares of these moves, one per iteration. watch(z, z'R, b, a): called in every iteration"
function solve(V::Centre, b; tol=V.tol, rel=V.rel, gains=Float64[], watch=(_...) -> nothing)
    y = zeros(length(b)); R, z, q, Aq, h, nt = V.R, V.z, V.q, V.Aq, V.h, V.n; R .= b; rz = 0.0; done = false; tries = 0; e0 = 0.0
    guess!() = first_guess!(z, V, R) && (e0 += psum(j -> z[j] * R[j], nt, length(y)); y .+= z; rows!(Aq, V.B, z, nt); Aq .*= h; columns!(q, V.B, Aq, nt); R .-= q); V.time[2] += @elapsed guess!()      # e0: its energy, part of the solution's
    V.time[2] += @elapsed while length(gains) < V.most
        approx!(z, V, R); new = psum(j -> z[j] * R[j], nt, length(y)); new == 0 && (done = true; break)
        if !(new > 0)                                      # digits lost: anew from the true residual
            (tries += 1) > 3 && break; rows!(Aq, V.B, y, nt); Aq .*= h; columns!(R, V.B, Aq, nt); R .= b .- R; rz = 0.0; guess!(); approx!(z, V, R); new = psum(j -> z[j] * R[j], nt, length(y)); new > 0 || break
        end
        b_ = rz == 0 ? 0.0 : new / rz; rz = new; q .= z .+ b_ .* q; rows!(Aq, V.B, q, nt); al = rz / psum(a -> h[a] * Aq[a]^2, nt, length(Aq)); isfinite(al) || break
        watch(z, rz, b_, al); y .+= al .* q; push!(gains, al * rz); Aq .*= h; columns!(z, V.B, Aq, nt); R .-= al .* z
        length(gains) >= V.lag && sum(@view gains[end-V.lag+1:end]) < max(tol^2, rel^2 * (e0 + sum(gains))) && (done = true; break)
    end
    push!(V.its, length(gains)); V.gave += !done; return y
end

"""
The centre with weights g from x, with distances s and prices p as they are (positive, else anything). Ends when |p u - g| < tol max(g, 0.1) and s = u within 1 % at every limit, and
A'p = beta c within `dual` of the sum of the sizes of its terms at every coordinate. Returns (; x, u, p, steps, ok, dual): u = A x + a0, dual: the largest relative violation left.
show(step, (; x, u, s, p, ap, ad, dual, b)): called after every step, b the last right-hand side, the matrix still that of the step.
"""
function weighted_centre(V::Centre, g, x, s, p; tol=0.3, dual=0.01, hot=10.0, most=200, show=(_...) -> nothing)
    pl = plan(V); nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D = zeros(m), zeros(m), zeros(n), zeros(n); B1 = absolute(V.B)
    u_!() = (rows!(u, V.B, x, nt); u .+= pl.a0); left!() = (columns!(e_, V.B, p, nt); columns!(D, B1, p, nt); maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n)); e_ = zeros(n); b = dx
    long(v, dv) = min(1.0, 0.95 / max(1e-9, maximum(a -> -dv[a] / v[a], 1:m))); u_!()
    for step in 1:most
        columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; matrix!(V, h); mu = min(hot, max(1.0, maximum(a -> abs(rp[a] / s[a]), 1:m))); tc = mu .* g .- s .* p
        function direction(tc)
            e .= tc ./ s .- h .* rp; columns!(dx, V.B, e, nt); b = dx .- rd; y = solve(V, b); ds = zeros(m); rows!(ds, V.B, y, nt); ds .+= rp; watch_iterations!(V); return y, ds, (tc .- p .* ds) ./ s
        end
        d = direction(tc); ap, ad = long(s, d[2]), long(p, d[3]); m1 = mu .* max.(g, 0.1)
        d1 = direction(tc .- clamp.((s .+ d[2]) .* (p .+ d[3]) .- mu .* g, -0.9 .* m1, 3 .* m1)); bp, bd = long(s, d1[2]), long(p, d1[3]); bp + bd > ap + ad && ((d, ap, ad) = (d1, bp, bd))
        x .+= ap .* d[1]; s .+= ap .* d[2]; p .+= ad .* d[3]; u_!(); r = left!(); show(step, (; x, u, s, p, ap, ad, dual=r, b))
        all(a -> u[a] > 0 && abs(u[a] / s[a] - 1) < 0.01 && abs(s[a] * p[a] - g[a]) < tol * max(g[a], 0.1), 1:m) && r < dual && return (; x, u, p, steps=step, ok=true, dual=r)
    end
    return (; x, u, p, steps=most, ok=false, dual=left!())
end

"the mean product after a step of ap in s and ad in p"
mean_product(s, ds, ap, p, dp, ad) = sum(a -> (s[a] + ap * ds[a]) * (p[a] + ad * dp[a]), eachindex(s)) / length(s)
"""
The way to the plain centre (all weights 1) from far (theory, X47): the products s p start at the size the costs ask for, the 90 % quantile of |c| / |A|'(1/s), and every step aims at mu = max(1, sigma * mean product), sigma = (mean product after the longest
pure Newton step / mean product now)^3, with the second-order correction of that step cut at 10 mu (Mehrotra). Two solves with one matrix per step, as `weighted_centre`, which takes over once the aim is 1: the same centre, in about a third of the steps.
"""
function plain_centre(V::Centre, x, s; tol=0.3, dual=0.01, most=600, show=(_...) -> nothing)
    pl = plan(V); nt = V.n; m, n = length(s), length(x); x, s = copy(x), copy(s); u, e, dx, D, e_ = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n); B1 = absolute(V.B)
    u_!() = (rows!(u, V.B, x, nt); u .+= pl.a0); u_!(); p = 1 ./ s; columns!(D, B1, p, nt); left!() = (columns!(e_, V.B, p, nt); columns!(D, B1, p, nt); maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n))
    long(v, dv, f) = min(1.0, f / max(1e-9, maximum(a -> -dv[a] / v[a], 1:m))); size_ = [abs(pl.bc[j]) / D[j] for j in 1:n if pl.bc[j] != 0]; isempty(size_) || (p .*= max(1.0, sort!(size_)[ceil(Int, 0.9length(size_))]))
    for step in 1:most
        columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; matrix!(V, h); now = dot(s, p) / m
        function direction(tc)
            e .= tc ./ s .- h .* rp; columns!(dx, V.B, e, nt); y = solve(V, dx .- rd); ds = zeros(m); rows!(ds, V.B, y, nt); ds .+= rp; watch_iterations!(V); return y, ds, (tc .- p .* ds) ./ s
        end
        d = direction(.-s .* p); aim = mean_product(s, d[2], long(s, d[2], 1.0), p, d[3], long(p, d[3], 1.0)); mu = max(1.0, clamp((aim / now)^3, 1e-3, 1.0) * now)
        d = direction(mu .- s .* p .- clamp.(d[2] .* d[3], -10mu, 10mu)); ap, ad = long(s, d[2], 0.95), long(p, d[3], 0.95); x .+= ap .* d[1]; s .+= ap .* d[2]; p .+= ad .* d[3]; u_!(); show(step, (; x, u, s, p, ap, ad, dual=left!()))
        mu == 1 || continue; y = weighted_centre(V, ones(m), x, s, p; tol, dual, most=most - step, show=(i, z) -> show(step + i, z)); return (; y.x, y.u, y.p, steps=step + y.steps, y.ok, y.dual)
    end
    return (; x, u, p, steps=most, ok=false, dual=left!())
end

"""
The leverages at distances u. probes: the mean over so many random solves of (U^-1 A delta)^2, delta = (A'U^-2 A)^-1 A'U^-1 z, z normal; its expectation is sigma. probes = 0: exact,
one solve per limit (small systems). e > 0: one step of the equation w = w^e / u^2 a'M^-1 a, M = A'diag(w^e / u^2) A, from the weights w (theory/29 §29.8: Lewis weights, between the
volumetric centre, e = 0, and the largest ellipsoid, e = 1); with e = 0 w does not matter. key: which numbers; they belong to the limits of the polytope, not to the order of the plan.
"""
function leverages(V::Centring, u, w=ones(length(u)); e=0.0, probes=8, key=1, seed=1)
    pl = V.C.pl; m = length(u); half = w .^ (e / 2); matrix!(V, V.on .* w .^ e ./ u .^ 2); b, y, out = zeros(length(pl.bc)), zeros(m), zeros(m)
    for i in 1:(probes == 0 ? m : probes)
        z = probes == 0 ? [float(a == i && V.on[a]) for a in 1:m] : randn(keyed(seed, key, 1 << 27, i), m)[pl.lperm] .* V.on
        columns!(b, V.B, half .* z ./ u, V.n); rows!(y, V.B, solve(V, b; tol=probes == 0 ? V.tol : V.tol * sqrt(length(b)), rel=0.0), V.n); y .= half .* y ./ u; probes == 0 ? (out[i] = y[i]) : (out .+= y .^ 2 ./ probes)
    end
    return out
end

"""
The volumetric centre from the interior point x (positions): the plain centre (all weights 1), then `passes` times the leverages where it stands and the centre with them as weights. The
new weights: as they come in the first pass, their geometric mean with the old ones in the passes up to `geo`, then a running average that starts afresh (the geometric means are
too small, and the weights have to add up to the number of coordinates); never below 1e-3. e: `leverages`. show: called after every pass. most: steps allowed per centre; step: called after every step of the solver (`show` of `weighted_centre`).
Returns (; x, u, p, w, plain, steps per pass, change of the weights in the last pass).
"""
function volumetric(V::Centring, x; passes=8, probes=8, geo=3, e=0.0, tol=0.3, dual=0.01, seed=1, low=1e-3, most=600, step=(_...) -> nothing, show=(_...) -> nothing)
    pl = V.C.pl; m = length(pl.a0); s = zeros(m); rows!(s, V.B, x, V.n); s .+= pl.a0; all(>(0), s) || error("volumetric: the start is not inside")
    off(w) = (w[.!V.on] .= 1e-9; w); w = off(ones(m)); y = plain = all(V.on) ? plain_centre(V, x, s; tol, dual, most, show=step) : weighted_centre(V, w, x, s, w ./ s; tol, dual, most, show=step); y.ok || error("the plain centre was not reached: $(y.steps) steps"); steps = [y.steps]; change = zeros(m); show(0, y, w, change); V.pick !== nothing && passes > 0 && (V.pick.due = true)      # the matrix of the first leverages: chosen anew, for the passes
    for i in 1:passes
        new = off(max.(leverages(V, y.u, w; e, probes, key=i, seed), low)); old = w; w = i == 1 ? new : i <= geo ? sqrt.(w .* new) : w .+ (new .- w) ./ (i - geo); change = w .- old
        y = weighted_centre(V, w, y.x, y.u, y.p; tol, dual, most, show=step); push!(steps, y.steps); y.ok || error("pass $i: no centre after $(y.steps) steps"); show(i, y, w, change)
    end
    return (; y.x, y.u, y.p, w, y.dual, plain, steps, change)
end

"""
A state of the form without burning (R) from one inside the form with burning (R0, the same problem): levels, flows, outputs and shed as they are; charge and release at once is dropped, what it
burnt goes to the dump. Strictly inside again: with r - c = what a store gives its node, the net unit gives min(-eta_out d, -d / eta_in) >= r - c for the same change d of its level (so every branch of
the dump limit is at least the old dump), and its charge and release are at most c and r. Order: coordinates of the polytopes.
"""
function unburnt(R, R0, x)
    (R0.units, R0.stores) == (R.units, R.stores) && R.net && !R0.net || error("unburnt: two forms of one problem"); y = zeros(ncoord(R.sys.P))
    for k in (:theta, :link, :unit, :shed, :lev), (j, i) in zip(R.idx[k], R0.idx[k]); j > 0 && (y[j] = x[i]); end
    return y
end

"the system without the kinks in the cost of its stores"
straight(sys) = System((k === :lines ? [StoreLines(s.node, s.ein, s.eout, s.lev, s.ch, s.gas, s.lim, s.dump, 0.0, s.inflow) for s in sys.lines] : getfield(sys, k) for k in fieldnames(System))...)

"""
The start of a chain without line draws (X27, theory/29 §29.8): the centre of R's problem at its capacities, by `volumetric` from far start `far` (chain of the device state d.states[1]). e = nothing: all weights 1,
else the weights with exponent e after `passes` passes. Kinks and walls do not enter. A system without burning: own = false:
solved in the form with burning, the result brought over by `unburnt`; own = true: solved in its own polytope, the kinks left out of the cost (`straight`), so inside as it is.
acc: accuracy of a solve relative to its solution (28 §28.3: 0.1 stalls in the cold). Every far start gives the same centre, up to the tolerance of the steps.
zones > 0: a coarse space in the solves (`Picking`), own_labels: its labels for single stores; the same centre, up to that tolerance.
side = 1 or -1: the centre of the cost tilted to that side (`tilted` in gauss.jl, tilt: its factors for stores and gas), for far-apart starts. cost: this cost in place of c (`pushed`).
"""
function centre_start(R, far; side=0, tilt=(1.0, 1.0), cost=nothing, e=nothing, own=false, acc=1e-3, passes=8, region=4, zones=0, own_labels=64, ntask=Threads.nthreads(), step=(_...) -> nothing)
    seconds = @elapsed begin
        R0 = R.net && !own ? real_system(R.d) : R; sys = straight(R0.sys); P = weigh(sys, "zero"); cost !== nothing && R0 !== R && error("centre_start: a cost of one's own needs own = true")
        side == 0 && cost === nothing || (P = Polytope(P.A, P.a0, cost !== nothing ? cost : tilted(R0, side; store=tilt[1], gas=tilt[2]), P.b, P.beta))
        C = Chain(LocalPlan(sys, P), from_device(R0, R0.d.states[1], far; inner=0.02); k=1, ntask); V = Centring(C, sys; region, rel=acc, lag=zones > 0 ? 2 : 5, zones, own=own_labels)
        r = volumetric(V, copy(C.x); e=something(e, 0.0), passes=e === nothing ? 0 : passes, step); x = r.x[invperm(V.C.pl.S.perm)]
    end
    return (; x=R0 !== R ? unburnt(R, R0, x) : x, steps=r.steps, solves=length(V.its), iterations=sum(V.its), gave=V.gave, lost=V.lost, seconds, chosen=V.pick === nothing ? NamedTuple[] : V.pick.log, each=V.its)
end

"Random weights with mean w: gamma, shape min(1, 2 w), never below 1e-6 (theory/29 §29.3). key: the draw; the numbers belong to the limits of the polytope."
function random_weights(V::Centring, w; key=1, seed=1)
    ip = V.C.pl.lperm; g = similar(w); for a in eachindex(w); s = min(1.0, 2w[a]); g[a] = max(w[a] / s * rand_gamma(keyed(seed, key, 1 << 26, ip[a]), s), 1e-6); end; return g
end

"""
The limits of the form with burning that the others imply at every state, as a mask over the limits of the polytope (true: takes part). Shed and dump are free above 0, so any choice of
flows, outputs and stores can be completed: a limit is implied exactly if its own part implies it, the line limits of one step or the limits of one store. Inflow is constant, so all
steps are alike. Small linear programs: the least distance to the limit when it is left out at every step (alone = true: at one step only). One found implied stays out for the ones
after it. Dump >= 0 is implied where the surplus of a node is more than its lines, links and stores can take, shed >= 0 where the load is more than all of them and the units can give:
the range of the rest of the balance, one pair of programs per node. Boxes of outputs and links are never implied.
"""
function implied(R; alone=false)
    R.net && error("implied: the form with burning only"); sys = R.sys; P = sys.P; T = sys.T; ms = length(sys.kind) ÷ T; on = ones(Bool, nlimit(P)); At = sparse(P.A')
    row(y, a) = JuMP.@expression(y[1], sum(At.nzval[q] * sys.scale[At.rowval[q]] / sys.width[a] * y[2][At.rowval[q]] for q in nzrange(At, a))); low(a) = -P.a0[a] / sys.width[a]
    function model(lims)                                   # these limits alone, in units of their widths
        M = JuMP.Model(HiGHS.Optimizer; add_bridges=false); JuMP.set_silent(M); JuMP.set_attribute(M, "threads", 1); y = (M, Dict(j => JuMP.@variable(M) for j in sort(unique(reduce(vcat, [At.rowval[nzrange(At, a)] for a in lims])))))
        return y, Dict(a => JuMP.@constraint(M, row(y, a) >= low(a)) for a in lims)
    end
    function least(y, e)
        M = y[1]; JuMP.@objective(M, Min, e); JuMP.optimize!(M); JuMP.termination_status(M) == JuMP.MOI.OPTIMAL || error("implied: $(JuMP.termination_status(M))"); return JuMP.objective_value(M)
    end
    function test!(families)                               # vectors of limits of one part, one after another; the first limit of each is tested
        y, con = model(reduce(vcat, families))
        for F in families
            out = alone ? F[1:1] : F; for a in out; JuMP.set_normalized_rhs(con[a], low(a) - 1); end      # one width of room is enough to see it
            least(y, row(y, F[1])) >= low(F[1]) - 1e-7 ? (on[F] .= false) : for a in out; JuMP.set_normalized_rhs(con[a], low(a)); end
        end
    end
    kind(k) = findall(==(k), sys.kind[1:ms]); lines = kind(:line); isempty(lines) || test!([[a] for a in lines]); for a in lines, t in 1:T-1; on[a+t*ms] = on[a]; end
    for s in sys.lines; test!([s.lim[f, :] for f in 1:6 if s.lim[f, 1] > 0]); end
    for (n, (b, a)) in enumerate(zip(kind(:shed), kind(:dump)))      # of node n
        own = reduce(vcat, [vec(s.lim[1:6, :]) for s in sys.lines if s.node == n]; init=Int[]); step1 = [q for q in 1:ms if !startswith(string(sys.kind[q]), r"level|charge|release|dump|shed")]
        w = sys.width[a]; y, _ = model(vcat([q for q in own if q > 0 && on[q]], step1[on[step1]], b)); rest = row(y, a) - P.A[a, At.rowval[At.colptr[b]]] * sys.scale[At.rowval[At.colptr[b]]] / w * y[2][At.rowval[At.colptr[b]]]
        lo, hi = least(y, rest), -least(y, -rest); for t in 0:T-1; c = P.a0[a+t*ms] / w; on[a+t*ms] = c + lo < 1e-7; on[b+t*ms] = c + hi > -1e-7; end
    end
    return on
end
