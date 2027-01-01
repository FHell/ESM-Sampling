# Capacities that move at their own temperature, on the GPU (`LongSteps` of barrier/src/longstep.jl, where the law and the method stand): a momentum move of the capacities, the way from the last centre to the one at the new capacities, `calm` rounds thrown away, `relax` rounds for the prices, the force.
# What a capacity moves: only distances at x = 0, a0 = a00 + H kappa: in the arrays, some rows of `a0` (units: 1; stores: 2; a node's renewables: all branches of its dump) and the upper limits `up` of the levels. Patterns, tables, blocks, labels, costs, kinks and scores know no capacity, so a step makes nothing
# anew on the host; `ref`, the start of the rounds' solves, becomes the new centre.
# Memory: the search and the rounds have one solver, one after the other. The search's arrays x, u, p hold the last centre through the rounds; the chain's x, u, z, w stand where the search has its changes d1, d2, y1 and its weights h, so the rounds take next to nothing beside the search.
# The capacities themselves, some thousand numbers, are moved on the CPU, with the functions of longstep.jl where they are free of its types, and with the CPU's random numbers.
include(joinpath(@__DIR__, "..", "scripts", "pick.jl"))
module Moves; using LinearAlgebra; end
pick!(Moves, joinpath(@__DIR__, "..", "..", "src", "longstep.jl"), (:place, :capacity, :on_place, :reflect!, :inside))

"""
The widths of the capacities' coordinate and directions with widths of their own: the coordinate z moves by L v, L = D (1 - Q diag(1 - rho) Q'), and v gets L'f. D: a width per capacity; Q: orthonormal columns in units of the widths (z / D); rho: per column its width there, in (0, 1]. No column: L = D. One column: q, rho of longstep.jl, to the bit.
"""
struct Widths
    D::Vector{Float64}; Q::Matrix{Float64}; rho::Vector{Float64}
    function Widths(D, q, rho)      # inside, so that no Widths goes unchecked
        Q = isempty(q) ? zeros(length(D), 0) : q isa AbstractVector ? reshape(collect(Float64, q), :, 1) : Matrix{Float64}(q); r = size(Q, 2) == 0 ? Float64[] : rho isa Number ? [Float64(rho)] : collect(Float64, rho)
        size(Q) == (length(D), length(r)) && all(x -> 0 < x <= 1, r) && maximum(abs, Q'Q - I; init=0.0) < 1e-8 || error("Widths: orthonormal columns over the $(length(D)) capacities, one rho in (0, 1] for each")
        return new(collect(Float64, D), Q, r)
    end
end
"(1 - Q diag(1 - rho) Q') v"
function narrowed(W::Widths, v); y = copy(v); for k in eachindex(W.rho); q = @view W.Q[:, k]; y .-= (1 - W.rho[k]) * dot(q, v) .* q; end; return y; end
stride_(W::Widths, v) = W.D .* narrowed(W, v)
pull_back(W::Widths, f) = narrowed(W, W.D .* f)
"y moved by L v for the time T within lo..hi, v turned round where the path meets a bound (`drift!` of longstep.jl): row i of L without D_i, l = e_i - Q diag(1 - rho) Q_i, v <- v - 2 l (l.v) / |l|^2: |v| stays and coordinate i turns"
function drift!(W::Widths, v, y, T, lo, hi)
    for hit in 1:10^5
        dy = stride_(W, v); t = T; at = 0
        for i in eachindex(y); dy[i] == 0 && continue; ti = max(0.0, ((dy[i] > 0 ? hi[i] : lo[i]) - y[i]) / dy[i]); ti < t && ((t, at) = (ti, i)); end
        y .+= t .* dy; T -= t; at == 0 && return y; y[at] = dy[at] > 0 ? hi[at] : lo[at]
        l = zeros(length(y)); for k in eachindex(W.rho); q = @view W.Q[:, k]; l .+= -(1 - W.rho[k]) * q[at] .* q; end; l[at] += 1; v .-= 2dot(l, v) / dot(l, l) .* l
    end
    error("drift!: too many reflections")
end

# ---- what the capacities move, on the card
"""
q: `steps` of scripts/prepare_steps.jl. On the card: rows (row of a0, its constant series `base` (series, step)) and their capacities (p, cap, prof: a factor per step from `prof` (series, step)); the parts of the price sums: rows of the limits that count as one price (p, row), capacity, factor.
On the CPU: which capacity a part belongs to, the levels' upper limits: capacity, place in `up`, constant, factor. to: where the first ones go, `in_main` for a year that rests (years.jl).
"""
function moved_limits(P::Problem, q; to=gpu)
    (; mx, ns) = P.dims; T = P.dims.Ta; back = P.host.back; here(M) = P.host.link === nothing ? M : M[:, columns(P.host.link)]; size(q.base, 2) == size(q.prof, 2) == T || error("moved limits: another year"); row(r, s) = s > 0 ? mx + ns + back[s] : r
    parts = (; p=q.part_p, row=[row(r, s) for (r, s) in zip(q.part_row, q.part_store)], cap=q.part_cap, prof=q.part_prof); return to((; q.rows, q.row_base, base=here(q.base), prof=here(q.prof), p=q.row_p, cap=q.row_cap, series=q.row_prof, parts)), (; cap=q.part_cap, up=[(; j, at=back[s], a00, h) for (j, s, a00, h) in q.up])
end
"rows of a0 <- base + sum h c, the terms in the CPU's order and to its bits"
function constants_kernel!(a0, H, c)
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if i <= length(H.rows); s = H.base[H.row_base[i], t]; for z in H.p[i]:H.p[i+1]-1; s = dot_on(s, H.prof[H.series[z], t], c[H.cap[z]]); end; a0[H.rows[i], t] = s; end; return
end
"the price of limit a: of a round, half its force at f (`force_of`; 0 where it has no weight); of the centre, its p"
@inline price_of(q, ::Val{:round}, a, t, T) = @inbounds q.w[a, t] == 0 ? 0.0 : force_of(q.f, q.w, q.b, q.a0, q.G, q.c, q.nx, q.ns, q.mx, a, t, after(t, T))[2] / 2
@inline price_of(q, ::Val{:centre}, a, t, T) = @inbounds q.p[a, t]
"of the centre, where the limit's distance and price are more than a tenth from belonging together; else 0"
@inline price_of(q, ::Val{:open}, a, t, T) = @inbounds abs(q.u[a, t] * q.p[a, t] / q.g[a, t] - 1) > 0.1 ? q.p[a, t] : 0.0
"per part: sum h w, w the price v (`price_of`) summed over its limits, clipped to at most max(big, small / (c h)) either way; the sum cut off; how many were clipped (`price_sums` of longstep.jl). T: steps here, Th: after(T) is there"
function price_kernel!(out, q_, kind, (T, Th), H, cap, big, small)
    l = Int(threadIdx().x); n = Int(blockIdx().x); buf = shared(NL, 0); s = cut = hit = 0.0; q = H.parts; j = @inbounds cap[q.cap[n]]
    @inbounds begin
        @mine t T NL begin; v = 0.0; for z in q.p[n]:q.p[n+1]-1; v += price_of(q_, kind, Int(q.row[z]), t, Th); end; h = H.prof[q.prof[n], t]; top = max(big, small / (j * h)); y = clamp(v, -top, top); s += h * y; cut += h * (v - y); hit += v != y; end
        s = lane_sum(s, buf); cut = lane_sum(cut, buf); hit = lane_sum(hit, buf); l == 1 && (out[1, n] = s; out[2, n] = cut; out[3, n] = hit)
    end; return
end
"""
Income by week: out[a, w] = sum of kappa h y over the parts (`price_kernel!`: the same prices v, clipped to y alike) of the capacities of kind a and the steps of week w; one block for each. I: `parts_by_kind`, its lists; T: as Th of `price_kernel!`. A pass of its own over the prices, not a part of `price_kernel!`: so the price sums keep their bits,
and the terms are added in an order that is always the same, as sums from many blocks at once would not be.
"""
function income_kernel!(out, q_, kind, T, H, I, cap, big, small)
    l = Int(threadIdx().x); a = Int(blockIdx().x); w = Int(blockIdx().y); buf = shared(NL, 0); s = 0.0; q = H.parts
    @inbounds begin
        @mine m I.first[a] I.first[a+1]-1 NL begin
            n = I.part[m]; j = cap[q.cap[n]]
            for t in I.from[w]:I.from[w+1]-1; v = 0.0; for z in q.p[n]:q.p[n+1]-1; v += price_of(q_, kind, Int(q.row[z]), t, T); end; h = H.prof[q.prof[n], t]; top = max(big, small / (j * h)); s += j * h * clamp(v, -top, top); end
        end
        s = lane_sum(s, buf); l == 1 && (out[a, w] = s)
    end; return
end
"per step beta times the part of the cost that x moves, kinks included (`dispatch_cost`; F.kink = -beta kink)"
function cost_kernel!(part, x, bc, F, nx, ns, long)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(x, 2)); buf = shared(NL, 0); s = 0.0
    @inbounds begin; @mine i nx + ns NL (s += bc[i, t] * x[i, t]); @mine q ns NL (F.kink[q] == 0 || (s -= F.kink[q] * abs(x[nx+q, t2] - x[nx+q, t] - F.inflow[q] * long[t]))); s = lane_sum(s, buf); l == 1 && (part[t] = s); end; return
end
function fresh_kernel!(z, K); a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds a <= size(z, 1) && (z[a, t] = first_score(K, a, t)); return; end

"""
The chain of the capacities. C: the search, its x, u, p the last centre at the capacities kap; R: the chain of the rounds in C's arrays; Pc, Pr: the problem with the options of the one and of the other. centre: the last centre on the CPU, for a way that does not arrive and for the record. v, force: of the coordinate (w empty: log kappa; else z = w log(exp(kappa / w) - 1)).
stop, most, correctors, acc: of the way to a centre (`weighted_centre!`). short, short_most: first the way of `short_way!`, up to so many steps, its solves to short_acc, or with short_even > 0 to that share of what a step gains (`answer!`), given up after `patience` steps if the balance is bad (0: never), with short_guard > 0 a step that promises more than the last one shortened to no less than that, with short_early > 0 ended as soon as the price sums stand (`short_way!`). quiet: the first so many rounds of every step with alpha = 0 (`to_centre!`). shorten: in the first so many of the rounds thrown away a refused one goes a part of its way (`shorten!`). shares: nothing: rounds in every step; else `Shares`. rough > 0: in a step without rounds the way ends as soon as the forces stand to so many widths (`stands!`); kind: what a capacity counts with there; long: the weights of the limits of every step in the centre (1, step), the hours of a step where they differ (mixed.jl); mixed: nothing, or the `MixedSteps` in whose year the ways go (mixed.jl; with shares only), then the last centre here is that of the last step with rounds; open: the last centre is such an unfinished one: its x may lie outside, its distances are long / p and not u. weeks: `parts_by_kind`. info: the last step's numbers, as those of longstep.jl; besides seconds by part.
"""
mutable struct LongSteps{R,H}
    C::Centre; R::R; Pc::Problem; Pr::Problem; H::H; host::NamedTuple; out::CuMatrix{Float64}
    r::Float64; eps::Float64; gamma::Float64; relax::Int; calm::Int; stop::Float64; most::Int; short::Bool; short_most::Int; short_acc::Float64; short_even::Float64; short_guard::Float64; short_early::Float64; patience::Int; quiet::Int; shorten::Int; seed::Int; big::Float64; small::Float64
    lo::Vector{Float64}; hi::Vector{Float64}; w::Vector{Float64}; W::Widths; kap::Vector{Float64}; v::Vector{Float64}; force::Vector{Float64}
    centre::NamedTuple; step::Int; info::NamedTuple; shares::Union{Nothing,Shares}; rough::Float64; kind::Vector{Any}; open::Bool; long::Matrix{Float64}; mixed::Any; weeks::NamedTuple
end
"""
The hours of a step of a year with so many steps: the data say nothing of it, so the steps are taken to fill a year; `long`: hours or groups of steps that count so many times (mixed.jl).
"""
hours_of(long) = max(1, round(Int, 8760 / sum(long))) .* round.(Int, vec(long))
"""
What the income by week needs (`income_of`): kinds: the different ones in the order of the capacities, as the data name them; steps: of every week of 168 hours the steps that begin in it, the last week with what is left of the year (`weeks_in`); lists, on the card and the same for all years (years.jl): the parts of the price sums (`moved_limits`) ordered by the kind of their capacity cap,
where each kind begins among them, where each week begins; out: kinds x weeks. Of a split year (split.jl): long and the weeks are the year's; the card has T steps of it after the first `before`, so of most weeks none.
"""
function parts_by_kind(kind, cap, long; before=0, T=length(long))
    kinds = unique(kind); steps = weeks_in(hours_of(long)); n = [findall(i -> kind[i] == k, cap) for k in kinds]
    return (; kinds, steps, lists=gpu((; part=reduce(vcat, n), first=cumsum([1; length.(n)]), from=clamp.([first.(steps); last(steps[end]) + 1] .- before, 1, T + 1))), out=CUDA.zeros(Float64, length(kinds), length(steps)))
end
"GB beside the solver"
function needs_steps(P::Problem, q; correctors=0); (; T, ns) = P.dims; return (; needs_centre(P; correctors)..., window=P.opts.window === nothing ? 0.0 : cld(P.opts.window.most, P.host.link === nothing ? 1 : P.host.link.team.n) * window_gb(P.opts.window.stores, P.opts.window.hours), walls=16ns * T / 1e9, moved_limits=8 * (length(q.base) + length(q.prof)) / 1e9); end
"""
d: the file of scripts/prepare_steps.jl; s: a state in the CPU's order (`state` of longstep.jl); set: its options (r, eps, gamma, relax, calm, stop, acc, seed, k). P: the problem with the rounds' options; digits, lag: those of the way to a centre.
"""
function LongSteps(S::Solver, d, s; set, w, W, digits=1.0, lag=2, correctors=0, warm=true, most=80, short=false, short_most=60, short_acc=0.05, short_even=0.0, short_guard=0.0, short_early=0.0, patience=15, quiet=0, shorten=0, shares=nothing, rough=0.0, long=nothing)
    P = S.P; q = d.steps; d.thin === nothing || error("thin: the rule knows the size of a store, which moves here"); set.relax > 0 && !set.along || error("relax > 0, from=centre only"); (; T, ns) = P.dims
    C = Centre(S, d; s.x, s=s.u, s.p, tol=0.0, rel=set.acc, lag, most=2000, own=0, above=typemax(Int), correctors, warm); C.u .= C.s; z_(n...) = CUDA.zeros(Float64, n...)
    R = Chain(S, d; x=nothing, z=nothing, set.seed, s.round, arrays=(; x=C.y1, u=C.d1, z=C.d2, w=C.h, a0=C.a0)); H, more = moved_limits(P, q); Pc = Problem(P.dims, P.S, P.M, P.N, P.E, P.C, P.G, P.V, P.host, merge(P.opts, (; digits, window=nothing)))
    L = LongSteps(C, R, Pc, P, H, (; more..., q.K, q.const_, q.beta), z_(3, length(q.part_cap)), set.r, set.eps, set.gamma, set.relax, set.calm, set.stop, most, short, short_most, short_acc, short_even, short_guard, short_early, patience, quiet, shorten, Int(set.seed), q.big, 10 * sqrt(d.k), max.(q.lo, 0.1), copy(q.hi), copy(w), W, copy(s.kap), copy(s.v), copy(s.force), map(Array, (; C.x, C.u, C.p)), s.step, (;), shares, rough, collect(Any, get(q, :kind, fill(1, length(q.K)))), get(s, :open, false), long === nothing ? ones(1, T) : reshape(Float64.(long), 1, T), nothing, parts_by_kind(get(q, :kind, fill(1, length(q.K))), q.part_cap, long === nothing ? ones(1, P.dims.Ta) : long; before=P.dims.from, T))
    constants!(L, L.kap); R.x .= CuArray(to_here(P, s.cx)); R.u .= CuArray(limits_here(P, s.cu)); return L
end
"the distances at x = 0 at the capacities c"
function constants!(L::LongSteps, c)
    a = L.C.a0; T = L.C.S.P.dims.T; @cuda threads=NL blocks=(grid(length(L.H.rows)), T) constants_kernel!(a.a0, L.H, CuArray(c)); up = Array(a.up); for z in L.host.up; up[z.at] = z.a00 + z.h * c[z.j]; end; copyto!(a.up, up); return L
end
"C.x, u, p to the CPU, or back"
keep_centre!(L::LongSteps) = (for k in (:x, :u, :p); copyto!(getfield(L.centre, k), getfield(L.C, k)); end; CUDA.synchronize())
last_centre!(L::LongSteps) = for k in (:x, :u, :p); copyto!(getfield(L.C, k), getfield(L.centre, k)); end
"the centre y = (; x, u, p), as `keep_centre!` leaves it on the CPU, at the capacities c in place of the last one: the chain's state is lost"
at_centre!(L::LongSteps, c, y; open=false) = (L.open = open; foreach(k -> copyto!(getfield(L.centre, k), getfield(y, k)), (:x, :u, :p)); last_centre!(L); constants!(L, c); L.kap = copy(c); L)
"prices on their way (`ramp` of capacity_chain.jl): the old and the new K, the old and the new cost of a coordinate of gas, and where those coordinates are"
struct Drawn; K0::Vector{Float64}; K1::Vector{Float64}; gas0::Float64; gas1::Float64; at::CuMatrix{Bool}; end
Drawn(L::LongSteps, before, K1) = (at = L.Pr.V.bc .== before.now; L.Pr.V.bc === L.Pc.V.bc || error("Drawn: two cost vectors"); sum(at) > 0 || error("Drawn: no gas"); Drawn(copy(before.K), copy(K1), before.gas, before.now, at))
"the prices at the share t of the way, geometric in between; from t = 1 on the new ones to the bit"
function draw_prices!(L::LongSteps, D::Drawn, t)
    t = clamp(t, 0.0, 1.0); between(a, b) = t == 1 ? b : a * (b / a)^t; L.host = merge(L.host, (; K=between.(D.K0, D.K1))); gas = between(D.gas0, D.gas1); L.Pr.V.bc .= ifelse.(D.at, gas, L.Pr.V.bc); return L
end
"the smallest and the largest product distance x price of the last centre, over its weights: how far from the exact centre it stands"
products(L::LongSteps) = ((a, b) = extrema(L.centre.u .* L.centre.p ./ L.long); (agreed(min, L.Pr, a), agreed(max, L.Pr, b)))
"s, p <- on the curve s p = g: of the full step ds, dp (aim g) the one that grows, the other is g over it"
function curve_kernel!(s, p, ds, g)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if a <= size(s, 1); d = ds[a, t]; w = g[a, t]; if d > 0; v = s[a, t] + d; s[a, t] = v; p[a, t] = w / v; else; v = (w - p[a, t] * d) / s[a, t]; p[a, t] = v; s[a, t] = w / v; end; end; return
end
"where `short_way!` with its guard puts W per time step at every step's start, before the step is taken (the column of step i of a way at the end); nothing: nowhere. For studies of the ways, no part of them"
const GAINS = Ref{Union{Nothing,Vector{Vector{Float64}}}}(nothing)
"""
From x, s, p to the centre with the weights g by Newton's method on the curves s p = g of the limits (theory/27 §27.13; `curve` of theory/scripts/curve.jl): one solve a step, the full step for x always, no lengths; s and p stay positive with s p = g, u = A x + a0 may lie outside until the end. Not proved to arrive from everywhere.
It gives up after `most` steps (:steps), if the balance has never been below `worst` after `patience` steps (:balance; 0: no such end), at a number that is not finite (:numbers), and where the set-up fails (:setup; also in a kernel, by the root of a negative number) or finds no room for its capped limits (:room): the state is then of no use.
even: how exact the solves are (`answer!`). guard > 0: where W = sum of g d^2 / (1 + |d|), d = ds / s, what a step takes off the distance from the centre, has risen since the last step, this one is shortened to last W / W, at least guard (27 §27.14).
early > 0, sums(): the price sums at C.p in units of the widths: it also ends once x is inside, u within a factor of 2 of s, and a full step has changed the sums by less than early (root mean square) and 10 early (a single one); the prices stand long before every limit agrees with its distance.
settled(length of the step): asked after every step; true ends the way there with why = :open, wherever x is.
on: called after every step with its numbers; gain: W (NaN without even and guard), length: of the step. Returns arrived, steps, why not, steps shortened.
"""
function short_way!(C::Centre; even=0.0, guard=0.0, early=0.0, sums=nothing, settled=nothing, dual=0.01, most=60, patience=15, worst=0.5, on=(_...) -> nothing)
    (; T, mx, ns) = C.S.P.dims; d = distances!(C); n = shortened = 0; least = last_W = Inf; last_ = nothing; out(ok, why) = (; ok, steps=n, why, shortened)
    try
        for i in 1:most
            n = i; prices!(C); q = numbers(C; mu=1.0); direction!(C, C.d1, q, Val(:given); warm=false, even); a = 1.0
            if guard > 0; gain!(C, q, C.S.v.f); W = C.gain; GAINS[] === nothing || push!(GAINS[], C.host[1, :]); W > last_W && (a = max(guard, last_W / W); C.d1 .*= a; shortened += 1); last_W = W; end
            add!(C.x, a, C.S.v.f); @cuda threads=NL blocks=(grid(mx + 2ns), T) curve_kernel!(C.s, C.p, C.d1, C.g); d = distances!(C); r = balance!(C)
            on((; d..., dual=r, C.gain, length=a)); isfinite(d.off) && isfinite(d.mean) && isfinite(r) || return out(false, :numbers); d.low > 0 && d.off < 0.01 && r < dual && return out(true, nothing); least = min(least, r); 0 < patience <= n && least >= worst && return out(false, :balance)
            early > 0 && d.off <= 5 && (now_ = sums(); last_ !== nothing && a == 1 && d.low > 0 && d.off < 1 && (z = now_ .- last_; sqrt(sum(abs2, z) / length(z)) < early && maximum(abs, z) < 10early) && return out(true, nothing); last_ = now_)
            settled === nothing || !settled(a) || return out(true, :open)
        end
    catch e; e isa Union{ErrorException,Outgrown,DomainError,PosDefException,CUDA.CUDACore.KernelException,Broken} || rethrow(); return out(false, recover!(C.S.P.host.link, e isa Broken ? :broken : e isa Outgrown ? :room : e isa ErrorException && e.msg == LOST ? :numbers : :setup, :broken)); end
    return out(false, :steps)
end
"a way that did not arrive, every tenth step and the last three: the aim mu, the steps of x and s and of the prices, the smallest distance and the largest disagreement with s, the largest miss, the balance"
told(seen) = isempty(seen) ? "" : "; step: mu, lengths, low, off, miss, dual; " * join((@sprintf("%d: %.2g, %.2g %.2g, %.1g, %.1g, %.2g, %.2g", i, z.mu, z.ap, z.ad, z.low, z.off, z.miss, z.dual) for (i, z) in enumerate(seen) if i % 10 == 1 || i > length(seen) - 3), "; ")
"the distances a way starts with: those of the last centre, of an unfinished one what its prices say"
own_distances!(L::LongSteps) = (L.open ? (L.C.s .= L.C.g ./ L.C.p) : (L.C.s .= L.C.u); return)
"what a unit of a price sum does to the velocities, in widths, at the capacities c"
pulls(L::LongSteps, c) = (n = length(c); L.W.D .* L.r .* (Moves.on_place(L.w, c, ones(n)) .- Moves.on_place(L.w, c, zeros(n))))
"""
For `short_way!` at the capacities c of a step without rounds, which takes nothing but the price sums (theory/34 §34.12): do the forces stand? A full step has changed them by less than L.rough widths (root mean square), 10 times that (a single one) and 5 times that along the sum of every kind (a shortened step counts as if it had gone all the way), the step before by less than 2.5 times as much (the solves are inexact: one small change alone was followed by large ones in 1 way of 20 at 40 nodes hourly),
and no capacity has more than 1 % of its price sum from limits whose distance and price do not yet belong together (`:open`): one that creeps.
"""
function stands!(L::LongSteps, c)
    f = pulls(L, c); kinds = [findall(==(k), L.kind) for k in unique(L.kind)]; last_ = Ref{Any}(nothing); near = Ref(false); small(z, tol) = sqrt(sum(abs2, z) / length(z)) < tol && maximum(abs, z) < 10tol && all(i -> abs(sum(z[i])) / sqrt(length(i)) < 5tol, kinds)
    return function (a)
        now_ = sums_of(L, (; L.C.p), Val(:centre); kap=c)[1]; old, last_[] = last_[], now_; old === nothing && return false; z = f .* (now_ .- old) ./ a
        before, near[] = near[], small(z, 2.5L.rough); before && small(z, L.rough) || return false
        return all(sums_of(L, (; L.C.p, L.C.u, L.C.g), Val(:open); kap=c)[1] .<= 0.01 .* now_)
    end
end
"""
The capacities become c and the centre that of the new polytope, from the last centre with its distances and prices: with `short` by `short_way!`; without it, or if that does not arrive, by the steps of `weighted_centre!` (weights 1), and if they do not arrive, half the way first. Returns steps, iterations of their solves, how often the way was halved, solves without their accuracy, steps of the short way that its guard shortened,
and fell: did the short way fail, after how many steps and why (nothing: it did not). Nothing of the rounds is used, so it may follow another way at once.
rough: end it as `stands!` says; `ended` tells whether that happened (then L.open: no round may start there).
The chain's arrays are used, so its state is lost.
"""
function jump!(L::LongSteps, c; depth=4, short=L.short, rough=false)
    C = L.C; S = C.S; S.P = L.Pc; (; mx, ns, ml) = S.P.dims; view(C.h, mx+2ns+1:ml, :) .= 0; C.half = true; C.due = false; empty!(C.its); C.gave = 0; C.g .= CuArray(L.long); own_distances!(L); constants!(L, c); steps = Ref(0); fell = nothing; shortened = 0; seen = NamedTuple[]
    if short
        rel, C.rel = C.rel, L.short_acc; q = short_way!(C; even=L.short_even, guard=L.short_guard, early=L.short_early, sums=() -> L.r .* L.W.D .* sums_of(L, (; C.p), Val(:centre); kap=c)[1], settled=rough && L.rough > 0 ? stands!(L, c) : nothing, dual=min(0.01, L.stop), most=L.short_most, L.patience); C.rel = rel; (; shortened) = q; its, gave = sum(C.its), C.gave; if q.ok; L.kap = copy(c); keep_centre!(L); L.open = q.why === :open; return (; q.steps, its, halved=0, gave, shortened, fell, ended=L.open); end
        fell = (; q.steps, q.why); steps[] = q.steps; last_centre!(L); own_distances!(L); C.half = true; C.due = false
    end
    ok = weighted_centre!(C; tol=L.stop, dual=min(0.01, L.stop), L.most, on=z -> (steps[] += 1; push!(seen, z))); its, gave = sum(C.its), C.gave; if ok; L.kap = copy(c); keep_centre!(L); L.open = false; return (; steps=steps[], its, halved=0, gave, shortened, fell, ended=false); end
    depth > 0 || error("jump!: no centre after $(steps[]) steps, capacities moved by at most $(maximum(abs, c .- L.kap)) MW$(told(seen))"); last_centre!(L); q1 = jump!(L, (L.kap .+ c) ./ 2; depth=depth - 1, short=false); q2 = jump!(L, c; depth=depth - 1, short=false)
    return (; steps=steps[] + q1.steps + q2.steps, its=its + q1.its + q2.its, halved=1 + q1.halved + q2.halved, gave=gave + q1.gave + q2.gave, shortened, fell, ended=false)
end
"""
The dispatch at the last centre with fresh scores, and the start of the solves there, for all rounds that follow (`price_round!`, or `round!` of L.R and `price_sums` from its `between`): no capacity step is needed around them. seed, round: key of the random numbers and rounds done, the chain's own if not given; quiet: alpha = 0 in the first so many rounds from here (`schedule!`).
z: scores in place of those of (seed, round).
"""
function to_centre!(L::LongSteps; seed=L.R.seed, round=L.R.round, quiet=0, z=nothing)
    C, R = L.C, L.R; S = R.S; S.P = L.Pr; (; T, mx, ns) = S.P.dims; R.seed = UInt64(seed); R.round = round; R.quiet = quiet > 0 ? round + quiet : 0; R.F = merge(R.F, (; alpha=R.keeping, S.P.opts.kap))
    R.x .= C.x; R.u .= C.u; S.P.V.ref .= C.x; z === nothing ? (@cuda threads=NL blocks=(grid(mx + 2ns), T) fresh_kernel!(R.z, Keys(R.seed, R.round, S.P.dims.from))) : copyto!(R.z, z); return L
end
function sums_of(L::LongSteps, q, kind; kap=L.kap)
    S = L.R.S; (; T, Th) = S.P.dims; @cuda threads=NL blocks=size(L.out, 2) shmem=8NL price_kernel!(L.out, q, kind, (T, Th), L.H, CuArray(kap), L.big, L.small)
    o = agreed(+, S.P, Array(L.out)); n = length(L.kap); s, cut, hit = zeros(n), zeros(n), zeros(Int, n); for (i, j) in enumerate(L.host.cap); s[j] += o[1, i]; cut[j] += o[2, i]; hit[j] += Int(o[3, i]); end; all(isfinite, s) || error("prices that are no numbers"); return s, cut, hit
end
"The income of every kind in every week (kinds x weeks): sum over its capacities of kappa_i times the part of the week's hours in the price sum of i as `sums_of` gives it, clipped alike; so its sum over the weeks is that of kappa_i s_i"
income_of(L::LongSteps, q, kind; kap=L.kap) = (W = L.weeks; @cuda threads=NL blocks=size(W.out) shmem=8NL income_kernel!(W.out, q, kind, L.R.S.P.dims.Th, L.H, W.lists, CuArray(kap), L.big, L.small); agreed(+, L.R.S.P, Array(W.out)))
"what the prices of a round are made of, at its f, before its move"
at_round(L::LongSteps, K) = (R = L.R; P = R.S.P; (; nx, ns, mx) = P.dims; q = inputs(R, K); (; f=answer(R.S), q.w, q.b, q.a0, P.G, P.opts.c, nx, ns, mx))
"price sums per capacity at the round's f, before its move: s, the part cut off, prices clipped"
price_sums(L::LongSteps, K) = sums_of(L, at_round(L, K), Val(:round))
"the same from the prices of the last centre (`relax=0` of longstep.jl): no round is needed, none is disturbed"
centre_sums(L::LongSteps) = sums_of(L, (; L.C.p), Val(:centre))
"the income by week from the prices of the last centre, at any time until the next way"
centre_income(L::LongSteps) = income_of(L, (; L.C.p), Val(:centre))
"one round and its price sums per capacity: s, the part cut off, prices clipped; income: with the income by week (`income_of`) as a fourth"
price_round!(L::LongSteps; given=nothing, shorten=false, income=false) = (p = Ref{Any}(nothing); round!(L.R; given, shorten, between=K -> (p[] = income ? (price_sums(L, K)..., income_of(L, at_round(L, K), Val(:round))) : price_sums(L, K))); p[])
"operation and capital, EUR/a, at the state of the rounds"
function total_cost(L::LongSteps); R = L.R; S = R.S; (; T, nx, ns) = S.P.dims; next_level!(S.P, R.x, nx); @cuda threads=NL blocks=T shmem=8NL cost_kernel!(S.part, R.x, S.P.V.bc, R.F, nx, ns, CuArray(vec(L.long))); return total(S) / L.host.beta + dot(L.host.K, L.kap) + L.host.const_; end
"where `force!` puts every round of a step, thrown away or used: accepted, the share of its way that a shortened one went (NaN: not shortened), its price sums; nothing: nowhere, and only the used rounds have price sums. For studies, no part of the chain"
const ROUNDS = Ref{Union{Nothing,Vector{NamedTuple}}}(nothing)
"""
The centre at the capacities c, the rounds from there, the force on the coordinate from the mean of the price sums. given(i): random numbers in place of the chain's own, i = 0: the fresh scores, then those of round i. on(i, prices): called after the centre (0) and after every round (tests). Fills L.info.
With L.shares a step may have no rounds: then the dispatch, and with it the cost, is that of the centre. info.s: the mean of the rounds, without them s_c + d; info.share: ran, p (the chance this step had), centre (s_c), base (s_c + d), res (s - s_c - d, or nothing), wide (that in units of the widths: what it is as a force on the velocity, before the directions), beyond, scatter, doubled (`learn!`), alone: does the learned line stand alone in this step (shares.jl): then the force is that of base with rounds too, and info.s and res are measured only; enters: does its measurement enter what is learned.
info.income: nothing without rounds; else the income by week (`income_of`), rounds: the mean over the rounds whose prices count, centre: that of the centre they started from. It is only read, nothing of the step depends on it.
"""
function force!(L::LongSteps, c; given=nothing, on=(_...) -> nothing, whole=true)
    R = L.R; S = R.S; at_(f) = (CUDA.synchronize(); @elapsed (f(); CUDA.synchronize())); empty!(S.time); q = nothing; Q = L.shares; ran = Q === nothing || due(Q, L.step, rand(CpuSums.keyed(L.seed, L.step, (1 << 25) + 1, 1))); sc = nothing; t1 = at_(() -> (L.mixed === nothing ? (q = jump!(L, c; rough=!(ran || whole)); Q === nothing || (sc = centre_sums(L))) : Q === nothing ? error("force!: a mixed year without shares") : ((q, sc) = both_ways!(L.mixed, L, c, ran)))); way = copy(S.time); empty!(S.time); n = length(c); s2, s, cut, hit = zeros(n), zeros(n), zeros(n), zeros(Int, n)
    its = Int[]; ok = Bool[]; why = Symbol[]; used = 0; seen = NamedTuple[]; again = 0; fix = 0.0; capped = 0; income = zeros(size(L.weeks.out)); t2 = at_() do
        L.mixed === nothing || ran || return
        to_centre!(L; L.quiet, z=given === nothing ? nothing : given(0)); on(0, nothing)
        for i in 1:(ran ? L.calm + L.relax : 0)
            G = given === nothing ? nothing : given(i); a = nothing; i > L.calm ? (a = price_round!(L; given=G, income=true)) : ROUNDS[] === nothing ? round!(R; given=G, shorten=i <= L.shorten) : (a = price_round!(L; given=G, shorten=i <= L.shorten)); ROUNDS[] === nothing || (push!(ROUNDS[], (; R.last.ok, part=get(R.last, :part, NaN), s=Float32.(a[1]))); i > L.calm || (a = nothing)); push!(its, R.solved.its); push!(ok, R.last.ok); push!(why, R.solved.why); push!(seen, get(S.notes, :window_seen, (; rises=Float64[], firsts=Int[], next=NaN))); again += R.solved.again; fix = max(fix, abs(R.last.fix)); capped = max(capped, S.notes[:capped].limits); on(i, a)
            a === nothing || why[end] !== :none || (used += 1; s .+= a[1] ./ L.relax; s2 .+= a[1] .^ 2 ./ L.relax; cut .+= a[2] ./ L.relax; hit .+= a[3]; income .+= a[4])      # a solve that ran out of iterations is refused, and its prices mean nothing
        end
        ran && L.relax > 0 && (2used >= L.relax || error("force!: only $used of the $(L.relax) rounds for the prices have a finished solve ($(join(why, " ")))"); used == L.relax || (q_ = L.relax / used; s .*= q_; s2 .*= q_; cut .*= q_))
    end
    price = s; share = nothing
    if Q !== nothing
        u = pulls(L, c); z = Moves.place(L.w, c) ./ L.W.D; z = abscissa(Q, c, z); base = sc[1] .+ expected(Q, z, L.step) ./ u; res = ran ? s .- base : nothing; price = priced_(Q, L.step, base, res); ran || ((s, cut, hit) = (base, sc[2], sc[3])); share = (; ran, p=chance(Q, L.step), centre=sc[1], base, res, wide=nothing, beyond=NaN, scatter=NaN, doubled=false, enters=ran && enters(Q, L.step), alone=lone(Q, L.step))
        ran && (wide = u .* res; share = merge(share, (; wide), learn!(Q, L.step, z, u .* (s .- sc[1]), L.mixed === nothing || L.mixed.info.other ? wide : wide .+ L.mixed.info.change)))      # the force is fixed: only now
    end
    L.force = Moves.on_place(L.w, c, L.r .* (price .- L.host.beta .* L.host.K)); noise = ran && L.relax > 1 ? sqrt.(max.(s2 .- s .^ 2, 0.0) .* (L.relax / (L.relax - 1))) : fill(NaN, n)      # of one round
    L.info = (; theta=0.0, q.steps, drag=q.its, q.halved, its, ok, fix, s, noise, cut, hit, cost=L.mixed === nothing || ran ? total_cost(L) : (copyto!(L.mixed.M.R.x, L.mixed.M.C.x); total_cost(L.mixed.M)), mixed=L.mixed === nothing ? nothing : L.mixed.info, seconds=(t1, t2), q.gave, q.shortened, q.fell, q.ended, unfinished=count(!=(:none), why), left=ran ? L.relax - used : 0, windows=seen, again, capped, way, rounds=copy(S.time), share, income=used > 0 ? (; rounds=income ./ used, centre=centre_income(L)) : nothing); return L.force
end
"One capacity step: half kick, half way, friction and noise, half way, centre and prices at the new capacities, half kick (`capacity_step!` of longstep.jl). noise = false: neither friction nor noise; by: what makes the force, for several years `force!` of years.jl"
function capacity_step!(L::LongSteps; noise=true, by=force!, more...)
    h = L.eps / 2; L.step += 1; lo, hi = Moves.place(L.w, L.lo), Moves.place(L.w, L.hi); L.v .+= h .* pull_back(L.W, L.force); y = Moves.place(L.w, L.kap); one_ = isempty(L.W.rho); go!() = one_ ? (y .+= h .* L.W.D .* L.v) : drift!(L.W, L.v, y, h, lo, hi); go!()
    noise && (o = exp(-L.gamma * L.eps); L.v .= o .* L.v .+ sqrt(1 - o^2) .* randn(CpuSums.keyed(L.seed, L.step, 1 << 25, 1), length(y)))
    go!(); one_ && Moves.reflect!(y, L.v, lo, hi); by(L, clamp.(Moves.capacity(L.w, y), L.lo, L.hi); more...); L.v .+= h .* pull_back(L.W, L.force); return L
end
const BESIDE = 2^31                                        # numbers of rounds beyond those of any step: side checks, trials
"""
How wrong the prices of the last step are: `rounds` more rounds at the same capacities from where its rounds ended, random numbers of their own; b per capacity: (price sum of the step - mean over the later half) / (beta x capital cost), se: the error of that mean from batches of 5 (`side_check!` of longstep.jl). The chain is put back.
After a step without rounds they start from the centre, and the price sum of the step is that of its force, s_c + d; so it is with rounds too where the learned line stands alone. The first L.shorten of them are shortened when refused, as in a step: from a centre most of the first rounds are refused at hourly steps on the full grid. Their first half has to be longer than the prices need to arrive.
With L.shares also ran, base (the error of s_c + d, in every step) and tens (the mean of every ten rounds less that of the later half: how they arrive).
income: by week (`income_of`), kinds x weeks: rounds, the mean over the later half, centre, tens, the mean of every ten rounds (kinds x weeks x tens; here nothing is taken off); kinds: their names.
"""
function side_check!(L::LongSteps, cost; rounds=60)
    R = L.R; w = rounds ÷ 2; 20 <= rounds < 1000 && rounds % 10 == 0 || error("side_check!: 20, 30, ... rounds"); L.open && error("side_check!: the way to this centre was not finished"); L.mixed === nothing || L.info.share.ran || error("side_check!: no hourly centre in this step"); ref = L.host.beta .* cost; q = L.info.share; own = q !== nothing && q.alone ? q.base : L.info.s; kept = map(Array, (R.x, R.u, R.z)); quiet = R.quiet; C0 = (R.round, R.last, R.solved, R.done, R.accepted, R.outside, R.kept, copy(R.solves))
    at_ = BESIDE + L.step * 2^10; q === nothing || q.ran ? (R.round = at_) : to_centre!(L; round=at_, L.quiet); fresh = !(q === nothing || q.ran); S = zeros(length(ref), rounds); V = zeros(size(L.weeks.out)..., rounds); for i in 1:rounds; a = price_round!(L; shorten=fresh && i <= L.shorten, income=true); j = i > 1 && R.solved.why !== :none ? i - 1 : 0; S[:, i] .= j > 0 ? S[:, j] : a[1]; V[:, :, i] .= j > 0 ? V[:, :, j] : a[4]; end; ok = R.accepted - C0[5]; copyto!.((R.x, R.u, R.z), kept); R.round, R.last, R.solved, R.done, R.accepted, R.outside, R.kept, R.solves = C0; R.quiet = quiet
    late = @view S[:, w+1:end]; batch = reduce(hcat, [mean(late[:, i:i+4]; dims=2) for i in 1:5:w]); m = vec(mean(late; dims=2)); over(J) = dropdims(mean(@view(V[:, :, J]); dims=3); dims=3); income = (; L.weeks.kinds, rounds=over(w+1:rounds), centre=centre_income(L), tens=stack(over(i:i+9) for i in 1:10:rounds)); z = (; b=(own .- m) ./ ref, se=vec(std(batch; dims=2)) ./ sqrt(size(batch, 2)) ./ ref, ok, income); q === nothing && return z
    return (; z..., q.ran, base=(q.base .- m) ./ ref, tens=reduce(hcat, [(vec(mean(@view(S[:, i:i+9]); dims=2)) .- m) ./ ref for i in 1:10:rounds]))
end
"what a chain needs to go on bit by bit, in the CPU's order (`state` of longstep.jl, but for the capacities and forces of all steps); cx, cu: the dispatch after the last round, for the reader alone"
state(L::LongSteps) = (P = L.R.S.P; (; cx=to_cpu(P, L.R.x), cu=limits_back(P, L.R.u), L.kap, v=copy(L.v), sig=copy(L.W.D), L.force, x=to_cpu(P, L.centre.x), u=limits_back(P, L.centre.u), p=limits_back(P, L.centre.p), L.step, L.R.round, L.open, (L.mixed === nothing ? (;) : (; mixed=kept_mixed(L.mixed)))...))
"The stores of the slow directions of the rounds after `settle` of them from the last centre (`slow_shares`), for labels of their own; the chain is lost"
function learn(L::LongSteps; settle=10, rounds=4); L.open && error("learn: no centre"); R = L.R; round = R.round; R.round = BESIDE; to_centre!(L); for _ in 1:settle; round!(R); end; q = slow_shares(R; rounds); R.round = round; return q; end
"the blocks (lists of positions) and labels of the file d with labels of their own for the stores `alone` (numbers of the problem)"
zones_of(d, alone; few=16) = (block = zeros(Int, d.dims.ns); for (i, l) in enumerate(d.lists); block[l] .= i; end; labels(block, d.base, few, Int.(indexin(alone, d.stores))))
"the memory of the steps and of their solver back to the card"
function free!(L::LongSteps); C, R = L.C, L.R; release!(C.S); for x in (C.x, C.s, C.p, C.u, C.g, C.h, C.d1, C.d2, C.y1, C.kept, R.wt, R.wa, L.H.base, L.H.prof); CUDA.unsafe_free!(x); end; GC.gc(); CUDA.reclaim(); return; end
