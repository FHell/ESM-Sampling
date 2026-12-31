# The search for the centre with given weights and for the volumetric centre on the GPU (barrier/src/volumetric.jl, where the method stands: `plain_centre`, `weighted_centre`, `leverages`, `volumetric`, `choose!`), with the set-up and the solve of the rounds (theory/33_gpu.md §33.12). Limits as in round.jl,
# without walls. Unknowns: x, the distances s and the prices p. One set-up with the weights h = p / s serves any number of solves; a direction is fixed by its aim for the products s p (`aim`), one number per limit that is made where it is used.
# The right side A'(aim / s - h (u - s)) - (beta c - A'p) - ... is A'e - beta c with e = (aim - p (u - s)) / s: A'p is in e, so nothing of it is cancelled.
"""
What a search keeps on the card beside the solver S: the state x, s, p, u = A x + a0; g: the weights of the centre; h: those of the matrix (walls: 0); d1, d2: changes of s in the first and in a later direction; y1: that of x in the first one. a0, lo, up: distances at x = 0.
correctors, longer: in the passes up to so many further solves per step, each for a step longer by so much; kept: their aims, one number per limit.
pick: how the blocks are chosen (`Picking` in volumetric.jl): labels of their own (own), stores per block (most, least), the node of every store if the merging starts from nodes (nodes; nothing: from single stores), after a solve of more than `above` iterations; warm: the further solves of a step begin at the last answer; base: per store the part of the grid; order: the numbers of the stores in the problem's lists.
"""
mutable struct Centre
    S::Solver; a0::NamedTuple; x::CuMatrix{Float64}; s::CuMatrix{Float64}; p::CuMatrix{Float64}; u::CuMatrix{Float64}; g::CuMatrix{Float64}; h::CuMatrix{Float64}; d1::CuMatrix{Float64}; d2::CuMatrix{Float64}; y1::CuMatrix{Float64}; part::CuMatrix{Float64}; host::Matrix{Float64}
    tol::Float64; rel::Float64; lag::Int; most::Int; pick::NamedTuple; due::Bool; chosen::Vector{NamedTuple}; lists::Vector{Vector{Int}}; zone::Vector{Int}
    its::Vector{Int}; more::Int; gave::Int; error::Float64; matrices::Int; capped::Int; time::Dict{String,Float64}; correctors::Int; longer::Float64; further::Int; kept::CuMatrix{Float64}; half::Bool; gain::Float64       # iterations of every solve; further starts; solves without the accuracy; largest error a check found, relative to what was asked; set-ups, the largest number of capped limits, seconds; correctors tried; may the coarse vectors' energies come from half solves?; the first sum of `gain!` for the last answer looked at, NaN: none
end
"d: the fixed data (scripts/centre_host.jl); x, s: a start in the CPU's order, s its distances (nothing: made from x), p: prices (nothing: 0). zone, lists: the present choice"
function Centre(S::Solver, d; x, s=nothing, p=nothing, g=nothing, tol=1e-2, rel=5e-2, lag=2, most=1000, own=64, above=30, lists=nothing, zone=S.P.host.zone, correctors=0, longer=0.3, warm=true, cap=16, nodes=nothing)
    P = S.P; (; T, Th, Ta, nx, mx, ns, ml) = P.dims; m = mx + 2ns; P.host.link === nothing || own == 0 && above == typemax(Int) || error("a split year: no choice of blocks on the way"); a0 = limits_here(P, d.a0); here(v) = CuArray(limits_here(P, v)); z_(n...) = CUDA.zeros(Float64, n...); a0_ = (; a0=CuArray(a0[1:mx, :]), lo=CuArray(a0[mx+1:mx+ns, 1]), up=CuArray(a0[mx+ns+1:m, 1]))
    C = Centre(S, a0_, CuArray(to_here(P, x)), z_(m, T), z_(m, T), z_(m, T), CUDA.ones(Float64, m, T), z_(ml, T), z_(m, T), z_(m, T), z_(nx + ns, Th), z_(8, T), zeros(8, Ta), tol, rel, lag, most, (; own=min(own, ns), most=cap, least=0.002, few=16, above, d.base, warm, nodes), false, NamedTuple[], something(lists, d.lists), copy(zone), Int[], 0, 0, 0.0, 0, 0, S.time, correctors, longer, 0, correctors > 0 ? z_(m, T) : z_(0, 0), true, NaN)
    distances!(C); s === nothing ? (C.s .= C.u) : (C.s .= here(s)); p === nothing || (C.p .= here(p)); g === nothing || (C.g .= here(g)); return C
end
"GB on the card that a search takes beside its solver; passing: one array of the limits on its way there (the vectors for the slow directions stay on the card only where there is room for them: `keeper`)"
function needs_centre(P::Problem; correctors=4); (; T, nx, mx, ns, ml) = P.dims; g(n) = 8n * T / 1e9; m = mx + 2ns; return (; state=g(nx + ns + 5m), weights_of_a_step=g(ml), changes=g(2m + nx + ns), kept=correctors > 0 ? g(m) : 0.0, distances_at_0=g(mx), passing=g(m)); end
"sums or largest values over the steps, made on the CPU"
parts!(C::Centre) = steps_on_host!(C.S.P, C.host, C.part)
"limits of the year"
limits_of(C::Centre) = size(C.s, 1) * C.S.P.dims.Ta
highest(C::Centre, i) = maximum(@view C.host[i, :]); summed(C::Centre, i) = sum(@view C.host[i, :])

# ---- one number per limit
"A f at limit a: the change of its distance when x changes by f"
@inline along(G, f, nx, mx, ns, a, t, t2) = a <= mx ? plain(G.rows, a, f, t, t2, nx + ns, ns, 0.0) : (@inbounds a <= mx + ns ? f[nx+a-mx, t] : -f[nx+a-mx-ns, t])
"change of the price with that of the distance, ds, and the aim v for the product"
@inline priced(q, a, t, ds, v) = @inbounds (v - q.p[a, t] * ds) / q.s[a, t] - q.p[a, t]
"The aim of a direction: :pure: 0; :mean: mu, less the second-order part of the pure step in d1, cut at 10 mu (Mehrotra); :given: mu g; :again: the same, less what the step in d1 misses, cut; :kept: as it stands in `kept`; :longer: that, and the products of the step in d1, made longer to bp, bd, brought back into mu g (0.1 to 10) (Gondzio; `search` in theory/scripts/check_centre_correctors.jl)"
@inline aim(q, ::Val{:pure}, a, t) = 0.0
@inline aim(q, ::Val{:mean}, a, t) = (ds = @inbounds(q.d1[a, t]); q.mu - clamp(ds * priced(q, a, t, ds, 0.0), -10q.mu, 10q.mu))
@inline aim(q, ::Val{:given}, a, t) = @inbounds q.mu * q.g[a, t]
@inline function aim(q, ::Val{:again}, a, t)
    @inbounds begin; v = q.mu * q.g[a, t]; m1 = q.mu * max(q.g[a, t], 0.1); ds = q.d1[a, t]; return v - clamp((q.s[a, t] + ds) * (q.p[a, t] + priced(q, a, t, ds, v)) - v, -0.9m1, 3m1); end
end
@inline aim(q, ::Val{:kept}, a, t) = @inbounds q.kept[a, t]
@inline function aim(q, ::Val{:longer}, a, t)
    @inbounds begin; v = q.kept[a, t]; ds = q.d1[a, t]; goal = q.mu * q.g[a, t]; far = (q.s[a, t] + q.bp * ds) * (q.p[a, t] + q.bd * priced(q, a, t, ds, v)); return v + max(clamp(far, 0.1goal, 10goal) - far, -10goal); end
end
"the number e of the right side A'e - cost beta c; :noise: sqrt(h) z"
@inline pull(q, kind, a, t) = @inbounds (aim(q, kind, a, t) - q.p[a, t] * (q.u[a, t] - q.s[a, t])) / q.s[a, t]
@inline pull(q, ::Val{:noise}, a, t) = @inbounds sqrt(q.h[a, t]) * noise(q.K, a, t)
cost(::Val) = 1.0; cost(::Val{:noise}) = 0.0
"the numbers a kernel needs, those of the running step (mu, K) after them"
numbers(C::Centre; more...) = (; C.s, C.p, C.u, C.g, C.d1, C.h, C.kept, more...)

# ---- the solve
"With r = ds / s, ds = A x + u - s the change that the direction x brings, per step the sums of g r^2 / (1 + |r|) and of g r^2"
function gain_kernel!(part, x, q, G, nx, mx, ns)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(x, 2)); buf = shared(NL, 0); w = d = 0.0
    @inbounds begin; @mine a mx + 2ns NL begin; r = abs((along(G, x, nx, mx, ns, a, t, t2) + (q.u[a, t] - q.s[a, t])) / q.s[a, t]); y = q.g[a, t] * r^2; d += y; w += y / (1 + r); end; w = lane_sum(w, buf); d = lane_sum(d, buf); l == 1 && (part[1, t] = w; part[2, t] = d); end; return
end
"the square of (first sum) / root(second sum): to this, times a share, the error of a solve may add up"
function gain!(C::Centre, q, x); P = C.S.P; (; T, nx, mx, ns) = P.dims; next_level!(P, x, nx); @cuda threads=NL blocks=T shmem=8NL gain_kernel!(C.part, x, q, P.G, nx, mx, ns); parts!(C); w, d = summed(C, 1), summed(C, 2); isfinite(d) || error(LOST); C.gain = w; return d == 0 ? 0.0 : w^2 / d; end
const EVERY = 5      # iterations between two looks at `gain!`
const LOST = "the solve lost its numbers"
"e = pull - h A f of the steps o + 1, ...; `residual_kernel!` makes R of it"
function pull_kernel!(e, f, h, q, kind, G, nx, ns, mx, o)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; a <= size(e, 1) || return; @inbounds e[a, s_] = a > mx + 2ns ? 0.0 : pull(q, kind, a, t) - h[a, t] * along(G, f, nx, mx, ns, a, t, after(t, size(f, 2))); return
end
"R = A'e - cost beta c - A'h A f from f itself"
function left!(C::Centre, q, kind)
    S = C.S; P = S.P; (; T, nx, ns, mx) = P.dims; (; R, up, f, e) = S.v; next_level!(P, f, nx); for J in chunks(T, size(e, 2)); n = length(J); o = J[1] - 1; @cuda threads=NL blocks=(grid(size(e, 1)), n) pull_kernel!(e, f, C.h, q, kind, P.G, nx, ns, mx, o); @cuda threads=NL blocks=(grid(nx + ns), n) residual_kernel!(R, up, e, P.V.bc, cost(kind), P.G, nx, ns, mx, o); end; last_step!(P, up); @cuda threads=NL blocks=T residual_ends!(R, up, nx); return
end
"""
y with A'h A y = b, from 0, in S.v.f; b by `pull`. The coarse guess, then `descend!` until the last `lag` iterations gained less than max(tol^2, rel^2 times all), as `solve` of volumetric.jl. Then the residual from y itself and one step more along its answer: that shows what the solver believed of itself wrongly, and a solve that is
off by more than was asked goes on. warm: from the last answer with the same matrix, in S.v.f, in place of 0: near a centre the directions of a step differ little.
even > 0 (first direction of a step with the aim mu g only): in place of rel the share `even` of what the step itself brings nearer to the centre (`gain!`; theory/27 §27.14, Corollary 124). A few limits that go over hundreds of their distances lead the length of the whole step, but not this. C.y1 is used.
"""
function answer!(C::Centre, q, kind; tol=C.tol, rel=C.rel, most=C.most, watch=nothing, warm=false, even=0.0)
    S = C.S; v = S.v; (; f, R, z, l) = v; gains = Float64[]; all_ = 0.0; goal = Inf; C.gain = NaN; asked() = even > 0 ? goal : max(tol^2, rel^2 * (all_ + sum(gains))); fine = false
    aimed(x) = (goal = max(tol^2, even^2 * gain!(C, q, x))); so_far() = (y = C.y1; copyto!(y, z); put!(S, y, l); steps_last!(S, y, l); add!(y, 1.0, f); aimed(y))      # the answer as the descent has it
    enough(n) = n >= C.lag && (last_ = sum(@view gains[end-C.lag+1:end]); even > 0 && (n % EVERY == 0 || last_ < goal) && so_far(); last_ < asked())
    warm || (f .= 0); before_ = warm ? energy(S, f, C.h) : 0.0; left!(C, q, kind); precondition!(S, z, R; start=true); all_ = dot_(S, z, R) + before_; isfinite(all_) || error(LOST); add!(f, 1.0, z)
    for go in 0:AGAIN
        left!(C, q, kind); steps_first!(S, z, R); why = descend!((n, _) -> enough(n), S, gains, 1.0; most, watch); why === :number && error(LOST); put!(S, z, l); steps_last!(S, z, l); add!(f, 1.0, z); watch === nothing || break; even > 0 && aimed(f)
        warm && (all_ = energy(S, f, C.h) - sum(gains)); left!(C, q, kind); precondition!(S, z, R); err = dot_(S, z, R); isfinite(err) || error(LOST); C.error = max(C.error, err / asked()); err > 0 && (add!(f, err / energy(S, z, C.h), z); all_ += err); fine = 0 <= err <= 4asked(); (fine || why === :most) && break; C.more += go < AGAIN
    end
    push!(C.its, length(gains)); C.gave += !fine; haskey(S.notes, :gains) && push!(S.notes[:gains], (; gains, goal)); return C
end

# ---- the step
"u <- A x + a0; part: the least u, the largest |u / s - 1|, the largest |s p - g| / max(g, 0.1), sum of s p, the largest s p"
function distances_kernel!(part, u, x, s, p, g, a0, G, nx, mx, ns)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(x, 2)); buf = shared(NL, 0); low = Inf; off = miss = all_ = top = 0.0
    @inbounds begin
        @mine a mx + 2ns NL begin; y = a <= mx ? plain(G.rows, a, x, t, t2, nx + ns, ns, a0.a0[a, t]) : a <= mx + ns ? a0.lo[a-mx] + x[nx+a-mx, t] : a0.up[a-mx-ns] - x[nx+a-mx-ns, t]; u[a, t] = y; low = min(low, y); off = max(off, abs(y / s[a, t] - 1)); v = s[a, t] * p[a, t]; miss = max(miss, abs(v - g[a, t]) / max(g[a, t], 0.1)); all_ += v; top = max(top, v); end
        low = -lane_max(-low, buf); off = lane_max(off, buf); miss = lane_max(miss, buf); all_ = lane_sum(all_, buf); top = lane_max(top, buf); l == 1 && (part[1, t] = -low; part[2, t] = off; part[3, t] = miss; part[4, t] = all_; part[5, t] = top)
    end; return
end
"the same as numbers: low, off, miss, mean product, top"
function distances!(C::Centre)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; next_level!(P, C.x, nx); @cuda threads=NL blocks=T shmem=8NL distances_kernel!(C.part, C.u, C.x, C.s, C.p, C.g, C.a0, P.G, nx, mx, ns); parts!(C); return (; low=-highest(C, 1), off=highest(C, 2), miss=highest(C, 3), mean=summed(C, 4) / limits_of(C), top=highest(C, 5))
end
"ds <- A f + u - s; part: the largest -ds / s and -dp / p"
function change_kernel!(part, ds, f, q, kind, G, nx, mx, ns)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(f, 2)); buf = shared(NL, 0); r1 = r2 = -Inf
    @inbounds begin
        @mine a mx + 2ns NL begin; v = along(G, f, nx, mx, ns, a, t, t2) + (q.u[a, t] - q.s[a, t]); w = priced(q, a, t, v, aim(q, kind, a, t)); ds[a, t] = v; r1 = max(r1, -v / q.s[a, t]); r2 = max(r2, -w / q.p[a, t]); end
        r1 = lane_max(r1, buf); r2 = lane_max(r2, buf); l == 1 && (part[1, t] = r1; part[2, t] = r2)
    end; return
end
"sum of the products after steps ap in s and ad in p"
function product_kernel!(part, ds, q, kind, ap, ad)
    l = Int(threadIdx().x); t = Int(blockIdx().x); buf = shared(NL, 0); s = 0.0; @inbounds begin; @mine a size(ds, 1) NL begin; v = ds[a, t]; s += (q.s[a, t] + ap * v) * (q.p[a, t] + ad * priced(q, a, t, v, aim(q, kind, a, t))); end; s = lane_sum(s, buf); l == 1 && (part[1, t] = s); end; return
end
"s <- s + ap ds, p <- p + ad dp"
function move_limits!(s, p, ds, q, kind, ap, ad)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds if a <= size(s, 1); v = ds[a, t]; w = priced(q, a, t, v, aim(q, kind, a, t)); s[a, t] += ap * v; p[a, t] += ad * w; end; return
end
"A direction with the present set-up: the change of x in S.v.f, that of s in ds; returns the largest -ds / s and -dp / p"
function direction!(C::Centre, ds, q, kind; warm=C.pick.warm && ds !== C.d1, even=0.0)
    part(() -> answer!(C, q, kind; warm, even), C.S, "solves"); P = C.S.P; (; T, nx, mx, ns) = P.dims; next_level!(P, C.S.v.f, nx); C.pick.above < C.its[end] && isempty(C.chosen) && (C.due = true); @cuda threads=NL blocks=T shmem=8NL change_kernel!(C.part, ds, C.S.v.f, q, kind, P.G, nx, mx, ns); parts!(C); return highest(C, 1), highest(C, 2)
end
lengths(r, f=0.95) = min.(1.0, f ./ max.(1e-9, r))
function move!(C::Centre, dx, ds, q, kind, ap, ad)
    (; T, mx, ns) = C.S.P.dims; @cuda threads=NL blocks=(grid(mx + 2ns), T) move_limits!(C.s, C.p, ds, q, kind, ap, ad); add!(C.x, ap, dx); return C
end
function weight_kernel!(h, s, p); a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds a <= size(s, 1) && (h[a, t] = p[a, t] / s[a, t]); return; end
"The set-up with the weights h; before it the choice of blocks if one is due. Where many steps fail the test of the half solves they would be made twice: once a fifth of them has, full answers at once, until the next pass (at 256 nodes, 2 920 steps: a fifteenth at most)"
function matrix!(C::Centre)
    C.due && choose!(C); C.matrices += 1; part(() -> setup!(C.S, C.h; half=C.half ? C.S.P.opts.half : false), C.S, "set-ups"); (; Ta, r) = C.S.P.dims; worth_half(Ta, r) && agreed(+, C.S.P, C.S.notes[:coarse][3]) > Ta ÷ 5 && (C.half = false); C.capped = max(C.capped, C.S.notes[:capped].limits); return C
end
prices!(C::Centre) = ((; T, mx, ns) = C.S.P.dims; @cuda threads=NL blocks=(grid(mx + 2ns), T) weight_kernel!(C.h, C.s, C.p); matrix!(C))
"The largest |beta c - A'p| / (|beta c| + |A|'p) over the coordinates; D (in S.v.z): the second sum alone"
function balance_kernel!(R, D, up, un, p, bc, G, nx, ns, mx)
    i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); i <= nx + ns || return; s = d = 0.0
    @inbounds begin
        for k in G.cols.p[i]:G.cols.p[i+1]-1; e = G.cols.v[k] * p[G.cols.i[k], t]; s += e; d += abs(e); end
        if i > nx; q = i - nx; a, b = p[mx+q, t], p[mx+ns+q, t]; s += a - b; d += a + b; r = v = 0.0; for k in G.next.p[q]:G.next.p[q+1]-1; e = G.next.v[k] * p[G.next.i[k], t]; r += e; v += abs(e); end; up[q, t] = r; un[q, t] = v; end; R[i, t] = bc[i, t] - s; D[i, t] = d
    end; return
end
function ends_kernel!(R, D, up, un, nx); @at_level(size(up, 1)); t0 = before(t, size(up, 2)); @inbounds begin; R[nx+q, t] -= up[q, t0]; D[nx+q, t] += un[q, t0]; end; return; end
function ratio_kernel!(part, R, D, bc); l = Int(threadIdx().x); t = Int(blockIdx().x); buf = shared(NL, 0); m = 0.0; @inbounds @mine i size(R, 1) NL (m = max(m, abs(R[i, t]) / (abs(bc[i, t]) + D[i, t]))); m = lane_max(m, buf); @inbounds l == 1 && (part[1, t] = m); return; end
function balance!(C::Centre)
    S = C.S; P = S.P; (; T, nx, mx, ns) = P.dims; (; R, z, up, c) = S.v; @cuda threads=NL blocks=(grid(nx + ns), T) balance_kernel!(R, z, up, c, C.p, P.V.bc, P.G, nx, ns, mx); last_step!(P, up); last_step!(P, c); levels_(ends_kernel!, S, R, z, up, c, nx); @cuda threads=NL blocks=T shmem=8NL ratio_kernel!(C.part, R, z, P.V.bc); parts!(C); return highest(C, 1)
end

"One step to the plain centre from s, p as they are: the pure direction, its mean product gives mu, then the corrected one. Returns mu and the step's numbers"
function plain_step!(C::Centre)
    prices!(C); T = C.S.P.dims.T; q = numbers(C); (; now) = (; now=dot(C.s, C.p) / length(C.s)); ap, ad = lengths(direction!(C, C.d1, q, Val(:pure)), 1.0); @cuda threads=NL blocks=T shmem=8NL product_kernel!(C.part, C.d1, q, Val(:pure), ap, ad); parts!(C)
    mu = max(1.0, clamp((summed(C, 1) / length(C.s) / now)^3, 1e-3, 1.0) * now); q = numbers(C; mu); ap, ad = lengths(direction!(C, C.d2, q, Val(:mean))); move!(C, C.S.v.f, C.d2, q, Val(:mean), ap, ad); return (; mu, ap, ad, distances!(C)..., dual=balance!(C))
end
function keep_kernel!(kept, q, kind); a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds a <= size(kept, 1) && (kept[a, t] = aim(q, kind, a, t)); return; end
keep!(C::Centre, q, kind) = ((; T, mx, ns) = C.S.P.dims; @cuda threads=NL blocks=(grid(mx + 2ns), T) keep_kernel!(C.kept, q, kind); nothing)
"up to `correctors` further directions with the same set-up, each for a longer step than the best so far (lengths a; its change of s in ds, that of x in y1, its aims in `kept`), as long as they lengthen it. Returns the best one's ds and lengths"
function correct!(C::Centre, mu, ds, a)
    for _ in 1:C.correctors
        sum(a) > 1.9 * 0.95 && break; bp, bd = min.(1.0, a .+ C.longer); other = ds === C.d1 ? C.d2 : C.d1; q = numbers(C; mu, d1=ds, bp, bd); b = lengths(direction!(C, other, q, Val(:longer); C.pick.warm)); C.further += 1; sum(b) >= sum(a) + 0.1C.longer || break
        keep!(C, q, Val(:longer)); C.y1 .= C.S.v.f; ds, a = other, b
    end; return ds, a
end
"One step to the centre with the weights g: two directions, the one with the longer steps, then the correctors"
function weighted_step!(C::Centre; hot=10.0, correctors=C.correctors)
    d = distances!(C); prices!(C); q = numbers(C; mu=min(hot, max(1.0, d.off))); a1 = lengths(direction!(C, C.d1, q, Val(:given))); C.y1 .= C.S.v.f; a2 = lengths(direction!(C, C.d2, q, Val(:again)))
    if correctors > 0
        ds, a = sum(a2) > sum(a1) ? (keep!(C, q, Val(:again)); C.y1 .= C.S.v.f; (C.d2, a2)) : (keep!(C, q, Val(:given)); (C.d1, a1)); ds, (ap, ad) = correct!(C, q.mu, ds, a); move!(C, C.y1, ds, q, Val(:kept), ap, ad); return (; q.mu, ap, ad, distances!(C)..., dual=balance!(C))
    end
    ap, ad = sum(a2) > sum(a1) ? (move!(C, C.S.v.f, C.d2, q, Val(:again), a2...); a2) : (move!(C, C.y1, C.d1, q, Val(:given), a1...); a1); return (; q.mu, ap, ad, distances!(C)..., dual=balance!(C))
end
"the prices of the start: 1 / s times the size that the costs ask for"
function first_prices!(C::Centre)
    C.p .= 1 ./ C.s; balance!(C); D = Array(C.S.v.z); bc = Array(C.S.P.V.bc); r = [abs(b) / d for (b, d) in zip(bc, D) if b != 0]; isempty(r) || (C.p .*= max(1.0, sort!(r)[ceil(Int, 0.9length(r))])); return C
end
"on(step, numbers): called after every step. Both return whether they arrived; they go on from the present s, p, so also after a break"
function weighted_centre!(C::Centre; tol=0.3, dual=0.01, most=200, on=(_...) -> nothing, correctors=C.correctors)
    for i in 1:most; r = weighted_step!(C; correctors); fine = r.low > 0 && r.off < 0.01 && r.miss < tol && r.dual < dual; on(r); fine && return true; end; return false
end
function plain_centre!(C::Centre; tol=0.3, dual=0.01, most=600, on=(_...) -> nothing)
    for i in 1:most; r = plain_step!(C); on(r); r.mu == 1 && return weighted_centre!(C; tol, dual, most=most - i, on, correctors=0); end; return false      # the aim is 1
end
function mean_kernel!(out, f, h, G, nx, mx, ns, n); a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); @inbounds a <= size(out, 1) && (out[a, t] += h[a, t] * along(G, f, nx, mx, ns, a, t, after(t, size(f, 2)))^2 / n); return; end
"the leverages of the matrix g^e / u^2 from random solves, into d2; draw(i): random numbers, read as `noise(K, a, t)`"
function leverages!(C::Centre; e, probes, draw)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; view(C.h, 1:mx+2ns, :) .= C.g .^ e ./ C.u .^ 2; C.half = true; matrix!(C); C.d2 .= 0
    for i in 1:probes; q = numbers(C; K=draw(i)); part(() -> answer!(C, q, Val(:noise); tol=C.tol * sqrt(length(C.x)), rel=0.0), C.S, "solves"); @cuda threads=NL blocks=(grid(mx + 2ns), T) mean_kernel!(C.d2, C.S.v.f, C.h, P.G, nx, mx, ns, probes); end; return C.d2
end
"""
The whole search (`volumetric`). pass: how many passes are done (-1: the plain centre is not reached yet; -2: from the start), inside: the weights of pass + 1 are made and s, p on their way. at(pass, inside): called where these change. draw(pass, i): random numbers. passes, probes, geo, e, low: as there.
"""
function volumetric!(C::Centre; pass=-2, inside=false, passes=8, probes=8, geo=3, e=0.0, low=1e-3, most=600, tol=0.3, dual=0.01, draw=(k, i) -> Keys(k, i), on=(_...) -> nothing, at=(_...) -> nothing)
    if pass < 0; pass == -2 && first_prices!(C); at(-1, false); plain_centre!(C; tol, dual, most, on) || error("the plain centre was not reached"); passes > 0 && C.pick.own > 0 && (C.due = true); pass = 0; at(0, false); end
    for i in pass+1:passes
        if !inside; new = leverages!(C; e, probes, draw=j -> draw(i, j)); new .= max.(new, low); i == 1 ? (C.g .= new) : i <= geo ? (C.g .= sqrt.(C.g .* new)) : (C.g .+= (new .- C.g) ./ (i - geo)); C.s .= C.u; at(i - 1, true); end      # the next centre starts at s = u
        inside = false; weighted_centre!(C; tol, dual, most, on) || error("pass $i: no centre after $most steps"); at(i, false)
    end; return C
end

# ---- the choice of blocks
"parts of the grid (per store) and blocks (per store) -> labels: one per pair (block of at least `few` stores, part), one per part for all other stores, one for each of the stores alone; `split_labels` of barrier/src/cg.jl"
function labels(block, base, few, alone)
    size_ = zeros(Int, maximum(block)); for b in block; size_[b] += 1; end; key = [(size_[b] >= few ? b : 0, z) for (b, z) in zip(block, base)]; for (i, q) in enumerate(alone); key[q] = (length(size_) + 1, i); end; u = sort(unique(key)); return [searchsortedfirst(u, q) for q in key]
end
include(joinpath(@__DIR__, "..", "..", "src", "merge.jl"))      # `merge_blocks`: the CPU's
"M <- max(M, -log(1 - F^2 / (d d')) / 2), d = diag F + own + lam: how strongly two stores hang together in a step; F the energies without the stores' own limits"
function couple_kernel!(M, F, own, lam, t)
    i, j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL, Int(blockIdx().y); @inbounds if i <= size(M, 1) && i != j; d(q) = F[q, q] + own[q, t] + lam[q, t]; M[i, j] = max(M[i, j], -log(max(1 - F[i, j]^2 / (d(i) * d(j)), 1e-8)) / 2); end; return
end
"the largest coupling of all pairs of stores over the steps `which` at the weights w (of a search h, of a round w); the factors of the solver are made anew"
coupling(C::Centre, which) = coupling(C.S, C.h, which)
function coupling(S::Solver, w, which)
    P = S.P; (; T, mx, ns) = P.dims; factor_steps!(S, w); M = CUDA.zeros(Float64, ns, ns); F = CuArray{Float64}(undef, ns, ns); who = CuArray(Int32.(1:ns))
    for J in pieces(S, length(which), answer_size(S, ns)); t = which[J]; U = answers!(S, t, ns, (; who, first=CUDA.zeros(Int32, length(t))), nothing); for (s, t_) in enumerate(t); V = view(U, :, :, s); mul!(F, V, V'); @cuda threads=NL blocks=(grid(ns), ns) couple_kernel!(M, F, S.own, S.lam, t_); end; end
    A = Matrix(Symmetric(Array(M))); CUDA.unsafe_free!(M); CUDA.unsafe_free!(F); return A
end
"""
The stores by their share in the slow directions of the solver with the present set-up (`slow_shares` in volumetric.jl): n iterations with a random right side; for every Ritz vector w with a value below `below`, at most `most`, a store's share of sum_t F_qq(t) (w_qt - w_q,t+1)^2.
"""
function slow_shares(C::Centre, K; n=90, below=0.1, most=40)
    S = C.S; Z = []; al, be = Float64[], Float64[]; hold = keeper(S, n); keep = (C.lag, length(C.its), C.gave); C.lag = n + 1
    answer!(C, numbers(C; K), Val(:noise); tol=0.0, rel=0.0, most=n, watch=(y, new, b, a) -> (push!(al, a); push!(be, b); push!(Z, hold(Float32.(y .* (1 / sqrt(new))))))); C.lag = keep[1]; resize!(C.its, keep[2]); C.gave = keep[3]
    q = shares_of(S, Z, al, be; below, most); o = sortperm(q.shares; rev=true); return (; stores=o, shares=q.shares[o], q.seen, q.least)
end
"where n vectors of a solve in single precision are kept: on the card if they take at most half of what is free there, else in main memory (90 vectors, 1 730 nodes, 8 760 steps: 11.6 GB)"
keeper(S::Solver, n) = ((; T, ns) = S.P.dims; CUDA.reclaim(); 4 * n * ns * T < CUDA.free_memory() / 2 ? identity : x -> (y = Array(x); CUDA.unsafe_free!(x); y))
"the shares of the stores in the slow directions, from the vectors Z and the numbers al, be of a solve (`watch` of `descend!`); Z is given back"
function shares_of(S::Solver, Z, al, be; below, most)
    (; T, Th, ns) = S.P.dims; m = length(al); J = zeros(ns); m < 2 && return (; shares=J, seen=0, least=NaN); e = eigen(SymTridiagonal([1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:m], [sqrt(be[i+1]) / al[i] for i in 1:m-1])); seen = min(most, max(1, count(<(below), e.values))); together = Z[1] isa CuArray ? 1 : 8
    for V in chunks(seen, together); W = [CUDA.zeros(Float32, ns, Th) for _ in V]; for i in 1:m; z = Z[i] isa CuArray ? Z[i] : CuArray(Z[i]); for (w, v) in zip(W, V); w .+= Float32((-1)^i * e.vectors[i, v]) .* z; end; z === Z[i] || CUDA.unsafe_free!(z); end; for w in W; part_ = S.P.host.link === nothing ? Array(sum(S.own2 .* Float64.(w .- circshift(w, (0, -1))) .^ 2; dims=2))[:] : (next_level!(S.P, w); agreed(+, S.P, Array(sum(view(S.own2, :, 1:T) .* Float64.(view(w, :, 1:T) .- view(w, :, 2:Th)) .^ 2; dims=2))[:])); J .+= part_ ./ sum(part_) ./ seen; CUDA.unsafe_free!(w); end; end
    foreach(z -> z isa CuArray && CUDA.unsafe_free!(z), Z); CUDA.reclaim(); return (; shares=J, seen, least=e.values[1])
end
"The same for the rounds of a chain: `rounds` of them, the mean of their shares; a solve that begins again counts up to there"
function slow_shares(C::Chain; rounds=4, below=0.1, most=40)
    J = zeros(C.S.P.dims.ns); seen = 0; least = Inf; its = Int[]
    for _ in 1:rounds
        Z = []; al, be = Float64[], Float64[]; on = true; hold = keeper(C.S, 200); round!(C; watch=(y, new, b, a) -> (on &= b != 0 || isempty(al); on && (push!(al, a); push!(be, b); push!(Z, hold(Float32.(y .* (1 / sqrt(new))))))))
        q = shares_of(C.S, Z, al, be; below, most); J .+= q.shares ./ rounds; seen += q.seen; least = min(least, q.least); push!(its, C.solved.its)
    end; o = sortperm(J; rev=true); return (; stores=o, shares=J[o], seen, least, its)
end
function change!(C::Centre, lists, alone=Int[])
    P = C.S.P; old = C.S; block = zeros(Int, P.dims.ns); for (i, l) in enumerate(lists); block[l] .= i; end; C.lists = lists; C.zone = labels(block, C.pick.base, C.pick.few, alone); time = old.time; release!(old); P = Problem(P, lists, C.zone); fits(P, (; needs_centre(P).passing)); C.S = Solver(P); C.S.time = time; return C
end
"the memory of a solver back to the card, but for its problem's"
function release!(S::Solver)
    CUDA.synchronize(); chain(R) = (R.H, R.E, R.F, R.H1, R.E1, R.F1, R.left); for x in (S.pool, S.wm, S.Q, S.own, S.own2, S.lam, S.Z, S.info, S.part, S.mk.bad, S.mk.diag, S.mk.glam, S.mk.stiff, values(S.Y)..., chain(S.blocks)..., chain(S.coarse)...); x isa CuArray && CUDA.unsafe_free!(x); end; CUDA.reclaim(); return
end
"at most 100 steps spread over the year, a stride that meets every hour of the day"
spread_steps(T) = (s = cld(T, 100); while s > 1 && gcd(s, 24) > 1; s += 1; end; collect(1:s:T))
"Blocks by coupling at the weights h, from the `spread_steps`, then labels of their own for the stores of the slow directions (`choose!` in volumetric.jl). K: random numbers"
function choose!(C::Centre; K=Keys(1, 1 << 20 + length(C.chosen)))
    C.due = false; T = C.S.P.dims.T; sec = zeros(4); q = (; stores=Int[], shares=Float64[], seen=0, least=NaN); S = C.S; at_(f) = (CUDA.synchronize(); @elapsed (f(); CUDA.synchronize())); A = zeros(0, 0); lists = C.lists
    part(S, "choices") do
        sec[1] = at_(() -> (A = coupling(C, spread_steps(T)))); sec[2] = @elapsed lists = merge_blocks(A, C.pick.most; least=C.pick.least, C.pick.nodes); sec[3] = at_(() -> change!(C, lists))
        C.pick.own > 0 && (sec[4] = at_(() -> (setup!(C.S, C.h); q = slow_shares(C, K); change!(C, lists, q.stores[1:C.pick.own]))))
    end; push!(C.chosen, (; solves=length(C.its), blocks=length.(lists), lists, q.stores, q.shares, q.seen, q.least, seconds=sec)); return C
end
"GB on the card: the search's own arrays"
sizes(C::Centre) = bytes((C.x, C.s, C.p, C.u, C.g, C.h, C.d1, C.d2, C.y1, C.kept)) / 1e9
