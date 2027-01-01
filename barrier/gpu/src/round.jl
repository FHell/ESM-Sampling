# One Gaussian round on the GPU (`step!`, `draw_cg!`, `take!` of barrier/src; the law and why it is exact stand there). Limits of the state: (row, step), rows the mx of the grid, then per store the lower and the upper limit of its level; the walls of the kinks come
# after them in the arrays of the round (ml rows).
# Kept over the limits: the state u and z, and through the solve the weights w = r^2 / q alone. t = sqrt(w / q) u, the noise and with them the right-hand side are made again wherever they are needed (`side`), always with the same operations, so the solve reads the same numbers every time.
# A refused draw costs no copy: the test reads y = f - x, a second pass writes it.
"a table of values v at the places 0, 1, ...: value at x, linear, held at the ends"
@inline function between(v, x); n = length(v); i = clamp(floor(x), 0.0, n - 2.0); f = clamp(x - i, 0.0, 1.0); k = unsafe_trunc(Int, i); return @inbounds v[k+1] + f * (v[k+2] - v[k+1]); end
@inline from_score(S, z) = exp(between(S.y, (z - S.z0) / S.hz))
@inline to_score(S, t) = between(S.z, (log(t) - S.y0) / S.hy)
@inline logw(k, t) = 2k * t > 40 ? 0.0 : log(-expm1(-2k * t))
"y = v on (lo, hi) with density ~ exp(g y), v uniform"
@inline function trunc_exp(v, g, a, b)
    y = g * (b - a); abs(y) < 1e-8 && return a + v * (b - a); return y > 0 ? b + log(v + (1 - v) * exp(-y)) / g : a + log(v + (1 - v) * exp(y)) / g
end

"""
A chain on the GPU: the solver, the fixed data F of the round, the state (x: coordinates and levels, u: distances, z: scores of the t), and of the running round the weights w with the walls' energies last, their t with the sign of the change (wt; 0: no wall) and the
constants of their rows (wa). quiet: the rounds with a number up to this one keep nothing of the old scores, alpha = 0; F.alpha then alpha, `keeping` (`schedule!`). (seed, round) is the key of the random numbers. last: the test of the last round by its parts, `gauss.jl`; solved: how its solve ended. solves: further starts, repair steps after the first and solves that did not finish, in all rounds; the last also by reason.
"""
mutable struct Chain{S,N}
    S::S; F::N; seed::UInt64; round::Int
    x::CuMatrix{Float64}; u::CuMatrix{Float64}; z::CuMatrix{Float64}
    w::CuMatrix{Float64}; wt::CuMatrix{Float64}; wa::CuMatrix{Float64}; count::CuVector{Int32}; part::CuMatrix{Float64}; host::Matrix{Float64}
    keeping::Float64; quiet::Int; last::NamedTuple; solved::NamedTuple; done::Int; accepted::Int; outside::Int; kept::Int; solves::Dict{Symbol,Int}
end
"those of the stretch of a split year, from the limits of the whole year"
limits_part(K::Link, dims, stores, v) = ((; mx, ns, Ta) = dims; J = columns(K); X = zeros(mx + 2ns, length(J)); y = reshape(view(v, mx*Ta+1:length(v)), 2, Ta, ns); for (s, t) in enumerate(J); @views X[1:mx, s] .= v[mx*(t-1)+1:mx*t]; for q in 1:ns; X[mx+q, s] = y[1, t, stores[q]]; X[mx+ns+q, s] = y[2, t, stores[q]]; end; end; X)
"limits in the CPU's order (step by step, then the levels' two, store by store) as (row, step), and back"
limits_here(P::Problem, v) = ((; T, mx, ns) = P.dims; P.host.link === nothing || return limits_part(P.host.link, P.dims, P.host.stores, v); y = reshape(v[mx*T+1:end], 2, T, ns); o = P.host.stores; [reshape(v[1:mx*T], mx, T); permutedims(y[1, :, o]); permutedims(y[2, :, o])])
function limits_back(P::Problem, X); (; mx, ns) = P.dims; T = P.dims.Ta; Y = whole(P, X); Y === nothing && return nothing; o = P.host.back; y = zeros(2, T, ns); y[1, :, :] .= permutedims(Y[mx+1:mx+ns, :][o, :]); y[2, :, :] .= permutedims(Y[mx+ns+1:mx+2ns, :][o, :]); return [vec(Y[1:mx, :]); vec(y)]; end
"d: what scripts/rounds.jl writes; x, z: a state in the CPU's order; u: its distances, nothing: made from x. round: rounds done; quiet: `Chain`; arrays: x, u, z, w and the distances at 0 where they stand already (capacity.jl); x nothing: they are left as they are"
function Chain(S::Solver, d; x, z, u=nothing, seed, round=0, quiet=0, arrays=(;))
    P = S.P; (; T, Th, Ta, nx, mx, ns, ml) = P.dims; P.host.link === nothing || d.thin === nothing || error("thin: not with a split year"); o = P.host.stores; a0 = limits_here(P, d.a0); lo, up = a0[mx+1:mx+ns, 1], a0[mx+ns+1:mx+2ns, 1]; a0[mx+1:mx+ns, :] == repeat(lo, 1, T) && a0[mx+ns+1:mx+2ns, :] == repeat(up, 1, T) || error("the limits of a level change over the year")
    tab(q) = (; q.z0, q.hz, y=CuArray(q.y), q.y0, q.hy, z=CuArray(q.z)); st = tab(d.scores); rooms = haskey(arrays, :a0) ? arrays.a0 : (; a0=CuArray(a0[1:mx, :]), lo=CuArray(lo), up=CuArray(up)); F = (; rooms..., d.alpha, d.kap, d.k, d.kw, tab=st, tabw=d.scoresw === nothing ? st : tab(d.scoresw), kink=CuArray(d.kink[o]), inflow=CuArray(d.inflow[o]), slope=CuArray(d.slope[o]), walls=d.wall,
        thin=d.thin === nothing ? nothing : thin_tables(d, T)); z_(n...) = CUDA.zeros(Float64, n...); at(k, n...) = haskey(arrays, k) ? arrays[k] : z_(n...)
    C = Chain(S, F, UInt64(seed), round, at(:x, nx + ns, Th), at(:u, mx + 2ns, T), at(:z, mx + 2ns, T), at(:w, ml, T), z_(ns, T), z_(ns, T), CUDA.zeros(Int32, ns), z_(8, T), zeros(8, Ta), d.alpha, quiet, (;), (;), 0, 0, 0, 0, Dict(:again => 0, :more => 0, :unfinished => 0)); x === nothing || put_state!(C; x, z, u); return C
end
"GB on the card that a chain takes beside its solver; passing: one array of the limits on its way there"
function needs_chain(P::Problem); (; T, nx, mx, ns, ml) = P.dims; g(n) = 8n * T / 1e9; m = mx + 2ns; return (; state=g(nx + ns + 2m), weights_of_the_round=g(ml + 2ns), distances_at_0=g(mx), passing=g(m)); end
function put_state!(C::Chain; x, z, u=nothing)
    P = C.S.P; C.x .= CuArray(to_here(P, x)); C.z .= CuArray(limits_here(P, z)); u === nothing ? (C.u .= 0) : (C.u .= CuArray(limits_here(P, u))); return C
end
"""
alpha and kap = (1 + alpha) / (1 - alpha) of the running round, from its number alone, never from the state: alpha = 0 up to round number `quiet`. The two stand in F (scores, noise and right side, test) and, as kap and c = 1 + 1 / kap, in the options of the solver's problem (the solve); every array on the card is free of them
(tables of the scores: k; `ref`: a fixed start of the solve). A chain that never has alpha = 0 keeps the numbers of its fixed data to the bit.
"""
function schedule!(C::Chain)
    C.quiet > 0 || return C; alpha = C.round <= C.quiet ? 0.0 : C.keeping; alpha == C.F.alpha && return C; kap = (1 + alpha) / (1 - alpha); C.F = merge(C.F, (; alpha, kap)); P = C.S.P; C.S.P = Problem(P.dims, P.S, P.M, P.N, P.E, P.C, P.G, P.V, P.host, merge(P.opts, (; kap, c=1 + 1 / kap))); return C
end
"the state in the CPU's order"
state(C::Chain) = (P = C.S.P; (; x=to_cpu(P, C.x), u=limits_back(P, C.u), z=limits_back(P, C.z), C.round, C.seed))

# ---- the parts. The products with the limits as the CPU makes them, to the bit (`dot_on`)
"u <- A x + a0; at b = 0 a distance can be as small as the round-off: then the value of the updates stays. part: smallest distance, how many kept"
function refresh_kernel!(part, u, x, F, G, nx, mx, ns, ::Val{two}) where two
    l = Int(threadIdx().x); t = Int(blockIdx().x); T = size(x, 2); t2 = after(t, T); buf = shared(NL, 0); low = Inf; n = 0.0
    @inbounds begin
        @mine a mx + 2ns NL begin; k = (a - mx - 1) ÷ ns; q = a - mx - k * ns; s = a <= mx ? plain(G.rows, a, x, t, t2, nx + ns, ns, F.a0[a, t]) : k == 0 ? F.lo[q] + x[nx+q, t] : F.up[q] - x[nx+q, t]; old = u[a, t]; s <= 0 && 0 < old < 1e-7 && (s = old; n += 1); two && old > 0 && abs(s - old) <= 16eps() * size_of(G, a, k, q, x, F, t, t2, nx, mx, ns) && (s = old); u[a, t] = s; low = min(low, s); end
        low = -lane_max(-low, buf); n = lane_sum(n, buf); l == 1 && (part[1, t] = low; part[2, t] = n)
    end
    return
end
"the sum of the sizes of the terms of A x + a0: times eps what round-off can make of it"
@inline function size_of(G, a, k, q, x, F, t, t2, nx, mx, ns)
    @inbounds begin; a <= mx || return abs(k == 0 ? F.lo[q] : F.up[q]) + abs(x[nx+q, t]); s = abs(F.a0[a, t]); for p in G.rows.p[a]:G.rows.p[a+1]-1; i = Int(G.rows.i[p]); s += abs(G.rows.v[p] * (i <= nx + ns ? x[i, t] : x[i-ns, t2])); end; end; return s
end
"heat bath of pi along the shift of a store's whole level path; one block per store"
function shift_kernel!(x, u, slope, K, nx, mx, ns)
    q = Int(blockIdx().x); buf = shared(NL, 0); T = size(x, 2); up = dn = 0.0
    @inbounds begin
        @mine t T NL (up = max(up, 1 / u[mx+q, t]); dn = max(dn, 1 / u[mx+ns+q, t])); lo = -1 / lane_max(up, buf); hi = 1 / lane_max(dn, buf); h = lo; n = 0
        while !(lo < h < hi); n += 1; n > 100 && (h = 0.0; break); h = trunc_exp(shift_number(K, q, n), -slope[q], lo, hi); end
        @mine t T NL (x[nx+q, t] += h; u[mx+q, t] += h; u[mx+ns+q, t] -= h)
    end
    return
end
"new scores and with them the weights w = q (t / u)^2"
function scores_kernel!(w, z, u, F, K, mx)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y)
    @inbounds if a <= size(z, 1); s = sqrt(1 - F.alpha^2) * score(K, a, t) - F.alpha * z[a, t]; z[a, t] = s; w[a, t] = a <= mx ? F.k * (from_score(F.tab, s) / u[a, t])^2 : F.kw * (from_score(F.tabw, s) / u[a, t])^2; end; return
end
"walls: |d| - s = -log(U) / kink, d the change of the level - inflow"
function walls_kernel!(w, wt, wa, x, F, K, nx, m)
    q = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); q <= size(wt, 1) || return
    @inbounds begin
        e = wn = c = 0.0; if F.walls && F.kink[q] != 0
            d = x[nx+q, after(t, size(x, 2))] - x[nx+q, t] - F.inflow[q]; r = wall_exp(K, q, t) / F.kink[q]; if 0 < r < abs(d); h = from_score(F.tab, wall_normal(K, q, t)); e = F.k * (h / r)^2; wn = copysign(h, d); c = -F.inflow[q] - copysign(1.0, d) * (abs(d) - r); end
        end; w[m+q, t] = e; wt[q, t] = wn; wa[q, t] = c
    end
    return
end
"b = 2 sqrt(q) + 2 s / kap with the noise s = sqrt(q) t + sqrt(kap) n; at a wall times its sign. b holds u, wt, the constants and the random numbers K"
@inline function side(b::NamedTuple, w, a, t)
    @inbounds if a <= b.m; q = a <= b.mx ? b.k : b.kw; y = sqrt(w[a, t] / q) * b.u[a, t]; g = 1.0; else; q = b.k; y = b.wt[a-b.m, t]; g = copysign(1.0, y); y = abs(y); end
    return g * (2sqrt(q) + 2 * (sqrt(q) * y + sqrt(b.kap) * noise(b.K, a, t)) / b.kap)
end
@inline far_off(a0::NamedTuple, a, t) = @inbounds a <= a0.mx ? a0.a0[a, t] : a <= a0.mx + a0.ns ? a0.lo[a-a0.mx] : a <= a0.mx + 2a0.ns ? a0.up[a-a0.mx-a0.ns] : a0.wa[a-a0.mx-2a0.ns, t]
"the constants of the limits of the running round"
far(C::Chain) = ((; mx, ns) = C.S.P.dims; (; C.F.a0, C.F.lo, C.F.up, C.wa, mx, ns))
"what set-up and solve read of the round"
inputs(C::Chain, K) = ((; mx, ns) = C.S.P.dims; (; C.w, b=(; C.u, C.wt, mx, m=mx + 2ns, C.F.k, C.F.kw, C.F.kap, K), a0=far(C)))
"""
The test, step by step, with y - x = f - 2x. part: smallest distance (or t of a wall) at y, log of w(y) / w(x), sum (u(y) - u(x)) e - 2 beta c.(y - x), distances not above 0, walls, walls crossed, change by the kinks where there are no walls, distances not above 0 of level limits without a variable.
e: the limits' forces at f, `force_of`: made from f here, whatever the solve carried.
"""
function test_kernel!(part, f, x, w, b, a0, F, G, bc, nx, mx, ns)
    l = Int(threadIdx().x); t = Int(blockIdx().x); T = size(x, 2); t2 = after(t, T); buf = shared(NL, 0); low = Inf; lw = fx = no = nw = hit = kk = un = 0.0; c = 1 + 1 / F.kap; n = nx + ns; m = mx + 2ns; D(i, t) = way_of(f, x, i, t)
    @inbounds begin
        @mine a m NL begin
            y, d = moved(f, x, b.u, a0, G, nx, ns, mx, a, t, t2); low = min(low, y); e = w[a, t]; y <= 0 && (no += 1; e == 0 && (un += 1));
            if e != 0; q = a <= mx ? F.k : F.kw; r = sqrt(e / q); fx += d * force_of(f, w, b, a0, G, c, nx, ns, mx, a, t, t2)[2]; y > 0 && (lw += logw(q, r * y) - logw(q, r * b.u[a, t])); end
        end
        @mine q ns NL begin
            h = b.wt[q, t]
            if h != 0; nw += 1; e = w[m+q, t]; d = D(nx + q, t2) - D(nx + q, t); fx += d * force_of(f, w, b, a0, G, c, nx, ns, mx, m + q, t, t2)[2]; h_ = abs(h); y = h_ + sqrt(e / F.k) * copysign(1.0, h) * d; low = min(low, y); y > 0 ? (lw += logw(F.k, y) - logw(F.k, h_)) : (hit += 1)
            elseif !F.walls && F.kink[q] != 0; d = x[nx+q, t2] - x[nx+q, t] - F.inflow[q]; kk += F.kink[q] * (abs(d + D(nx + q, t2) - D(nx + q, t)) - abs(d)); end
        end
        @mine i n NL (fx -= 2bc[i, t] * D(i, t)); low = -lane_max(-low, buf); lw = lane_sum(lw, buf); fx = lane_sum(fx, buf); no = lane_sum(no, buf); nw = lane_sum(nw, buf); hit = lane_sum(hit, buf); kk = lane_sum(kk, buf); un = lane_sum(un, buf)
        l == 1 && (part[1, t] = low; part[2, t] = lw; part[3, t] = fx; part[4, t] = no; part[5, t] = nw; part[6, t] = hit; part[7, t] = kk; part[8, t] = un)
    end
    return
end
"y becomes the state: distances and scores first, then x <- x + (f - 2x); th: only so far on the way there, < 0: the whole"
function take_kernel!(u, z, w, f, x, a0, F, G, nx, mx, ns, th)
    a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; t = Int(blockIdx().y); a <= size(u, 1) || return; t2 = after(t, size(x, 2))
    @inbounds begin
        y, d = moved(f, x, u, a0, G, nx, ns, mx, a, t, t2); th < 0 || (y = u[a, t] + th * d); u[a, t] = y; e = w[a, t]; e == 0 || (z[a, t] = to_score(a <= mx ? F.tab : F.tabw, sqrt(e / (a <= mx ? F.k : F.kw)) * y))
    end
    return
end
function move_kernel!(x, f, th); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; @inbounds i <= length(x) && (d = way_of(f, x, i, 1); x[i] += th < 0 ? d : th * d); return; end

# ---- the round
steps_parts!(C::Chain) = steps_on_host!(C.S.P, C.host, C.part)           # sums over the steps on the CPU: always the same order
function refresh!(C::Chain)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; next_level!(P, C.x, nx); @cuda threads=NL blocks=T shmem=8NL refresh_kernel!(C.part, C.u, C.x, C.F, P.G, nx, mx, ns, Val(P.opts.two)); h = steps_parts!(C); C.kept += Int(sum(@view h[2, :])); low = minimum(@view h[1, :]); low > 0 || error("a distance is not positive after recomputation: $low"); return C
end
shift!(C::Chain, K) = ((; nx, mx, ns) = C.S.P.dims; C.S.P.host.link === nothing || return shift_split!(C, K); @cuda threads=NL blocks=ns shmem=8NL shift_kernel!(C.x, C.u, C.F.slope, K, nx, mx, ns); C)
"the same for a split year: a store's least room to both sides over the stretch, over all cards, then the draw, the same on every card"
function shift_split!(C::Chain, K)
    P = C.S.P; (; nx, mx, ns) = P.dims; room = CUDA.zeros(Float64, 2, ns); @cuda threads=NL blocks=ns shmem=8NL least_room!(room, C.u, mx, ns); room = CuArray(agreed(max, P, Array(room))); @cuda threads=NL blocks=ns shift_by!(C.x, C.u, room, C.F.slope, K, nx, mx, ns); next_level!(P, C.x, nx); return C
end
"per store the largest 1 / u of its lower and of its upper limit over the steps that are here"
function least_room!(room, u, mx, ns)
    q = Int(blockIdx().x); buf = shared(NL, 0); up = dn = 0.0; @inbounds begin; @mine t size(u, 2) NL (up = max(up, 1 / u[mx+q, t]); dn = max(dn, 1 / u[mx+ns+q, t])); up = lane_max(up, buf); dn = lane_max(dn, buf); if threadIdx().x == 1; room[1, q] = up; room[2, q] = dn; end; end; return
end
"the second half of `shift_kernel!`"
function shift_by!(x, u, room, slope, K, nx, mx, ns)
    q = Int(blockIdx().x)
    @inbounds begin
        lo = -1 / room[1, q]; hi = 1 / room[2, q]; h = lo; n = 0; while !(lo < h < hi); n += 1; n > 100 && (h = 0.0; break); h = trunc_exp(shift_number(K, q, n), -slope[q], lo, hi); end
        @mine t size(u, 2) NL (x[nx+q, t] += h; u[mx+q, t] += h; u[mx+ns+q, t] -= h)
    end
    return
end
"rho of the limits and walls, as weights; level limits that others imply get 0"
function auxiliaries!(C::Chain, K)
    (; T, nx, mx, ns) = C.S.P.dims; m = mx + 2ns; @cuda threads=NL blocks=(grid(m), T) scores_kernel!(C.w, C.z, C.u, C.F, K, mx); @cuda threads=NL blocks=(grid(ns), T) walls_kernel!(C.w, C.wt, C.wa, C.x, C.F, K, nx, m); C.F.thin === nothing || thin!(C, K); return C
end
"the rule for all stores; work: in the memory that is free between the parts"
function thin!(C::Chain, K)
    (; T, mx, ns) = C.S.P.dims; n = 4 * (T + 1) * ns; A = C.S.pool; length(A) >= n + T * ns || (A = CUDA.zeros(Float64, n + T * ns)); at(F, o, d...) = unsafe_wrap(CuArray, reinterpret(CuPtr{F}, pointer(A) + 8o), d)
    @cuda threads=TL blocks=ns shmem=8 * (cld(T, 32) + 2TL) thin_kernel!(C.w, C.count, at(Float64, 0, 4, T + 1, ns), at(Int32, n, 2, T, ns), C.F.a0, C.F.thin, K, mx); CUDA.synchronize(); return C
end
"The test of y = f - x, f = S.v.f. fine: the solve left numbers"
function test!(C::Chain, K, fine=true)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; q = inputs(C, K); next_answer!(C.S); @cuda threads=NL blocks=T shmem=8NL test_kernel!(C.part, answer(C.S), C.x, q.w, q.b, q.a0, C.F, P.G, P.V.bc, nx, mx, ns); h = steps_parts!(C); s(i) = sum(@view h[i, :]); low = minimum(@view h[1, :]); fix = s(3) / 2; hit = Int(s(6))
    lw = s(2); kink = s(7); C.last = (; ok=fine && low > 0 && -test_exp(K) < lw + kink + fix, outside=Int(s(4)) + hit, unseen=Int(s(8)), walls=Int(s(5)), hit, logw=lw, kink, fix, low); return C.last.ok
end
function take!(C::Chain; th=-1.0)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; f = answer(C.S); @cuda threads=NL blocks=(grid(mx + 2ns), T) take_kernel!(C.u, C.z, C.w, f, C.x, far(C), C.F, P.G, nx, mx, ns, th); @cuda threads=NL blocks=grid(length(C.x)) move_kernel!(C.x, f, th); return C
end
"part: the largest share of its distance that a limit loses on the way f - 2x (0: none)"
function lost_kernel!(part, f, x, u, a0, G, nx, mx, ns)
    l = Int(threadIdx().x); t = Int(blockIdx().x); t2 = after(t, size(x, 2)); buf = shared(NL, 0); m = 0.0
    @inbounds begin
        @mine a mx + 2ns NL begin
            d = moved(f, x, u, a0, G, nx, ns, mx, a, t, t2)[2]; m = max(m, -d / u[a, t])
        end; m = lane_max(m, buf); l == 1 && (part[1, t] = m)
    end; return
end
"after a refused round: the same way, but only so far that every limit keeps a tenth of its distance, the scores along with it (theory/27 §27.15). No exact round: only for rounds that are thrown away, well before those that count. Returns the share of the way, 0 where it is not a number and nothing moves"
function shorten!(C::Chain)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; f = C.S.v.f; @cuda threads=NL blocks=T shmem=8NL lost_kernel!(C.part, answer(C.S), C.x, C.u, far(C), P.G, nx, mx, ns); h = steps_parts!(C); m = maximum(@view h[1, :]); isfinite(m) || return 0.0; th = min(1.0, 0.9 / m); P.opts.two && (take!(C; th); return th); th < 1 && (f .= 2 .* C.x .+ th .* (f .- 2 .* C.x)); take!(C); return th
end
tally!(n, q) = (n[:again] += q.again; n[:more] += q.more; q.why === :none || (n[:unfinished] += 1; n[q.why] = get(n, q.why, 0) + 1); n)
"""
One round: refresh, shifts, auxiliaries, set-up, solve, test, move. given: random numbers in place of the chain's own (`Given`). Seconds by part in S.time. A solve that did not finish is tested as it is (the law holds for every f that is a function of rho and
the noise) and counted in `solves`; one that left no numbers is refused. between(K): called after the test, before the move. shorten: a refused round goes a part of its way (`shorten!`; it stays refused in all counts, C.last.part tells the share). Returns whether y was taken.
"""
function round!(C::Chain; given=nothing, watch=nothing, between=nothing, shorten=false)
    S = C.S; C.round += 1; schedule!(C); K = given === nothing ? Keys(C.seed, C.round, S.P.dims.from) : given; q = inputs(C, K)
    part(() -> refresh!(C), S, "distances"); part(() -> shift!(C, K), S, "shifts"); part(() -> auxiliaries!(C, K), S, "variables"); part(() -> setup!(S, C.w), S, "set-up"); C.solved = part(() -> solve!(S, q; watch), S, "solve"); tally!(C.solves, C.solved)
    ok = part(() -> test!(C, K, C.solved.why !== :number), S, "test"); between === nothing || part(() -> between(K), S, "prices"); ok && part(() -> take!(C), S, "move"); !ok && shorten && C.solved.why !== :number && (C.last = (; C.last..., part=part(() -> shorten!(C), S, "move"))); C.done += 1; C.accepted += ok; C.outside += !(C.last.low > 0); return ok
end
