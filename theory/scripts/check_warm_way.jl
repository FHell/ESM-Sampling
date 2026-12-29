# 27 §27.13: a shorter way to the new centre. Today every capacity step starts from the last centre, whose distances are about a thousand times smaller than the way the capacities go. Here a second, warmer centre is
# kept (all products distance x price = M in place of 1): at the new capacities first its own successor (few steps, as the way is not long against its distances), then cooled down to 1 (aim by Mehrotra, as `plain_centre`).
# Along a stretch of a record of capacity_steps.jl; steps (one matrix, two solves) and iterations per way, and how far the prices' sums are from those of today's way.
# few: the share of the limits that may not hold up a step: its length is set by the next one, and they stop at 0.05 of their distance or price (0: today's rule, the first limit in the way sets the length for all; -1: `curve`, -2: `curve` with two solves per step).
# skip: ways to the capacities so many steps of the record further on.
# near, state: a problem in finer steps, without a record of its own: from the capacities `near` (near_optimal.jl) and a state there (stage_c.jl) steps of random signs, each as long as the record's for that kind in units of w; start: the same from a record of capacity_steps.jl at its first step (its state, blocks, w).
# cor: centrality correctors per step of the cooling. keep (review 21, P1): of the preconditioner only the factors of the steps are new in every step, block energies, block chains and coarse chain in every keep-th or after a solve of more than `above` iterations.
#   julia --project=. -t 4 theory/scripts/check_warm_way.jl DATA.jls RECORD.jls [factor=1] [first=701] [ways=4] [skip=1] [warm=30,300, or no] [stop=0.1] [acc=5e-2] [loose=1.0] [cor=0] [keep=1] [above=40] [few=0,1e-4] [old=400] [tries=5e-2,1e-3] [enter=1e-2] (e0.05 or v0.3 in either: the solves by `solve_even` with share 0.05 or -0.3; v0.3/0.1: -0.1 at the end) [row=5e-2,v0.3 early=0.02: several ways in a row, see there] [sums=1: how far the price sums are from the last ones after each step of tries]       40 nodes daily: about 1 minute
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra; const BR = Barrier; BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "curve.jl"))      # `curve`
share_of(z) = (y = split(z[2:end], "/"); z[1] == 'e' ? parse.(Float64, y) : z[1] == 'v' ? -parse.(Float64, y) : [0.0])      # share[/tail]
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); a = filter(z -> !occursin("=", z), ARGS); num(k, v) = parse(Float64, get(o, k, v)); int(k, v) = parse(Int, get(o, k, v))
d = deserialize(a[1]); d = merge(d, (; beta=num("factor", "1") .* d.beta)); q = deserialize(a[2]); fine = haskey(o, "near") || haskey(o, "start"); S = haskey(o, "start") ? deserialize(o["start"]) : nothing; c0 = S !== nothing ? max.(S.state.kap, 2e-3) : fine ? BR.inside(deserialize(o["near"]).c, [Float64(z.lo) for z in BR.free_caps(d)], [Float64(z.hi) for z in BR.free_caps(d)]) : max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl
x0 = (z = S !== nothing ? S.state.x : fine ? deserialize(o["state"]).x : q.state.x; y = similar(z); y[pl0.S.perm] .= z; y); stop = num("stop", "0.1"); L = BR.LongSteps(F, c0, x0; merge(q.set, (; stop, acc=num("acc", "5e-2")))..., w=fine ? median(q.law.w .* [z.cost for z in q.caps]) ./ [z.cost for z in F.caps] : q.law.w, region=S !== nothing ? S.blocks : fine ? deserialize(o["state"]).gauss.cg.chosen.blocks : q.blocks); fine || BR.restore!(L, q.state); S === nothing || BR.restore!(L, S.state)
Q0 = q
if fine      # a way of its own through the capacities
    of_step(j) = BR.place(q.law.w, q.kap[:, j]) ./ q.law.w; far = mean(abs.(of_step(j + 1) .- of_step(j)) for j in 701:20:size(q.kap, 2)-1); by = Dict(k => sqrt(mean(abs2, far[[i for i in eachindex(q.caps) if q.caps[i].carrier == k]])) for k in unique(z.carrier for z in q.caps)); K = copy(L.kap); y = BR.place(L.w, L.kap)
    for j in 1:int("ways", "4")+length(split(get(o, "enter", ""), ",")); y .+= L.w .* [by[z.carrier] for z in F.caps] .* BR.randn(BR.keyed(1, j, 1 << 26, 1), length(y)); global K = hcat(K, clamp.(BR.capacity(L.w, y), L.lo, L.hi)); end; global q = (; kap=K); println("steps in units of w: ", by); flush(stdout)
end
const V = L.V; const pl = L.G.C.pl; m = length(L.u); dual = min(0.01, stop)
const KEEP, ABOVE, AGE, FULL, ALL = int("keep", "1"), int("above", "40"), Ref(0), Ref(0), Ref(0)
"`setup!` of cg.jl, its first part only: matrices and factors of the steps; blocks and coarse space stay as they are"
function steps_only!(K, C)
    L = C.loc; lp = K.lp; T = lp.T; st = lp.step; nt = min(C.ntask, T); n1 = zeros(Int, T)
    BR.run_free(nt, T) do t, z; D = L.steps[t]; B = L.pool[z]; D.Mx = B.Mx; BR.assemble!(D); D.lost = BR.factor_rows!(st.S, D.Mx, D.Lx, D.dropped, 1:lp.nx, B.rows[1])
        isempty(K.tiny) || (BR.short(K, D) && (n1[t] = 1; K.tiny[t] = BR.cap_step!(K, C, D, t, B.rows[1], K.twice[z])); return); small = BR.lowest_pivot(st.S, D); small < 1e-9 && (D.lost = BR.factor_twice!(st, D.r, D.q, D.Lx, D.dropped, K.twice[z]...)); end
    return sum(D.lost for D in L.steps)
end
if KEEP > 1; @eval BR function matrix!(V::Centring, h)
    C = V.C; V.h .= h; C.r .= sqrt.(C.q .* h); V.range = extrema(h); V.matrices += 1; Main.ALL[] += 1; full = Main.AGE[] % Main.KEEP == 0 || !isempty(V.its) && V.its[end] > Main.ABOVE
    if full; Main.AGE[] = 1; Main.FULL[] += 1; V.lost += setup!(V.K, C, zeros(0, 0)); else Main.AGE[] += 1; V.lost += Main.steps_only!(V.K, C); end
end; end
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); sums(p, c) = (lam = zeros(m); lam[pl.lperm] .= p; BR.price_sums(L.F, lam, c; L.big, L.small)[1])
const CLIP = Ref(0.0)      # `few`
"the largest value but for that share"
most_(z) = (j = floor(Int, CLIP[] * length(z)); j == 0 ? maximum(z) : partialsort!(z, j + 1; rev=true))
"the longest step for all limits but a share of them; then s or p after it, the few held back"
long(v, dv, f) = min(1.0, f / max(1e-9, most_(-dv ./ v)))
move!(v, dv, h) = (v .= max.(0.05 .* v, v .+ h .* dv); v)
"`weighted_centre` with this length"
function straight(V, g, x, s, p; tol, dual, most=60, hot=10.0)
    nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, D, e_ = zeros(m), zeros(m), zeros(n), zeros(n), zeros(n); B1 = BR.absolute(V.B); u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); u_!()
    left!() = (BR.columns!(e_, V.B, p, nt); BR.columns!(D, B1, p, nt); maximum(j -> abs(pl.bc[j] - e_[j]) / (abs(pl.bc[j]) + D[j]), 1:n))
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h); mu = min(hot, max(1.0, most_(abs.(rp ./ s)))); tc = mu .* g .- s .* p
        function direction(tc); e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); ds = zeros(m); BR.rows!(ds, V.B, y, nt); ds .+= rp; BR.watch_iterations!(V); return y, ds, (tc .- p .* ds) ./ s; end
        d = direction(tc); ap, ad = long(s, d[2], 0.95), long(p, d[3], 0.95); m1 = mu .* max.(g, 0.1)
        d1 = direction(tc .- clamp.((s .+ d[2]) .* (p .+ d[3]) .- mu .* g, -0.9 .* m1, 3 .* m1)); bp, bd = long(s, d1[2], 0.95), long(p, d1[3], 0.95); bp + bd > ap + ad && ((d, ap, ad) = (d1, bp, bd))
        x .+= ap .* d[1]; move!(s, d[2], ap); move!(p, d[3], ad); u_!(); r = left!(); get(o, "show", "0") == "1" && @printf("      %2d  aim %6.2f, lengths %.2f %.2f, outside %d, balance %.1e\n", step, mu, ap, ad, count(<=(0), u), r); flush(stdout)
        all(a -> u[a] > 0 && abs(u[a] / s[a] - 1) < 0.01 && abs(s[a] * p[a] - g[a]) < tol * max(g[a], 0.1), 1:m) && r < dual && return (; x, u, p, steps=step, ok=true)
    end
    return (; x, u, p, steps=most, ok=false)
end
"from products s p well above 1 down to 1: `plain_centre` from given prices, the constants possibly violated"
function cool(V, x, s, p; tol, dual, most=200, cor=int("cor", "0"))
    nt = V.n; m, n = length(s), length(x); x, s, p = copy(x), copy(s), copy(p); u, e, dx, e_ = zeros(m), zeros(m), zeros(n), zeros(n); u_!() = (BR.rows!(u, V.B, x, nt); u .+= pl.a0); u_!()
    for step in 1:most
        BR.columns!(e_, V.B, p, nt); rd = pl.bc .- e_; rp = u .- s; h = p ./ s; BR.matrix!(V, h); now = dot(s, p) / m
        function direction(tc); e .= tc ./ s .- h .* rp; BR.columns!(dx, V.B, e, nt); y = BR.solve(V, dx .- rd); ds = zeros(m); BR.rows!(ds, V.B, y, nt); ds .+= rp; BR.watch_iterations!(V); return y, ds, (tc .- p .* ds) ./ s; end
        d = direction(.-s .* p); aim = BR.mean_product(s, d[2], long(s, d[2], 1.0), p, d[3], long(p, d[3], 1.0)); mu = max(1.0, clamp((aim / now)^3, 1e-3, 1.0) * now)
        tc = mu .- s .* p .- clamp.(d[2] .* d[3], -10mu, 10mu); d = direction(tc); ap, ad = long(s, d[2], 0.95), long(p, d[3], 0.95)
        for _ in 1:cor      # centrality correctors (Gondzio): the products that a longer step would leave too small or too large are aimed at
            ap + ad > 1.8 && break; bp, bd = min(1, ap + 0.3), min(1, ad + 0.3); z = (s .+ bp .* d[2]) .* (p .+ bd .* d[3]); tn = tc .+ max.(clamp.(z, 0.1mu, 10mu) .- z, -10mu); dn = direction(tn); cp, cd = long(s, dn[2], 0.95), long(p, dn[3], 0.95)
            cp + cd > ap + ad + 0.03 || break; tc, d, ap, ad = tn, dn, cp, cd
        end
        x .+= ap .* d[1]; move!(s, d[2], ap); move!(p, d[3], ad); u_!()
        get(o, "show", "0") == "1" && @printf("      %2d  products %9.2f, aim %8.2f, lengths %.2f %.2f\n", step, now, mu, ap, ad); flush(stdout)
        mu == 1 || continue; y = straight(V, ones(m), x, s, p; tol, dual, most=most - step); return (; y.x, y.u, y.p, steps=step + y.steps, y.ok)
    end
    error("not cooled")
end
n0 = fine ? 1 : int("first", "701"); warm = get(o, "warm", "30,300") == "no" ? Float64[] : parse.(Float64, split(get(o, "warm", "30,300"), ",")); loose = num("loose", "1.0")
c = q.kap[:, n0]; t = @elapsed j = BR.jump!(L, c); println(round(t), " s"); @printf("%d limits, start: %d steps\n", m, j.steps); flush(stdout); H = Dict{Float64,Any}()
for M in warm; empty!(V.its); local y = BR.weighted_centre(V, fill(M, m), L.x, L.u, L.p; tol=0.1, dual=0.05, most=200); H[M] = y; @printf("centre at %g: %d steps, %s\n", M, y.steps, y.ok ? "there" : "not there"); end
few = parse.(Float64, split(get(o, "few", "0"), ",")); tot = Dict((M, f) => NTuple{3,Int}[] for M in [0.0; warm], f in few)
# old=N: today's way with a limit of N steps in place of 80 and never halved; `curve` is run before it, and takes over if it does not arrive
function today!(c)
    "old" in keys(o) || return BR.jump!(L, c)
    empty!(V.its); at!(c); jumps = abs.(BR.rows!(zeros(m), V.B, L.x, V.n) .+ pl.a0 .- L.u) ./ L.u; println("   constants changed by more than 1, 10, 100 distances: ", [count(>(b), jumps) for b in (1, 10, 100)]); w = @elapsed z = curve(V, ones(m), L.x, L.u, L.p; tol=stop, dual, show=true); @printf("   curve first: %d steps, %d iterations, %.1f s, %s\n", z.steps, sum(V.its), w, z.ok ? "there" : "NOT THERE"); flush(stdout); empty!(V.its)
    y = BR.weighted_centre(V, ones(m), L.x, L.u, L.p; tol=L.stop, dual=min(0.01, L.stop), most=int("old", "400")); y.ok || println("   today's way: not there after $(y.steps) steps"); k_ = y.ok ? y : z; k_.ok || error("neither way arrived")
    L.x, L.u, L.p, L.kap = k_.x, k_.u, k_.p, copy(c); flush(stdout); return (; y.steps, its=sum(V.its), halved=0)
end
WIDE = (D1 = isempty(Q0.law.direction) ? Float64.(Q0.widths[end][2]) : deserialize(Q0.law.direction).D; z = D1 ./ Q0.law.w; med = Dict(k => median(z[[i for i in eachindex(Q0.caps) if Q0.caps[i].carrier == k]]) for k in unique(z.carrier for z in Q0.caps)); L.r .* L.w .* [med[z.carrier] for z in F.caps])      # r x widths, those of the record by kind in units of w
if haskey(o, "tries")      # only the first way, by `curve` with each accuracy of the solves
    c1 = q.kap[:, n0+1]; at!(c1); jumps = abs.(BR.rows!(zeros(m), V.B, L.x, V.n) .+ pl.a0 .- L.u) ./ L.u; println("changes of the constants over the distances: ", join([string(count(>(z), jumps), " above ", z) for z in (1, 10, 100, 1000)], ", "), "; root of the sum of squares ", round(norm(jumps); sigdigits=3), ", of the number of limits ", round(sqrt(m); sigdigits=3))
    for z in split(o["tries"], ","); even, tail = share_of(z)[[1, end]]; even != 0 || (V.rel = parse(Float64, z)); empty!(V.its); P_ = Tuple{Int,Float64,Float64,Vector{Float64}}[]; w = @elapsed y = curve(V, ones(m), L.x, L.u, L.p; tol=stop, dual, most=40, even, tail, show=get(o, "show", "0") == "1", watch=(i, s, p, off, r) -> get(o, "sums", "0") == "1" && off < 5 && push!(P_, (i, off, r, sums(p, c1)))); for (i, off, r, z_) in P_; @printf("      after step %d (s against u %.1e, balance %.1e): price sums from the last ones by %.3f widths, root mean square over the capacities, largest %.2f\n", i, off, r, sqrt(mean(abs2, WIDE .* (z_ .- P_[end][4]))), maximum(abs, WIDE .* (z_ .- P_[end][4]))); end; println("accuracy $z: $(y.steps) steps, $(sum(V.its)) iterations (first ten solves: $(join(V.its[1:min(end, 10)], " "))), $(round(w; digits=1)) s, $(y.ok ? "there" : "NOT THERE")"); flush(stdout); end; exit()
end
if haskey(o, "row")      # row=5e-2,v0.3,…: all ways one after the other, each from the end of the last, with every accuracy; with early=E also ended as soon as x is inside and the price sums changed by less than E widths (root mean square; 10 E for a single capacity) in the last step. How far off they are then: a way to the full end from there, not counted
    start = (; x=copy(L.x), u=copy(L.u), p=copy(L.p)); early = num("early", "0.02")
    for z in split(o["row"], ","), e in (0.0, early)
        even, tail = share_of(z)[[1, end]]; now = start; res = NTuple{5,Float64}[]; even != 0 || (V.rel = parse(Float64, z)); acc_ = V.rel
        for j in 1:int("ways", "4")
            local c1 = q.kap[:, n0+j]; at!(c1); empty!(V.its); last_ = Ref(fill(Inf, length(c1))); w = @elapsed y = curve(V, ones(m), now.x, now.u, now.p; tol=stop, dual, most=60, even, tail, watch=(i, s, p, off, r) -> (e == 0 || off > 5) ? false : (n_ = sums(p, c1); d_ = WIDE .* (n_ .- last_[]); last_[] = n_; sqrt(mean(abs2, d_)) < e && maximum(abs, d_) < 10e)); y.ok || (println("row $z, early $e: way $j not there"); break)
            it = sum(V.its); minimum(y.u) > 0 || error("outside"); s1 = sums(y.p, c1); V.rel = 1e-2; f_ = curve(V, ones(m), y.x, y.u, y.p; tol=stop, dual=1e-3, most=60); V.rel = acc_; d_ = WIDE .* (s1 .- sums(f_.p, c1)); push!(res, (y.steps, it, w, sqrt(mean(abs2, d_)), maximum(abs, d_))); now = y
        end
        isempty(res) || @printf("row %-9s early %.2f: %d ways, steps %s, iterations %s, %.1f s each; price sums off by %s widths, a single one by at most %.2f\n", z, e, length(res), join([Int(v[1]) for v in res], " "), join([Int(v[2]) for v in res], " "), mean(getindex.(res, 3)), join([@sprintf("%.3f", v[4]) for v in res], " "), maximum(getindex.(res, 5))); flush(stdout)
    end
    exit()
end
for z in (haskey(o, "enter") ? split(o["enter"], ",") : String[])      # enter=A,B,…: the first ways only bring the capacities away from the start, one per accuracy, by `curve`; what is compared are the ways after them
    global n0 += 1; c1 = q.kap[:, n0]; at!(c1); jumps = abs.(BR.rows!(zeros(m), V.B, L.x, V.n) .+ pl.a0 .- L.u) ./ L.u; empty!(V.its); acc_ = V.rel; even, tail = share_of(z)[[1, end]]; even != 0 || (V.rel = parse(Float64, z)); w = @elapsed y = curve(V, ones(m), L.x, L.u, L.p; tol=stop, dual, most=60, even, tail)
    println("entering $n0 at accuracy $z: limits whose constant changes by more than 1, 10, 100 distances ", [count(>(b), jumps) for b in (1, 10, 100)], "; $(y.steps) steps, $(sum(V.its)) iterations, $(round(w)) s, $(y.ok ? "there" : "NOT THERE")"); flush(stdout); y.ok || exit(1); L.x, L.u, L.p, L.kap = y.x, y.u, y.p, copy(c1); V.rel = acc_
end
for n in n0 .+ int("skip", "1") .* (1:int("ways", "4"))
    global c1 = q.kap[:, n]; before = (; x=copy(L.x), u=copy(L.u), p=copy(L.p)); t0 = @elapsed (global j = today!(c1)); s0 = sums(L.p, c1); @printf("%d: today %3d steps, %5d iterations, halved %d, %.1f s\n", n, j.steps, j.its, j.halved, t0); at!(c1)
    for f in few, M in [0.0; warm]
        CLIP[] = max(f, 0); empty!(V.its); ALL[] = FULL[] = AGE[] = 0; local y, z; first_ = 0
        t = @elapsed if M == 0; z = f == -2 ? curve(V, ones(m), before.x, before.u, before.p; tol=stop, dual, twice=true, show=get(o, "show", "0") == "1") : f < 0 ? curve(V, ones(m), before.x, before.u, before.p; tol=stop, dual, show=get(o, "show", "0") == "1") : straight(V, ones(m), before.x, before.u, before.p; tol=stop, dual)
        else h = H[M]; y = straight(V, fill(M, m), h.x, h.u, h.p; tol=loose, dual=0.05); y.ok || (println("   $M: no warm centre"); continue); first_ = y.steps; z = cool(V, y.x, y.u, y.p; tol=stop, dual); f == few[end] && (H[M] = y); end
        z.ok || (println("   $M, few $f: not there"); continue); push!(tot[(M, f)], (first_, z.steps, sum(V.its))); @printf("   few %.0e, from %4g: %2d + %2d steps (%d full), %5d iterations, %.1f s, prices %.4f\n", f, M, first_, z.steps, FULL[], sum(V.its), t, norm(sums(z.p, c1) .- s0) / norm(s0)); flush(stdout)
    end
end
for f in few, M in [0.0; warm]; z = tot[(M, f)]; isempty(z) || @printf("few %.0e, from %4g: %.1f steps (%.1f + %.1f), %.0f iterations, %d ways\n", f, M, mean(z[i][1] + z[i][2] for i in eachindex(z)), mean(first.(z)), mean(getindex.(z, 2)), mean(last.(z)), length(z)); end
