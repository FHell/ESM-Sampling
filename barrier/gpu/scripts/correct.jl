# Capacities for other time steps without a capacity run (theory/33_gpu.md §33.15, mirror descent): the centre at capacities K, the rent r of every free unit from its prices, K <- K (r / m)^eta, the centre again. In one process, on the CPU or on the card.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/correct.jl FIXED.jls MARKS.jls OUT.jls [on=cpu] [...]      or      run.sh 16 scripts/correct.jl FIXED.jls MARKS.jls OUT.jls on=card [...]
#   [steps=6] [eta=0.025] [noise=0.004] [passes=1] [zones=4] [labels=64] [seed=1] [cold=0] [check=on|off] [judge=NEAR.jls] [compare=RATIOS.jls]
# FIXED: the problem at the capacities to start from (fix_capacities.jl of=); MARKS: rents.jl out=, or OUT of a call with steps=0, at the time steps where these capacities had arrived: m, every unit's own rent over annual cost there, matched by carrier, node, bounds and cost.
# steps=0 and a near_<name>.jls as MARKS (capacities, no ratios): one centre at them and its ratios. OUT: caps, c, ratio, and x, p, w of the last centre (order of the polytope) as search.jl gives them, so rents.jl reads it.
# The rule, fixed before the first run; it names no carrier and knows only r, m and the steps so far. z = ln K, y = ln(r / m) (r, m at least 0.01).
#   Step: dz = eta y, eta = `eta` for all units in the first one; at most 0.1 either way, and at most 9 tenths of the way to a bound.
#   Then the reaction g = -dy / dz of every unit, by least squares through 0 over all steps so far. Single units are noisy where their steps were small: g_j = (sum dz (-dy) + l G) / (sum dz^2 + l), G the reaction of its group from the same sums over the group, weighted with annual cost x MW,
#   plus one standard error, l = 2 noise^2 / (G / 2)^2 (noise: of ln r between two searches, so 2 noise^2 in a change; 0.004 is that of the gas units at 40 nodes with other random numbers, the most of all; a unit's reaction is taken to lie within half of its group's). Groups: units whose annual costs per MW follow each other without a gap of more than 3 %.
#   eta = 0.8 / g_j, between a quarter and four times the unit's last eta (four times where no positive reaction shows), at most 1.
# The first centre is made from scratch, as in search.jl and `centre_start` (e = 0.35, 8 passes, solves to 5 %); the later ones start from the last prices and weights and from the last x with outputs and levels scaled with their capacities and shed for what is then missing (`carried`; with x as it was, distances free, no centre came in 100 steps at 40 nodes hourly): a centre with the old weights, then `passes` times new leverages (a fifth of the new ones each time) and a centre. check=on: at the
# last capacities also a search from scratch with other random numbers, and how far its rents are off.
# cold: if not 0, per step also the centre with all weights 1 and beta `cold` times that of the search, for the cost: what near_optimal.jl minimises, at the given capacities, if cold is its beta over the search's; but in the form without burning (its own cost has a variable more per store and step, so it is not the same number). The known answer's capacities get theirs in the same way.
# judge: near_<name>.jls with the known answer; compare: ratios at its capacities; for the prints alone. OUT.steps: capacities and ratios after every step; the same call goes on from it (its first centre from scratch).
const CARD = "on=card" in ARGS
if CARD
    include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU; include("centre_host.jl")
    let file = joinpath(@__DIR__, "..", "..", "src", "longstep.jl"); Core.eval(Host, only(e for e in Meta.parseall(read(file, String)).args if Meta.isexpr(e, :struct))); pick!(Host, file, (:at_capacities, :fixed_problem, :free_caps, :free_dispatch, :constants!, :dispatch_cost, :total_cost)); end
    const BR = Host; now_() = (CUDA.synchronize(); time())
else; include("cpu_side.jl"); now_() = time(); end
using SparseArrays
include("rent.jl")
put(file, x) = (serialize(file * ".tmp", x); mv(file * ".tmp", file; force=true))
# ---- the rule
function groups(cost)
    o = sortperm(cost); g = zeros(Int, length(cost)); k = 1; for (i, j) in enumerate(o); i > 1 && cost[j] > 1.03cost[o[i-1]] && (k += 1); g[j] = k; end; return g
end
"steps so far: (c, y, eta) with y at c; returns the next eta per unit, and per group (reaction, its standard error)"
function next_eta(log_, group, worth, noise, first_)
    n = length(log_[1].c); length(log_) == 1 && return fill(first_, n), Tuple{Float64,Float64}[]
    D = [(log(b.c[j] / a.c[j]), -(b.y[j] - a.y[j])) for j in 1:n, (a, b) in zip(log_[1:end-1], log_[2:end])]
    return etas(D, log_[end-1].eta, group, worth, noise)
end
function etas(D, last_, group, worth, noise)
    n = size(D, 1); eta = zeros(n); G = Tuple{Float64,Float64}[]
    for k in 1:maximum(group)
        J = findall(==(k), group); a = sum(worth[j] * d[1]^2 for j in J for d in D[j, :]); a = max(a, 1e-300); g = sum(worth[j] * d[1] * d[2] for j in J for d in D[j, :]) / a
        se = sqrt(2 * noise^2 * sum(worth[j]^2 * d[1]^2 for j in J for d in D[j, :])) / a; push!(G, (g, se)); up = g + se
        for j in J
            l = up > 0 ? 2 * noise^2 / (up / 2)^2 : 0.0; own = up > 0 ? (sum(d -> d[1] * d[2], D[j, :]) + l * up) / (sum(d -> d[1]^2, D[j, :]) + l) : up
            eta[j] = min(1.0, own > 0 ? clamp(0.8 / own, last_[j] / 4, 4last_[j]) : 4last_[j])
        end
    end; return eta, G
end
function moved(c, y, eta, caps)
    return [(k = c[j] * exp(clamp(eta[j] * y[j], -0.1, 0.1)); clamp(k, c[j] - 0.9 * (c[j] - z.lo), c[j] + 0.9 * (z.hi - c[j]))) for (j, z) in enumerate(caps)]
end
# ---- the centres: a search that stays alive between the steps. Both kinds: `search_` makes one for a problem file, `whole!` the search from scratch, `again!` from x and its last prices with other constants a0 of the limits (order of the polytope), `cost_centre!` the cold plain centre, `state` x, p, w in the order of the polytope
mutable struct OnCPU; R; W; V; x::Vector{Float64}; s::Vector{Float64}; p::Vector{Float64}; w::Vector{Float64}; steps::Int; end
if !CARD
    function search_(p, o)
        R = BR.real_system(p; burn=false); sys = BR.straight(R.sys); W = BR.weigh(sys, "zero"); C = BR.Chain(BR.LocalPlan(sys, W), BR.from_device(R, p.states[1], 1; inner=0.02); k=1, ntask=Threads.nthreads())
        return OnCPU((; sys), W, BR.Centring(C, sys; region=4, rel=5e-2, lag=2, zones=o.zones, own=o.labels), copy(C.x), Float64[], Float64[], Float64[], 0)
    end
    iterations(S::OnCPU) = sum(S.V.its); gave(S::OnCPU) = S.V.gave; function took!(S::OnCPU, y); S.x, S.s, S.p = y.x, y.u, y.p; S.steps += y.steps; return y.ok; end
    function whole!(S::OnCPU, seed); y = BR.volumetric(S.V, S.x; e=0.35, passes=8, seed); S.w = y.w; S.steps += sum(y.steps); S.x, S.s, S.p = y.x, y.u, y.p; return S; end
    constants_!(S::OnCPU, a0) = (S.V.C.pl.a0 .= a0[S.V.C.pl.lperm]; S)
    stand!(S::OnCPU, a0, x) = (constants_!(S, a0); S.x = x[S.V.C.pl.S.perm]; S.s = (S.W.A * x .+ a0)[S.V.C.pl.lperm]; S)
    function again!(S::OnCPU, a0, x, passes, seed, key_)
        stand!(S, a0, x); took!(S, BR.weighted_centre(S.V, S.w, S.x, S.s, S.p; most=100)) || return false
        for i in 1:passes; new = max.(BR.leverages(S.V, S.s, S.w; e=0.35, probes=8, key=key_ + i, seed), 1e-3); S.w .+= (new .- S.w) ./ 5; took!(S, BR.weighted_centre(S.V, S.w, S.x, S.s, S.p; most=100)) || return false; end; return true
    end
    state(S::OnCPU) = (pl = S.V.C.pl; l(v) = (y = similar(v); y[pl.lperm] .= v; y); (; x=S.x[invperm(pl.S.perm)], p=l(S.p), w=l(S.w)))
    "the cold search from where S stands (whose a0 it takes)"
    function cost_centre!(S::OnCPU, cold, o)
        W = BR.Polytope(S.W.A, S.V.C.pl.a0[invperm(S.V.C.pl.lperm)], S.W.c, S.W.b, cold * S.W.beta); C = BR.Chain(BR.LocalPlan(S.R.sys, W), S.x[invperm(S.V.C.pl.S.perm)]; k=1, ntask=Threads.nthreads()); V = BR.Centring(C, S.R.sys; region=4, rel=5e-2, lag=2, zones=o.zones, own=o.labels); T = OnCPU(S.R, W, V, copy(C.x), Float64[], Float64[], ones(length(W.a0)), 0)
        s = zeros(length(W.a0)); BR.rows!(s, V.B, T.x, V.n); s .+= C.pl.a0; return took!(T, BR.plain_centre(V, T.x, s)) ? T : nothing
    end
    cost_again!(T::OnCPU, a0, x) = (stand!(T, a0, x); took!(T, BR.weighted_centre(T.V, T.w, T.x, T.s, T.p; most=300)))
else
    mutable struct OnCard; d; C; a0::Vector{Float64}; steps::Int; end
    card_(d, o; room=4.0, kw...) = (P = BG.Problem(d; room, digits=0.01); BG.fits(P, BG.needs_centre(P)); OnCard(d, BG.Centre(BG.Solver(P), d; d.x, rel=5e-2, correctors=4, kw...), (y = similar(d.a0); y[d.lperm] .= d.a0; y), 0))
    search_(p, o) = card_(centre_data(p, 1; o.zones), o; own=o.labels)
    iterations(S::OnCard) = sum(S.C.its); gave(S::OnCard) = S.C.gave; counting(S) = (r -> (S.steps += 1))
    whole!(S::OnCard, seed) = (BG.volumetric!(S.C; passes=8, e=0.35, draw=(i, j) -> BG.Keys(seed, 16i + j), on=counting(S)); S)
    function constants_!(S::OnCard, a0); C = S.C; P = C.S.P; (; mx, ns) = P.dims; a = BG.limits_here(P, a0[S.d.lperm]); copyto!(C.a0.a0, a[1:mx, :]); copyto!(C.a0.lo, a[mx+1:mx+ns, 1]); copyto!(C.a0.up, a[mx+ns+1:mx+2ns, 1]); S.a0 = a0; BG.distances!(C); return S; end
    stand!(S::OnCard, a0, x) = (C = S.C; copyto!(C.x, BG.to_here(C.S.P, x[S.d.place])); constants_!(S, a0); C.s .= C.u; S)
    function again!(S::OnCard, a0, x, passes, seed, key_)
        stand!(S, a0, x); C = S.C; C.half = true; BG.weighted_centre!(C; on=counting(S), most=100) || return false
        for i in 1:passes; new = BG.leverages!(C; e=0.35, probes=8, draw=j -> BG.Keys(seed, 16(key_ + i) + j)); new .= max.(new, 1e-3); C.g .+= (new .- C.g) ./ 5; C.s .= C.u; BG.weighted_centre!(C; on=counting(S), most=100) || return false; end; return true
    end
    state(S::OnCard) = (d = S.d; l(v) = (y = similar(v); y[d.lperm] .= v; y); x = BG.to_cpu(S.C.S.P, S.C.x); X = similar(x); X[d.place] .= x; (; x=X, p=l(BG.limits_back(S.C.S.P, S.C.p)), w=l(BG.limits_back(S.C.S.P, S.C.g))))
    function cost_centre!(S::OnCard, cold, o); d = merge(S.d, (; bc=cold .* S.d.bc, x=BG.to_cpu(S.C.S.P, S.C.x))); T = card_(d, o; room=1.0, own=o.labels); constants_!(T, S.a0); BG.first_prices!(T.C); return BG.plain_centre!(T.C; on=counting(T)) ? T : nothing; end
    cost_again!(T::OnCard, a0, x) = (stand!(T, a0, x); BG.weighted_centre!(T.C; on=counting(T), most=300))
end
"what a centre must hold, from x, p, w alone: least distance, products against weights, balance of the prices"
function check(F, a0, z)
    P = F.R.sys.P; b = P.beta / 3; u = P.A * z.x .+ a0; r = P.A' * z.p; g = b .* P.c; D = zeros(length(r)); rv, nz = rowvals(P.A), nonzeros(P.A); for j in eachindex(D), k in nzrange(P.A, j); D[j] += abs(nz[k]) * z.p[rv[k]]; end
    return (; low=minimum(u), miss=maximum(abs(z.p[a] * u[a] - z.w[a]) / max(z.w[a], 0.1) for a in eachindex(u)), dual=maximum(abs(r[j] - g[j]) / (abs(g[j]) + D[j]) for j in eachindex(r)))
end
"energy shed and not dumped at the same node and step, as `extras` counts it; dc: the capacities less those of F's system"
function shed_TWh(F, d, dc, x)
    y = BR.physical(F.R, x); sh, du = reshape(y[F.R.block[:shed]], d.N, d.T), reshape(y[F.R.block[:dump]], d.N, d.T); for (g, v) in zip(d.free.gens, dc); g.unit == 0 && (du[g.node, :] .+= v .* g.avail); end; return d.dt * sum(max.(sh .- du, 0.0)) / 1e6
end
"x at capacities c as a point inside at the capacities new: outputs and levels scaled, then shed until every branch of a dump has at least half of its old distance"
function carried(F, d, x, c, new)
    R = F.R; A = R.sys.P.A; y = copy(x); ng = length(d.free.gens); kind = R.sys.kind; ms = length(kind) ÷ d.T; old = BR.constants!(copy(F.a00), F, c) .+ A * x
    for (j, f) in enumerate(new ./ c); j <= ng && d.free.gens[j].unit == 0 && continue; i = j > ng ? R.idx.lev[findfirst(==(d.free.stores[j-ng].store), R.stores), :] : R.idx.unit[findfirst(==(d.free.gens[j].unit), R.units), :]; y[i] .*= f; end
    u = BR.constants!(copy(F.a00), F, new) .+ A * y; short = zeros(d.N, d.T); n = 0; for a in eachindex(kind); kind[a] == :dump && (n = mod1(n + 1, d.N)); kind[a] in (:dump, :dump_branch) && (t = (a - 1) ÷ ms + 1; short[n, t] = max(short[n, t], old[a] / 2 - u[a])); end
    y[R.idx.shed] .+= short; return y
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("on", "steps", "eta", "noise", "passes", "zones", "labels", "seed", "cold", "check", "judge", "compare")), keys(o)) || error("options"); num(k, v) = parse(typeof(v), get(o, k, string(v))); out = a[3]; isfile(out) && return println("$out is there")
    opt = (; zones=num("zones", 4), labels=num("labels", 64)); seed = num("seed", 1); last_n = num("steps", 6); cold = num("cold", 0.0)
    t0 = time(); p0 = deserialize(a[1]); marks = deserialize(a[2]); caps = BR.free_caps(p0); at = Dict(key(z) => i for (i, z) in enumerate(marks.caps)); length(at) == length(caps) && Set(keys(at)) == Set(key.(caps)) || error("$(a[2]) lists other units"); here(v) = [v[at[key(z)]] for z in caps]; c = here(marks.c)
    haskey(marks, :ratio) || last_n == 0 || error("$(a[2]) has no ratios"); m = haskey(marks, :ratio) ? here(marks.ratio) : ones(length(caps)); file = out * ".steps"; log_ = isfile(file) ? deserialize(file) : NamedTuple[]; isempty(log_) || (c = moved(log_[end].c, log_[end].y, log_[end].eta, caps); println("goes on after $(length(log_)) searches"))
    problem(c) = merge(BR.fixed_problem(p0, c), (; p0.beta)); t1 = time(); c1 = max.(c, 2e-3); F = BR.free_dispatch(p0, c1); t2 = time(); S = search_(isempty(log_) ? p0 : problem(c), opt); t3 = time(); beta = F.R.sys.P.beta / 3      # as `weigh` has it for the search
    constants(c) = BR.constants!(copy(F.a00), F, c); let R = BR.real_system(p0; burn=false); isempty(log_) && ((w = maximum(abs.(constants(c) .- R.sys.P.a0) ./ max.(1.0, abs.(R.sys.P.a0)))) < 1e-9 || error("$(a[1]) is not at the capacities of $(a[2]): constants of the limits off by $w")); end
    @printf("%s on %s, %d threads: T %d, %d coordinates, %d limits, %d capacities, beta of the search %.6g; read %.1f s, what a capacity moves %.1f s, the search's data %.1f s\n", basename(a[1]), CARD ? "the card" : "the CPU", Threads.nthreads(), p0.T, length(F.R.sys.P.c), length(F.a00), length(caps), beta, t1 - t0, t2 - t1, t3 - t2); flush(stdout)
    lg(v) = log.(max.(v, 0.01)); worth(c) = [z.cost * k for (z, k) in zip(caps, c)]; group = groups([z.cost for z in caps]); println("groups by annual cost: ", join((@sprintf("%d: %d units %.0f to %.0f EUR/MW", k, count(==(k), group), extrema(z.cost for (z, g) in zip(caps, group) if g == k)...) for k in 1:maximum(group)), "; "))
    kinds = unique(z.carrier for z in caps); of(k) = findall(z -> z.carrier == k, caps); ref = haskey(o, "judge") ? deserialize(o["judge"]) : nothing; ref === nothing || key.(ref.caps) == key.(caps) || error("judge: other units"); known = haskey(o, "compare") ? deserialize(o["compare"]).ratio : nothing; best = Ref(NaN)
    function show_(n, c, r, x, cost)
        q = max.(r, 0.01) ./ max.(m, 0.01); shed = shed_TWh(F, p0, c .- c1, x); load = sum(p0.free.load) * p0.dt / 1e6
        @printf("--- search %d: shed %.3g of the load; %s", n, shed / load, isnan(cost) ? "" : @sprintf("cost %.8g EUR/a%s; ", cost, ref === nothing ? "" : @sprintf(" (%+.4f %% of %.8g at the known answer's capacities)", 100 * (cost / best[] - 1), best[]))); println("cost at the search's own centre $(round(BR.total_cost(F, x, c); sigdigits=8)) EUR/a")
        println("carrier        GW | off the answer: sum %, units GW, units % | r / m: 10 %   median   90 %  weighted mean", known === nothing ? "" : " | r over that at the answer, weighted mean")
        for k in kinds; I = of(k); s = sum(c[I]) / 1e3; @printf("%-9s %7.3f | %s | %11.3f %8.3f %6.3f %14.3f%s\n", k, s, ref === nothing ? "" : (t = sum(ref.c[I]) / 1e3; w = sum(abs, c[I] .- ref.c[I]) / 1e3; @sprintf("%19.2f %9.3f %8.2f", 100 * (s / t - 1), w, 100w / t)), quantile(q[I], (0.1, 0.5, 0.9))..., sum(q[I] .* c[I]) / sum(c[I]), known === nothing ? "" : @sprintf(" | %.3f", sum(max.(r[I], 0.01) ./ max.(known[I], 0.01) .* c[I]) / sum(c[I]))); end; flush(stdout)
    end
    T = nothing; ct = c      # the other centre, for the cost, and the capacities where it stands
    function cost_at(c)
        cold == 0 && return NaN, 0; k = T === nothing ? 0 : T.steps; fine = true; T === nothing ? (T = cost_centre!(S, cold, opt)) : (fine = cost_again!(T, constants(c), carried(F, p0, state(T).x, ct, c))); T === nothing || !fine ? (println("no centre for the cost"); T = nothing; (NaN, 0)) : (ct = copy(c); (BR.total_cost(F, state(T).x, c), T.steps - k))
    end
    n0 = length(log_); z = nothing
    for n in n0+1:last_n+1      # search 1 is the start
        t = now_(); k, i0, g0 = S.steps, iterations(S), gave(S); way = "from the last centre"
        if n == n0 + 1; whole!(S, seed); way = "from scratch"
        elseif !again!(S, constants(c), carried(F, p0, z.x, log_[end].c, c), num("passes", 1), seed, 8 + 4n); println("no centre from the last one: from scratch"); S = search_(problem(c), opt); k = i0 = g0 = 0; whole!(S, seed); way = "from scratch"; end
        ts = now_() - t; t = time(); z = state(S); r = rents(F, z.p, beta); tr = time() - t; chk = check(F, constants(c), z); chk.low > 0 && chk.miss < 0.31 && chk.dual < 0.0101 || println("NOT A CENTRE"); t = now_(); cost, kc = cost_at(c)
        if n == n0 + 1 && ref !== nothing && cold > 0; best[], kb = cost_at(ref.c); @printf("cost at the known answer's capacities %.8g EUR/a (its run, with burning: %.8g), %d steps after the start's\n", best[], ref.cost, kb); end; tc = now_() - t
        show_(n, c, r, z.x, cost); @printf("%s: %d steps, %d iterations, %d solves given up, %.1f s; rents %.2f s; cost %d steps, %.1f s; the end from x anew: least distance %.3g, products to %.3g, A'p = c to %.2g\n", way, S.steps - k, iterations(S) - i0, gave(S) - g0, ts, tr, kc, tc, chk.low, chk.miss, chk.dual); flush(stdout)
        y = lg(r) .- lg(m); push!(log_, (; c=copy(c), y, r, eta=Float64[], cost, steps=S.steps - k, its=iterations(S) - i0, seconds=ts)); last_n == 0 && break
        eta, G = next_eta(log_, group, worth(c), num("noise", 0.004), num("eta", 0.025)); log_[end] = merge(log_[end], (; eta)); put(file, log_)
        isempty(G) || println("reaction (its error) per group: ", join((@sprintf("%.3g (%.2g)", g...) for g in G), ", ")); new = moved(c, y, eta, caps)
        println("next step: eta per carrier 10 %, median, 90 %: ", join((@sprintf("%s %.3g %.3g %.3g", k, quantile(eta[of(k)], (0.1, 0.5, 0.9))...) for k in kinds), "; "), @sprintf("; largest change %.2f %%, above 1 MW %.2f %%", 100maximum(abs.(new ./ c .- 1)), 100maximum(abs(new[j] / c[j] - 1) for j in eachindex(c) if c[j] > 1))); flush(stdout)
        n <= last_n && (c = new)
    end
    if last_n > 0 && get(o, "check", "on") == "on"
        r = log_[end].r; S = search_(problem(c), opt); t = now_(); whole!(S, seed + 100); v = lg(rents(F, state(S).p, beta)) .- lg(r)
        @printf("at the last capacities from scratch, other random numbers: %d steps, %d iterations, %.1f s; ln of its rents over those above:\n", S.steps, iterations(S), now_() - t); for k in kinds; I = of(k); @printf("   %-9s 10 %% %.4f, median %.4f, 90 %% %.4f, mean weighted with the capacity %.4f\n", k, quantile(v[I], (0.1, 0.5, 0.9))..., sum(v[I] .* c[I]) / sum(c[I])); end
    end
    put(out, (; caps, c, ratio=log_[end].r, ok=true, m, z..., log=log_, args=a)); rm(file; force=true)
end
main(ARGS)
